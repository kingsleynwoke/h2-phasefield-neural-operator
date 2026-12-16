"""FEniCSx Unstructured ASTM E647 C(T) Mesh Bridge for Damköhler-Informed Neural Operators.

Provides a clean, standalone ingestion and training bridge from unstructured 2D FEniCSx
coupled chemo-mechanical phase-field outputs (.xdmf + .h5) containing four nodal fields:
  0: c_L_normalized     (c_L / c_env >= 0)
  1: sigma_h_MPa        (normalized internally by yield strength sigma_y)
  2: d_phase_field      (d in [0, 1])
  3: eq_plastic_strain  (bar_eps^p >= 0)

Supports two complementary neural operator pathways on real unstructured C(T) meshes:
  1. MaskedDIPIFNO4Field        : Projects unstructured C(T) nodal fields onto a uniform
                                  crack-tip ROI grid with an exact binary V-notch mask M(x,y)
                                  multiplying both Fourier inputs and physics/data losses.
  2. UnstructuredDeepONet4Field : Evaluates Branch-Trunk DeepONet directly on the raw
                                  unstructured C(T) mesh vertices with zero grid interpolation.
"""
from __future__ import annotations
import os
import xml.etree.ElementTree as ET
import torch  # Import torch before numpy/scipy on Windows
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.tri as mtri

from src.h2_pf_fem import API5L_GRADES, compute_damkohler_invariants
from src.operators import SpectralConv2d


DEFAULT_FIELD_KEYS = (
    "c_L_normalized",
    "sigma_h_MPa",
    "d_phase_field",
    "eq_plastic_strain",
)


# ------------------------------------------------------------------------------
# 1. FEniCSx XDMF + HDF5 Reader (Standalone, no FEniCSx runtime required)
# ------------------------------------------------------------------------------
def load_xdmf_ct_fields(xdmf_path: str) -> tuple[np.ndarray, np.ndarray, dict[str, list[tuple[float, np.ndarray]]]]:
    """Parse a FEniCSx .xdmf + .h5 output into 2D nodal coordinates, triangle connectivity,
    and time-sorted nodal P1 field histories."""
    import h5py

    base_dir = os.path.dirname(os.path.abspath(xdmf_path))
    tree = ET.parse(xdmf_path)
    root = tree.getroot()
    h5_handles: dict[str, h5py.File] = {}

    def _read_dataitem(elem):
        text = (elem.text or "").strip()
        if ":" not in text:
            return None
        h5_rel, dset = text.split(":", 1)
        h5_abs = os.path.join(base_dir, h5_rel)
        if h5_abs not in h5_handles:
            h5_handles[h5_abs] = h5py.File(h5_abs, "r")
        return np.array(h5_handles[h5_abs][dset])

    coords = None
    triangles = None
    fields: dict[str, list[tuple[float, np.ndarray]]] = {}

    try:
        for grid in root.iter("Grid"):
            topo = grid.find("Topology")
            geom = grid.find("Geometry")
            if topo is not None and triangles is None:
                di = topo.find("DataItem")
                if di is not None:
                    triangles = _read_dataitem(di).astype(np.int64)
            if geom is not None and coords is None:
                di = geom.find("DataItem")
                if di is not None:
                    coords = _read_dataitem(di)[:, :2].astype(np.float64)

            time_elem = grid.find("Time")
            t_val = float(time_elem.attrib["Value"]) if time_elem is not None else 0.0
            for attr in grid.findall("Attribute"):
                name = attr.attrib.get("Name", "field")
                di = attr.find("DataItem")
                if di is None:
                    continue
                arr = _read_dataitem(di)
                if arr is None:
                    continue
                fields.setdefault(name, []).append((t_val, np.squeeze(arr).astype(np.float64)))
    finally:
        for fh in h5_handles.values():
            fh.close()

    for name in fields:
        fields[name].sort(key=lambda item: item[0])

    if coords is None or triangles is None:
        raise ValueError(f"Could not read mesh geometry/topology from {xdmf_path}")
    return coords, triangles, fields


# ------------------------------------------------------------------------------
# 2. Crack-Tip Masked ROI Grid Projection & Raw Unstructured Vertex Packaging
# ------------------------------------------------------------------------------
def project_ct_roi_to_grid(
    coords: np.ndarray,
    triangles: np.ndarray,
    nodal_fields: dict[str, np.ndarray],
    xlim: tuple[float, float] = (5.0, 14.5),
    ylim: tuple[float, float] = (-2.8, 2.8),
    nx: int = 64,
    ny: int = 64,
    sigma_y_MPa: float = 450.0,
    field_keys: tuple[str, ...] = DEFAULT_FIELD_KEYS,
) -> tuple[np.ndarray, np.ndarray]:
    """Project unstructured triangular C(T) nodal fields onto a uniform (ny, nx) crack-tip ROI
    and return (grid_fields [4, ny, nx], solid_mask [ny, nx]).

    Pixels falling inside the V-notch cutout or outside the C(T) mesh receive solid_mask = 0.0
    and clean zero-filled values so 2D FFT convolutions remain strictly NaN-free.
    """
    triang = mtri.Triangulation(coords[:, 0], coords[:, 1], triangles)
    xs = np.linspace(xlim[0], xlim[1], nx)
    ys = np.linspace(ylim[0], ylim[1], ny)
    X, Y = np.meshgrid(xs, ys)

    trifinder = triang.get_trifinder()
    tri_idx = trifinder(X, Y)
    solid_mask = (tri_idx >= 0).astype(np.float32)

    out = np.zeros((len(field_keys), ny, nx), dtype=np.float32)
    for k, key in enumerate(field_keys):
        if key not in nodal_fields:
            raise KeyError(f"Required FEniCSx field '{key}' missing; available: {list(nodal_fields.keys())}")
        vals = np.asarray(nodal_fields[key], dtype=np.float64)
        if key == "sigma_h_MPa":
            vals = vals / max(float(sigma_y_MPa), 1e-6)
        interp = mtri.LinearTriInterpolator(triang, vals)
        zi = interp(X, Y)
        z_arr = np.ma.filled(zi, 0.0).astype(np.float32)
        z_arr = np.where(np.isfinite(z_arr), z_arr, 0.0).astype(np.float32)
        out[k] = z_arr * solid_mask

    return out, solid_mask


def package_unstructured_deeponet_sample(
    coords: np.ndarray,
    nodal_fields: dict[str, np.ndarray],
    sigma_y_MPa: float = 450.0,
    tip_xy: tuple[float, float] = (9.0, 0.0),
    roi_xlim: tuple[float, float] | None = (5.0, 14.5),
    roi_ylim: tuple[float, float] | None = (-2.8, 2.8),
    field_keys: tuple[str, ...] = DEFAULT_FIELD_KEYS,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract raw unstructured C(T) vertex features [x_norm, y_norm, r_tip_norm] (N, 3)
    and exact 4-field nodal targets (N, 4) with zero grid interpolation."""
    if roi_xlim is not None and roi_ylim is not None:
        keep = (
            (coords[:, 0] >= roi_xlim[0]) & (coords[:, 0] <= roi_xlim[1])
            & (coords[:, 1] >= roi_ylim[0]) & (coords[:, 1] <= roi_ylim[1])
        )
    else:
        keep = np.ones(len(coords), dtype=bool)

    pts = coords[keep]
    x_span = max(float(pts[:, 0].max() - pts[:, 0].min()), 1e-6)
    y_span = max(float(pts[:, 1].max() - pts[:, 1].min()), 1e-6)
    x_norm = (pts[:, 0] - float(pts[:, 0].min())) / x_span
    y_norm = (pts[:, 1] - tip_xy[1]) / y_span
    r_tip = np.sqrt(((pts[:, 0] - tip_xy[0]) / x_span) ** 2 + ((pts[:, 1] - tip_xy[1]) / y_span) ** 2 + 1e-4)
    node_feats = np.stack([x_norm, y_norm, r_tip], axis=-1).astype(np.float32)

    cols = []
    for key in field_keys:
        v = np.asarray(nodal_fields[key], dtype=np.float64)[keep]
        if key == "sigma_h_MPa":
            v = v / max(float(sigma_y_MPa), 1e-6)
        cols.append(v.astype(np.float32))
    targets = np.stack(cols, axis=-1)
    return node_feats, targets


# ------------------------------------------------------------------------------
# 3. 4-Field Geometry-Aware Masked DI-PI-FNO & Unstructured C(T) DeepONet
# ------------------------------------------------------------------------------
class MaskedDIPIFNO4Field(nn.Module):
    """Geometry-aware 4-field Damköhler-Informed FNO for V-notched ASTM E647 C(T) ROIs.

    Accepts Damköhler-lifted parameter vectors (B, P) plus the exact binary solid mask
    (B, 1, H, W) and outputs 4 physically bounded fields:
      [c_L/c_env >= 0, sigma_h/sigma_y, d in (0, 1), eq_plastic_strain >= 0] * mask.
    """
    def __init__(self, in_params: int, width: int = 32, modes: int = 12, n_layers: int = 3):
        super().__init__()
        self.lift = nn.Conv2d(in_params + 4, width, kernel_size=1)
        self.spec_layers = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(n_layers)])
        self.pw_layers = nn.ModuleList([nn.Conv2d(width, width, kernel_size=1) for _ in range(n_layers)])
        self.proj = nn.Sequential(
            nn.Conv2d(width, width, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(width, 4, kernel_size=1),
        )

    def forward(self, params: torch.Tensor, mask: torch.Tensor, tip_frac_x: float = 0.42) -> torch.Tensor:
        B, P = params.shape
        _, _, H, W = mask.shape
        xs = torch.linspace(0.0, 1.0, W, device=params.device)
        ys = torch.linspace(-0.5, 0.5, H, device=params.device)
        Y, X = torch.meshgrid(ys, xs, indexing="ij")
        r_tip = torch.sqrt((X - tip_frac_x) ** 2 + Y ** 2 + 1e-4)
        coords = torch.stack([X, Y, r_tip], dim=0).unsqueeze(0).expand(B, -1, -1, -1)
        p_grid = params.view(B, P, 1, 1).expand(B, P, H, W)

        x = torch.cat([p_grid, coords, mask], dim=1)
        x = self.lift(x)
        for spec, pw in zip(self.spec_layers, self.pw_layers):
            x = F.gelu(spec(x) + pw(x))
        out = self.proj(x)

        c_pred = F.softplus(out[:, 0:1])
        sh_pred = out[:, 1:2]
        d_pred = torch.sigmoid(out[:, 2:3])
        ep_pred = F.softplus(out[:, 3:4])
        return torch.cat([c_pred, sh_pred, d_pred, ep_pred], dim=1) * mask


class UnstructuredDeepONet4Field(nn.Module):
    """4-field Branch-Trunk DeepONet operating directly on raw unstructured C(T) vertices."""
    def __init__(self, in_params: int, latent_dim: int = 64, hidden: int = 128):
        super().__init__()
        self.latent_dim = latent_dim
        self.branch = nn.Sequential(
            nn.Linear(in_params, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 4 * latent_dim),
        )
        self.trunk = nn.Sequential(
            nn.Linear(3, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, latent_dim), nn.GELU(),
        )
        self.bias = nn.Parameter(torch.zeros(4))

    def forward(self, params: torch.Tensor, node_coords: torch.Tensor) -> torch.Tensor:
        """params: (B, P), node_coords: (N, 3) -> output (B, N, 4)."""
        B = params.shape[0]
        b_out = self.branch(params).view(B, 4, self.latent_dim)
        t_out = self.trunk(node_coords)  # (N, L)
        y = torch.einsum("bcl,nl->bnc", b_out, t_out) + self.bias.view(1, 1, 4)
        return torch.cat([
            F.softplus(y[:, :, 0:1]),
            y[:, :, 1:2],
            torch.sigmoid(y[:, :, 2:3]),
            F.softplus(y[:, :, 3:4]),
        ], dim=-1)


def masked_ct_operator_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    prev_d: torch.Tensor | None = None,
    lambda_irrev: float = 0.25,
    lambda_sym: float = 0.08,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Mask-normalized 4-field physics-constrained loss strictly inside solid steel (mask == 1)."""
    denom = torch.clamp(mask.sum(), min=1.0)
    w = torch.tensor([1.0, 1.0, 2.5, 1.2], device=pred.device).view(1, 4, 1, 1)
    loss_data = torch.sum(w * mask * (pred - target) ** 2) / (4.0 * denom)

    loss_irrev = torch.tensor(0.0, device=pred.device)
    if prev_d is not None:
        loss_irrev = torch.sum(mask * F.relu(prev_d - pred[:, 2:3]) ** 2) / denom

    sym_mask = mask * torch.flip(mask, dims=[2])
    sym_denom = torch.clamp(sym_mask.sum(), min=1.0)
    loss_sym = torch.sum(sym_mask * (pred - torch.flip(pred, dims=[2])) ** 2) / (4.0 * sym_denom)

    total = loss_data + lambda_irrev * loss_irrev + lambda_sym * loss_sym
    return total, {
        "total": float(total.item()),
        "data": float(loss_data.item()),
        "irrev": float(loss_irrev.item()),
        "sym": float(loss_sym.item()),
    }


# ------------------------------------------------------------------------------
# 4. Manifest Dataset Builder & Colab GPU Fine-Tuning Utility
# ------------------------------------------------------------------------------
def build_ct_dataset_from_manifest(
    manifest_csv: str,
    out_npz: str,
    xlim: tuple[float, float] = (5.0, 14.5),
    ylim: tuple[float, float] = (-2.8, 2.8),
    nx: int = 64,
    ny: int = 64,
    tip_xy: tuple[float, float] = (9.0, 0.0),
) -> str:
    """Convert a manifest CSV of FEniCSx ASTM E647 C(T) .xdmf runs into a unified .npz dataset
    containing both masked ROI grids (for MaskedDIPIFNO4Field) and raw C(T) nodal arrays
    (for UnstructuredDeepONet4Field).

    Required CSV columns: xdmf_path, grade, freq_Hz, p_H2_MPa, delta_K_MPa_sqrtm
    Optional columns: stage_idx (default -1 for final cycle), split (train/test).
    """
    df = pd.read_csv(manifest_csv)
    X_di, grids, masks, splits = [], [], [], []
    node_coords_ref = None
    nodal_targets_all = []

    for _, row in df.iterrows():
        grade = API5L_GRADES[str(row["grade"])]
        inv = compute_damkohler_invariants(
            grade,
            freq_Hz=float(row["freq_Hz"]),
            p_H2_MPa=float(row["p_H2_MPa"]),
            delta_K_MPa_sqrtm=float(row["delta_K_MPa_sqrtm"]),
        )
        coords, tris, hist = load_xdmf_ct_fields(str(row["xdmf_path"]))
        s_idx = int(row["stage_idx"]) if "stage_idx" in row and pd.notna(row["stage_idx"]) else -1
        snap = {k: hist[k][s_idx][1] for k in DEFAULT_FIELD_KEYS}

        g_arr, m_arr = project_ct_roi_to_grid(
            coords, tris, snap, xlim=xlim, ylim=ylim, nx=nx, ny=ny, sigma_y_MPa=grade.sigma_y_MPa,
        )
        nc, nt = package_unstructured_deeponet_sample(
            coords, snap, sigma_y_MPa=grade.sigma_y_MPa, tip_xy=tip_xy, roi_xlim=xlim, roi_ylim=ylim,
        )
        if node_coords_ref is None:
            node_coords_ref = nc

        stage_frac = float(s_idx + 1) / max(len(hist[DEFAULT_FIELD_KEYS[0]]), 1) if s_idx >= 0 else 1.0
        X_di.append([
            inv["log10_Pi"],
            inv["theta_H_eq"],
            inv["K_tilde"],
            grade.chi_HEDE * inv["theta_H_eq"],
            np.log10(max(inv["c_b_wppm"], 1e-4)),
            stage_frac,
        ])
        grids.append(g_arr)
        masks.append(m_arr)
        nodal_targets_all.append(nt)
        splits.append(str(row["split"]) if "split" in row and pd.notna(row["split"]) else "train")

    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    np.savez_compressed(
        out_npz,
        X_di=np.asarray(X_di, dtype=np.float32),
        grids=np.asarray(grids, dtype=np.float32),
        masks=np.asarray(masks, dtype=np.float32),
        node_coords=node_coords_ref,
        nodal_targets=np.asarray(nodal_targets_all, dtype=np.float32),
        splits=np.asarray(splits),
    )
    return out_npz


# ------------------------------------------------------------------------------
# 5. Deterministic Synthetic V-Notch C(T) Mesh Helper (for Offline Unit Tests)
# ------------------------------------------------------------------------------
def make_synthetic_ct_vnotch_mesh_and_fields(
    xlim: tuple[float, float] = (5.0, 14.5),
    ylim: tuple[float, float] = (-2.8, 2.8),
    tip_x: float = 9.0,
    notch_half_slope: float = 0.32,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Build a synthetic unstructured triangular mesh with a realistic ASTM E647 V-notch cutout
    (x < tip_x, |y| < notch_half_slope * (tip_x - x)) and physically consistent 4-field arrays."""
    xs = np.linspace(xlim[0], xlim[1], 36)
    ys = np.linspace(ylim[0], ylim[1], 24)
    X, Y = np.meshgrid(xs, ys)
    pts = np.column_stack([X.ravel(), Y.ravel()])

    # Remove nodes inside the open V-notch wedge
    in_notch = (pts[:, 0] < tip_x - 1e-6) & (np.abs(pts[:, 1]) < notch_half_slope * (tip_x - pts[:, 0]))
    coords = pts[~in_notch]

    tri = mtri.Triangulation(coords[:, 0], coords[:, 1])
    # Drop triangles whose centroid falls inside the open V-notch cavity
    cx = coords[tri.triangles, 0].mean(axis=1)
    cy = coords[tri.triangles, 1].mean(axis=1)
    bad_tri = (cx < tip_x - 1e-6) & (np.abs(cy) < notch_half_slope * (tip_x - cx))
    triangles = tri.triangles[~bad_tri]

    r = np.sqrt((coords[:, 0] - tip_x) ** 2 + coords[:, 1] ** 2 + 0.08 ** 2)
    ahead = np.maximum(coords[:, 0] - tip_x, 0.0)
    sigma_h = 950.0 * np.exp(-r / 1.1) * (0.5 + 0.5 * np.tanh((coords[:, 0] - tip_x + 0.15) / 0.25))
    c_L = 1.0 + 0.55 * np.exp(-r / 1.0)
    d = np.exp(-((ahead / 0.9) ** 2 + (coords[:, 1] / 0.22) ** 2)) * (coords[:, 0] >= tip_x - 0.15)
    d = np.clip(d, 0.0, 1.0)
    eq_p = 0.08 * np.exp(-r / 0.65)

    nodal_fields = {
        "c_L_normalized": c_L,
        "sigma_h_MPa": sigma_h,
        "d_phase_field": d,
        "eq_plastic_strain": eq_p,
    }
    return coords, triangles, nodal_fields

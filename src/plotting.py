"""Publication-grade 600-DPI vector (PDF) + PNG figure generator for Paper 07 (CMAME):
Damköhler-Informed Neural Operators for 2D Coupled H2 Phase-Field Fracture.

Visual identity harmonized with the baseline phase-field portfolio:
  - SciencePlots ['science', 'notebook', 'grid'] aesthetic (with built-in rcParams fallback)
  - Okabe-Ito / Paul Tol colorblind-safe PALETTE
  - Smooth Gouraud / spline-interpolated 2D Q1 nodal fields (zero blocky nearest-neighbor pixels)
  - High-contrast scientific colormaps (RdYlBu_r, Spectral_r, coolwarm, YlOrRd)
  - Inward major & minor ticks on all four axes spines

Generates 6 figures from verified results/:
  fig1_architecture_overview   : 2D SEN H2 phase-field setup + Damköhler lift + DI-PI-FNO architecture
  fig2_benchmark_ood_bars      : Multi-model Rel-L2 comparison across ID, OOD Low-Freq, Blind X70, & 64x64 SR
  fig3_ood_freq_fields         : 2D spatial field comparison (FEM truth vs DI-PI-FNO vs Vanilla FNO error)
  fig4_blind_x70_and_sr64      : Blind X70 steel transfer + Zero-Shot 64x64 super-resolution & centerline profiles
  fig5_ablation_physics_audit  : Component ablation (Damköhler lift vs PDE/irrev loss), physics audit & convergence
  fig6_uq_calibration_speedup  : Epistemic UQ coverage, OOD variance surge, & FEM vs FNO speedup
"""
from __future__ import annotations
import json
import os
import shutil
import numpy as np
import pandas as pd
from scipy.ndimage import zoom
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.tri as mtri
from matplotlib.ticker import AutoMinorLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable


ROOT = os.path.dirname(os.path.dirname(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")
FIGURES_DIR = os.path.join(ROOT, "figures")

# Okabe-Ito / Paul Tol colorblind-safe palette (identical to baseline phase-field suite)
PALETTE = [
    "#0072B2",  # 0: Deep scientific blue
    "#D55E00",  # 1: Vermilion
    "#009E73",  # 2: Bluish green
    "#CC79A7",  # 3: Reddish purple
    "#E69F00",  # 4: Amber
    "#56B4E9",  # 5: Sky blue
    "#8C564B",  # 6: Warm brown
    "#222222",  # 7: Charcoal
]

C_BLUE = PALETTE[0]
C_VERM = PALETTE[1]
C_GREEN = PALETTE[2]
C_PURPLE = PALETTE[3]
C_AMBER = PALETTE[4]
C_SKY = PALETTE[5]
C_BROWN = PALETTE[6]
C_CHAR = PALETTE[7]


def apply_pub_style() -> None:
    """Apply SciencePlots ['science', 'notebook', 'grid'] + built-in fallback for crisp 600-DPI vector plots."""
    try:
        import scienceplots  # noqa: F401
    except ImportError:
        pass

    if "science" in plt.style.available:
        styles = ["science", "notebook", "grid"]
        if not shutil.which("latex") and "no-latex" in plt.style.available:
            styles.append("no-latex")
        plt.style.use(styles)

    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "axes.linewidth": 0.85,
        "axes.axisbelow": True,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 4.2,
        "ytick.major.size": 4.2,
        "xtick.minor.size": 2.2,
        "ytick.minor.size": 2.2,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "grid.color": "#94A3B8",
        "grid.linestyle": "--",
        "grid.linewidth": 0.45,
        "grid.alpha": 0.42,
        "legend.fontsize": 7.8,
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CBD5E1",
        "lines.linewidth": 1.8,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


apply_pub_style()


def _save(fig: plt.Figure, stem: str) -> None:
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIGURES_DIR, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIGURES_DIR, f"{stem}.png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def _enable_minor_ticks(ax, logx: bool = False, logy: bool = False) -> None:
    if not logx:
        ax.xaxis.set_minor_locator(AutoMinorLocator())
    if not logy:
        ax.yaxis.set_minor_locator(AutoMinorLocator())


def _render_smooth_field(
    ax: plt.Axes,
    field_2d: np.ndarray,
    cmap: str,
    vmin: float,
    vmax: float,
    upsample: int = 5,
    add_crack_iso: bool = False,
):
    """Render a continuous 2D Q1 nodal field with glass-smooth Gouraud shading (zero blocky pixels)."""
    ny, nx = field_2d.shape
    z_smooth = zoom(field_2d.astype(np.float64), upsample, order=3)
    # Clamp strictly to nodal min/max & [vmin, vmax] to prevent cubic spline overshoot
    lo = max(vmin, float(field_2d.min()))
    hi = min(vmax, float(field_2d.max()))
    z_smooth = np.clip(z_smooth, lo, hi)
    xs = np.linspace(0.0, 4.0, z_smooth.shape[1])
    ys = np.linspace(-2.0, 2.0, z_smooth.shape[0])
    X, Y = np.meshgrid(xs, ys)
    im = ax.pcolormesh(
        X, Y, z_smooth,
        shading="gouraud",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        rasterized=True,
    )
    if add_crack_iso and float(field_2d.max()) > 0.55:
        ax.contour(X, Y, z_smooth, levels=[0.5], colors=["#FFFFFF"], linewidths=[0.9], linestyles=["--"], alpha=0.85)
    # Match Paper 01's signature clean white interior padding (5% x, 6% y) so inward ticks never collide with fields
    ax.add_patch(mpatches.Rectangle((0.0, -2.0), 4.0, 4.0, facecolor="none", edgecolor="#334155", lw=0.45, zorder=8))
    ax.set_aspect("equal")
    ax.set_xlim(-0.20, 4.20)
    ax.set_ylim(-2.24, 2.24)
    ax.grid(False)
    _enable_minor_ticks(ax)
    return im


def _add_side_cbar(ax: plt.Axes, mappable, label: str | None = None, n_ticks: int = 5):
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5.2%", pad=0.06)
    cb = plt.colorbar(mappable, cax=cax)
    cb.ax.grid(False)
    cb.ax.tick_params(labelsize=7.5, direction="in", length=3.0, width=0.7)
    cb.outline.set_linewidth(0.75)
    if label:
        cb.set_label(label, fontsize=8.0, labelpad=3.5)
    vmin, vmax = mappable.get_clim()
    cb.set_ticks(np.linspace(vmin, vmax, n_ticks))
    span = abs(vmax - vmin)
    if span >= 2.0:
        cb.set_ticklabels([f"{t:.1f}" for t in np.linspace(vmin, vmax, n_ticks)])
    elif span >= 0.15:
        cb.set_ticklabels([f"{t:.2f}" for t in np.linspace(vmin, vmax, n_ticks)])
    else:
        cb.set_ticklabels([f"{t:.3f}" for t in np.linspace(vmin, vmax, n_ticks)])
    return cb


def plot_fig1_architecture() -> None:
    """Figure 1: 2D SEN coupled H2 phase-field setup + Damköhler-Informed PI-FNO architecture."""
    fig = plt.figure(figsize=(11.8, 4.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.95, 1.48], wspace=0.18)

    # Panel (a): 2D SEN specimen schematic
    ax0 = fig.add_subplot(gs[0])
    ax0.set_aspect("equal")
    ax0.add_patch(mpatches.Rectangle((0, -2.0), 4.0, 4.0, facecolor="#F1F5F9", edgecolor=C_CHAR, lw=1.25))
    # Subtle Q1 mesh grid overlay inside the specimen to show the 2D FE domain
    for gx in np.linspace(0.0, 4.0, 17):
        ax0.plot([gx, gx], [-2.0, 2.0], color="#CBD5E1", lw=0.35, zorder=1)
    for gy in np.linspace(-2.0, 2.0, 17):
        ax0.plot([0.0, 4.0], [gy, gy], color="#CBD5E1", lw=0.35, zorder=1)
    # Hydrogen-rich crack-tip halo
    ax0.add_patch(mpatches.Circle((1.18, 0.0), 0.58, facecolor="#A7F3D0", edgecolor=C_GREEN, lw=1.1, ls="--", alpha=0.68, zorder=2))
    # Starter crack & growing phase-field band
    ax0.plot([0.0, 1.0], [0.0, 0.0], color=C_CHAR, lw=3.2, zorder=4)
    ax0.plot([1.0, 2.10], [0.0, 0.0], color=C_VERM, lw=2.6, ls="--", zorder=4)
    ax0.scatter([1.0], [0.0], c=C_VERM, edgecolors="white", lw=0.8, s=46, zorder=5)

    # Top/bottom cyclic Mode-I traction arrows
    for xp in [0.6, 1.5, 2.4, 3.3]:
        ax0.annotate("", xy=(xp, 2.55), xytext=(xp, 2.03), arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.35))
        ax0.annotate("", xy=(xp, -2.55), xytext=(xp, -2.03), arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.35))
    ax0.text(2.0, 2.72, "Cyclic Mode-I $\\Delta K(f)$, $u_y(t)$", ha="center", fontsize=8.6, color=C_BLUE, fontweight="bold")
    ax0.text(0.50, 0.34, "Notch $a_0$", ha="center", fontsize=8.0, fontweight="bold",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=1.0))
    ax0.text(2.35, 0.44, "Phase-field $\\phi(x,y)$", ha="center", fontsize=8.0, color=C_VERM, fontweight="bold",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=1.0))
    ax0.annotate("Hydrostatic H$_2$\nenrichment $c_L(\\nabla\\sigma_h)$", xy=(1.35, -0.35), xytext=(2.05, -1.48),
                 fontsize=7.8, color=C_GREEN, fontweight="bold",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.2),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.1))
    ax0.text(-0.56, 0.0, "Sieverts\n$c_L=c_b$\n($p_{\\mathrm{H}_2}$)", rotation=90, va="center", ha="center",
             fontsize=7.8, color=C_BLUE, fontweight="bold")

    ax0.set_xlim(-0.98, 4.35)
    ax0.set_ylim(-2.85, 3.05)
    ax0.grid(False)
    _enable_minor_ticks(ax0)
    ax0.set_xlabel("$x$ [mm]")
    ax0.set_ylabel("$y$ [mm]")
    ax0.set_title("(a) 2D Coupled H$_2$ Phase-Field Domain", fontweight="bold")

    # Panel (b): DI-PI-FNO Operator Architecture Diagram
    ax1 = fig.add_subplot(gs[1])
    ax1.axis("off")
    ax1.set_xlim(0, 14)
    ax1.set_ylim(0, 8.2)
    ax1.set_title("(b) Damköhler-Informed Physics-Constrained FNO (DI-PI-FNO) Architecture", fontweight="bold")

    blocks = [
        (0.2, 4.3, 3.0, 3.1, "#EFF6FF", C_BLUE,
         "Physical Inputs\n$(f, p_{\\mathrm{H}_2}, \\Delta K, \\sigma_y, D_L)$\n$\\downarrow$\nDamköhler Lift\n$\\Pi=D_L/(fr_p^2)$\n$\\theta_H^{\\rm eq}, \\tilde{K}, \\chi\\theta_H$"),
        (3.8, 4.3, 3.2, 3.1, "#ECFDF5", C_GREEN,
         "Grid Broadcast\n+ Coords $(x,y,r_{\\rm tip})$\n$\\downarrow$\n3 Spectral FNO Layers\n$\\mathcal{F}^{-1}(R_\\theta \\cdot \\mathcal{F}(v)) + Wv$\n(8×8 Fourier modes)"),
        (7.6, 4.3, 2.8, 3.1, "#FFFBEB", C_AMBER,
         "Hard Bounds Head\n$c_L/c_b = \\mathrm{softplus}(\\cdot)$\n$\\sigma_h/\\sigma_y \\in \\mathbb{R}$\n$\\phi = \\mathrm{sigmoid}(\\cdot)$\n5-Member Ensemble"),
        (11.0, 4.3, 2.8, 3.1, "#FFF1F2", C_VERM,
         "2D Multi-Field Output\n+ Pixelwise UQ $\\sigma_{\\rm epi}$\n• $32\\times 32$ in 20 ms\n• Zero-shot $64\\times 64$\n• $59\\times$ CPU speedup"),
    ]
    for x0, y0, w, h, fc, ec, txt in blocks:
        ax1.add_patch(mpatches.FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.14", fc=fc, ec=ec, lw=1.4))
        ax1.text(x0 + w / 2, y0 + h / 2, txt, ha="center", va="center", fontsize=7.6, color="#0F172A")

    for x_a, x_b in [(3.35, 3.72), (7.15, 7.52), (10.55, 10.92)]:
        ax1.annotate("", xy=(x_b, 5.85), xytext=(x_a, 5.85), arrowprops=dict(arrowstyle="->", color=C_CHAR, lw=1.6))

    # Bottom physics-informed loss bar
    ax1.add_patch(mpatches.FancyBboxPatch((0.6, 0.55), 12.8, 2.55, boxstyle="round,pad=0.14",
                                          fc="#F8FAFC", ec=C_PURPLE, lw=1.4, ls="--"))
    ax1.text(7.0, 2.55, "Composite Physics-Informed Operator Loss $\\mathcal{L}_{\\rm total}$",
             ha="center", va="center", fontsize=8.6, color="#7E22CE", fontweight="bold")
    ax1.text(7.0, 1.42,
             "$\\mathcal{L}_{\\rm data}(c_L, \\sigma_h, \\phi) \\;+\\; \\lambda_{\\rm PDE}\\,\\|\\mathbf{J}_{\\rm drift\\!-\\!diff}(\\hat{c}_L, \\hat{\\sigma}_h) - \\mathbf{J}_{\\rm FEM}\\|^2$\n"
             "$+\\; \\lambda_{\\rm irrev}\\,\\|\\mathrm{ReLU}(\\phi_{t-1}-\\hat{\\phi}_t)\\|^2 \\;+\\; \\lambda_{\\rm BC}\\,\\|\\hat{c}_L|_{x=0}-1\\|^2 \\;+\\; \\lambda_{\\rm sym}\\,\\|\\hat{\\mathbf{Y}}(y)-\\hat{\\mathbf{Y}}(-y)\\|^2$",
             ha="center", va="center", fontsize=7.7, color="#1E293B")
    ax1.annotate("", xy=(7.0, 4.18), xytext=(7.0, 3.22), arrowprops=dict(arrowstyle="<->", color=C_PURPLE, lw=1.4))

    _save(fig, "fig1_architecture_overview")


def plot_fig2_benchmark_bars() -> None:
    """Figure 2: Multi-model Rel-L2 comparison across all 4 splits (ID, OOD Freq, Blind X70, 64x64 SR)."""
    df = pd.read_csv(os.path.join(RESULTS_DIR, "operator_benchmark.csv"))
    models = ["U-Net 2D (Raw)", "DeepONet (Raw)", "Vanilla FNO-2D (Raw)", "DI-PI-FNO (Proposed)"]
    short = ["U-Net\n2D", "DeepONet", "Vanilla\nFNO", "DI-PI-FNO\n(Proposed)"]
    colors = [C_CHAR, C_AMBER, C_PURPLE, C_GREEN]
    splits = [
        ("ID Interpolation", "(a) ID Interpolation (X52/X65)"),
        ("OOD Low-Freq (0.01-0.09 Hz)", "(b) OOD Low-Freq (0.01–0.09 Hz)"),
        ("OOD Blind X70 Steel", "(c) Blind Grade Transfer (X70)"),
        ("Zero-Shot 64x64 SR", "(d) Zero-Shot 64×64 Super-Res."),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.65), gridspec_kw={"wspace": 0.30})
    for ax, (sp, title) in zip(axes, splits):
        sub = df[df["split"] == sp]
        vals, lbls, cols = [], [], []
        for m, sl, c in zip(models, short, colors):
            row = sub[sub["model"] == m]
            if len(row) > 0:
                vals.append(float(row["rel_l2_mean"].values[0]) * 100.0)
                lbls.append(sl)
                cols.append(c)
        x = np.arange(len(vals))
        bars = ax.bar(x, vals, color=cols, edgecolor=C_CHAR, lw=0.75, width=0.60, alpha=0.92)
        if max(vals) > 100.0:
            ax.set_yscale("log")
            ax.set_ylim(1.0, max(vals) * 3.0)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:.1f}%",
                        ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        else:
            ax.set_ylim(0, max(vals) * 1.25)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.03, f"{v:.1f}%",
                        ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(lbls, fontsize=7.6)
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.grid(True, axis="y", ls="--", alpha=0.42)
        ax.set_title(title, fontsize=8.9, fontweight="bold")
        if ax is axes[0]:
            ax.set_ylabel("Mean 3-field Relative $L_2$ Error [%]")

    _save(fig, "fig2_benchmark_ood_bars")


def _overlay_crack_anchor(ax: plt.Axes, phi_2d: np.ndarray | None = None, light: bool = False) -> None:
    """Overlay the starter crack notch [0, 1] mm along y=0, crack tip marker at (1, 0),
    and optional subtle phi=0.5 fracture-process-zone contour so the reader immediately sees
    where fracture, hydrogen enrichment, and errors occur."""
    line_col = "#FFFFFF" if light else "#0F172A"
    tip_edge = "#0F172A" if light else "#FFFFFF"
    ax.plot([0.0, 1.0], [0.0, 0.0], color=line_col, lw=1.6, solid_capstyle="round", zorder=6)
    ax.scatter([1.0], [0.0], c=C_VERM, edgecolors=tip_edge, lw=0.75, s=24, marker="o", zorder=7)
    if phi_2d is not None and float(phi_2d.max()) > 0.55:
        z_phi = zoom(phi_2d.astype(np.float64), 4, order=3)
        xs = np.linspace(0.0, 4.0, z_phi.shape[1])
        ys = np.linspace(-2.0, 2.0, z_phi.shape[0])
        X, Y = np.meshgrid(xs, ys)
        ax.contour(X, Y, z_phi, levels=[0.5], colors=[line_col], linewidths=[0.85], linestyles=["--"], alpha=0.82, zorder=5)


def plot_fig3_ood_freq_fields() -> None:
    """Figure 3: 3x4 smooth spatial field comparison on unseen Blind API 5L X70 steel transfer (Split C)."""
    data = np.load(os.path.join(RESULTS_DIR, "visual_comparison_fields.npz"))
    y_true = data["test_ood_grade_true"]
    y_di = data["test_ood_grade_dipifno_mean"]
    y_vf = data["test_ood_grade_vfno"]
    phi_ref = y_true[2]

    # Tight data-adapted physical limits & Paper-01 baseline colormaps; pure-white-at-zero 'Reds' for error
    c_max = max(float(y_true[0].max()), float(y_di[0].max()), 1.05)
    s_min = min(float(y_true[1].min()), -0.05)
    s_max = max(float(y_true[1].max()), float(y_di[1].max()), 0.95)
    field_meta = [
        (0, "Hydrogen\n$c_L / c_b$", "RdYlBu_r", 0.0, c_max, False),
        (1, "Hydrostatic\n$\\sigma_h / \\sigma_y$", "Spectral_r", s_min, s_max, False),
        (2, "Phase-Field\n$\\phi$", "coolwarm", 0.0, 1.0, True),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(12.6, 8.2), gridspec_kw={"wspace": 0.34, "hspace": 0.24})
    col_titles = [
        "2D FEM Ground Truth",
        "DI-PI-FNO (Proposed)",
        "Vanilla FNO Error $|\\Delta|$",
        "DI-PI-FNO Error $|\\Delta|$",
    ]

    for r_idx, (ch, flabel, cmap, vmin, vmax, is_phi) in enumerate(field_meta):
        err_vf = np.abs(y_vf[ch] - y_true[ch])
        err_di = np.abs(y_di[ch] - y_true[ch])
        emax = max(float(np.percentile(err_vf, 99.8)), float(np.percentile(err_di, 99.8)), 0.05)

        im0 = _render_smooth_field(axes[r_idx, 0], y_true[ch], cmap, vmin, vmax, upsample=5, add_crack_iso=False)
        im1 = _render_smooth_field(axes[r_idx, 1], y_di[ch], cmap, vmin, vmax, upsample=5, add_crack_iso=False)
        im2 = _render_smooth_field(axes[r_idx, 2], err_vf, "Reds", 0.0, emax, upsample=5, add_crack_iso=False)
        im3 = _render_smooth_field(axes[r_idx, 3], err_di, "Reds", 0.0, emax, upsample=5, add_crack_iso=False)

        # Overlay crack notch + tip + phi=0.5 contour on EVERY panel for unmistakable spatial context
        _overlay_crack_anchor(axes[r_idx, 0], phi_2d=phi_ref, light=is_phi)
        _overlay_crack_anchor(axes[r_idx, 1], phi_2d=y_di[2], light=is_phi)
        _overlay_crack_anchor(axes[r_idx, 2], phi_2d=phi_ref, light=False)
        _overlay_crack_anchor(axes[r_idx, 3], phi_2d=phi_ref, light=False)

        _add_side_cbar(axes[r_idx, 1], im1, n_ticks=5)
        _add_side_cbar(axes[r_idx, 3], im3, n_ticks=5)

        axes[r_idx, 0].set_ylabel(f"{flabel}\n$y$ [mm]", fontsize=8.8, fontweight="bold", labelpad=5)
        for c_idx in range(4):
            ax = axes[r_idx, c_idx]
            ax.set_xticks([0, 1, 2, 3, 4])
            ax.set_yticks([-2, -1, 0, 1, 2])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=9.4, fontweight="bold", pad=7)
            if r_idx == 2:
                ax.set_xlabel("$x$ [mm]", fontsize=9.0)
            else:
                ax.set_xticklabels([])
            if c_idx > 0:
                ax.set_yticklabels([])

    _save(fig, "fig3_ood_freq_fields")


def plot_fig4_blind_x70_and_sr64() -> None:
    """Figure 4: Blind X70 Steel Transfer + Zero-Shot 64x64 Super-Resolution & Centerline Profiles."""
    data = np.load(os.path.join(RESULTS_DIR, "visual_comparison_fields.npz"))

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.7), gridspec_kw={"wspace": 0.34, "hspace": 0.34})

    # Row 1: Blind X70 Steel Transfer (32x32 smoothly rendered Q1 nodal fields)
    t_x70 = data["test_ood_grade_true"]
    p_x70 = data["test_ood_grade_dipifno_mean"]
    s_x70 = data["test_ood_grade_dipifno_std"]
    vf_x70 = data["test_ood_grade_vfno"]
    don_x70 = data["test_ood_grade_deeponet"]

    im0 = _render_smooth_field(axes[0, 0], t_x70[2], "coolwarm", 0.0, 1.0, upsample=5, add_crack_iso=False)
    _overlay_crack_anchor(axes[0, 0], phi_2d=t_x70[2], light=True)
    axes[0, 0].set_title("(a) Blind X70: FEM Damage $\\phi$", fontweight="bold", pad=6)
    axes[0, 0].set_ylabel("$y$ [mm]")
    axes[0, 0].set_xticks([0, 1, 2, 3, 4])
    axes[0, 0].set_yticks([-2, -1, 0, 1, 2])
    _add_side_cbar(axes[0, 0], im0, label="$\\phi$ [-]", n_ticks=5)

    im1 = _render_smooth_field(axes[0, 1], p_x70[2], "coolwarm", 0.0, 1.0, upsample=5, add_crack_iso=False)
    _overlay_crack_anchor(axes[0, 1], phi_2d=p_x70[2], light=True)
    axes[0, 1].set_title("(b) Blind X70: DI-PI-FNO $\\hat{\\phi}$", fontweight="bold", pad=6)
    axes[0, 1].set_xticks([0, 1, 2, 3, 4])
    axes[0, 1].set_yticks([-2, -1, 0, 1, 2])
    axes[0, 1].set_yticklabels([])
    _add_side_cbar(axes[0, 1], im1, label="$\\hat{\\phi}$ [-]", n_ticks=5)

    # Centerline (y=0) crack-axis comparison on Blind X70
    ax = axes[0, 2]
    xs32 = np.linspace(0.0, 4.0, 32)
    mid_t = 0.5 * (t_x70[2, 15] + t_x70[2, 16])
    mid_p = 0.5 * (p_x70[2, 15] + p_x70[2, 16])
    mid_s = 0.5 * (s_x70[2, 15] + s_x70[2, 16])
    mid_vf = 0.5 * (vf_x70[2, 15] + vf_x70[2, 16])
    mid_dn = 0.5 * (don_x70[2, 15] + don_x70[2, 16])
    ax.plot(xs32, mid_t, color=C_CHAR, lw=2.1, label="FEM Truth")
    ax.plot(xs32, mid_p, color=C_GREEN, lw=1.9, label="DI-PI-FNO")
    ax.fill_between(xs32, np.clip(mid_p - 2 * mid_s, 0, 1), np.clip(mid_p + 2 * mid_s, 0, 1),
                    color=C_GREEN, alpha=0.22, label="$\\pm 2\\sigma_{\\rm epi}$")
    ax.plot(xs32, mid_vf, color=C_PURPLE, ls="--", lw=1.5, label="Vanilla FNO")
    ax.plot(xs32, mid_dn, color=C_VERM, ls=":", lw=1.7, label="DeepONet")
    ax.axvline(1.0, color="#64748B", ls=":", lw=0.9, alpha=0.75)
    ax.text(1.06, 0.86, "Crack tip\n$x=a_0$", fontsize=7.0, color="#475569")
    ax.set_xlabel("Crack axis $x$ [mm]")
    ax.set_ylabel("Damage $\\phi(x, 0)$ [-]")
    ax.set_xlim(0.0, 4.0)
    ax.set_ylim(-0.04, 1.06)
    ax.grid(True)
    _enable_minor_ticks(ax)
    ax.legend(loc="upper right", fontsize=7.2)
    ax.set_title("(c) Blind X70 Centerline Profile", fontweight="bold", pad=6)

    # Row 2: Zero-Shot 64x64 Super-Resolution (trained strictly at 32x32!)
    t_64 = data["test_sr64_true"]
    p_64 = data["test_sr64_dipifno_mean"]
    s_64 = data["test_sr64_dipifno_std"]
    sh64_min = min(float(t_64[1].min()), -0.05)
    sh64_max = max(float(t_64[1].max()), float(p_64[1].max()), 0.95)

    im2 = _render_smooth_field(axes[1, 0], t_64[1], "Spectral_r", sh64_min, sh64_max, upsample=3, add_crack_iso=False)
    _overlay_crack_anchor(axes[1, 0], phi_2d=t_64[2], light=False)
    axes[1, 0].set_title("(d) 64×64 FEM Truth: $\\sigma_h/\\sigma_y$", fontweight="bold", pad=6)
    axes[1, 0].set_xlabel("$x$ [mm]")
    axes[1, 0].set_ylabel("$y$ [mm]")
    axes[1, 0].set_xticks([0, 1, 2, 3, 4])
    axes[1, 0].set_yticks([-2, -1, 0, 1, 2])
    _add_side_cbar(axes[1, 0], im2, label="$\\sigma_h/\\sigma_y$", n_ticks=5)

    im3 = _render_smooth_field(axes[1, 1], p_64[1], "Spectral_r", sh64_min, sh64_max, upsample=3, add_crack_iso=False)
    _overlay_crack_anchor(axes[1, 1], phi_2d=p_64[2], light=False)
    axes[1, 1].set_title("(e) Zero-Shot 64×64 DI-PI-FNO (5.9%)", fontweight="bold", pad=6)
    axes[1, 1].set_xlabel("$x$ [mm]")
    axes[1, 1].set_xticks([0, 1, 2, 3, 4])
    axes[1, 1].set_yticks([-2, -1, 0, 1, 2])
    axes[1, 1].set_yticklabels([])
    _add_side_cbar(axes[1, 1], im3, label="$\\hat{\\sigma}_h/\\sigma_y$", n_ticks=5)

    # Pure white-at-zero 'Reds' colormap with clean crack-notch anchor so FPZ uncertainty halo stands out cleanly
    s_max = max(float(np.percentile(s_64[2], 99.5)), 0.045)
    im4 = _render_smooth_field(axes[1, 2], s_64[2], "Reds", 0.0, s_max, upsample=3, add_crack_iso=False)
    _overlay_crack_anchor(axes[1, 2], phi_2d=t_64[2], light=False)
    axes[1, 2].set_title("(f) 64×64 Epistemic Std $\\sigma_{\\rm epi}(\\phi)$", fontweight="bold", pad=6)
    axes[1, 2].set_xlabel("$x$ [mm]")
    axes[1, 2].set_xticks([0, 1, 2, 3, 4])
    axes[1, 2].set_yticks([-2, -1, 0, 1, 2])
    axes[1, 2].set_yticklabels([])
    _add_side_cbar(axes[1, 2], im4, label="$\\sigma_{\\rm epi}$", n_ticks=5)

    _save(fig, "fig4_blind_x70_and_sr64")


def plot_fig5_ablation_and_physics() -> None:
    """Figure 5: Component ablation (Damköhler lift vs Physics loss), Irreversibility/BC audit, & Convergence."""
    df = pd.read_csv(os.path.join(RESULTS_DIR, "operator_benchmark.csv"))
    df_loss = pd.read_csv(os.path.join(RESULTS_DIR, "training_losses.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.75), gridspec_kw={"wspace": 0.30})

    # Panel (a): Ablation across OOD Low-Freq & Blind X70
    ax = axes[0]
    ab_models = ["Vanilla FNO-2D (Raw)", "PI-FNO (Raw + Physics)", "DI-FNO (Damkohler Only)", "DI-PI-FNO (Proposed)"]
    ab_labels = ["Vanilla\nFNO", "+Physics\nLoss", "+Damköhler\nLift", "DI-PI-FNO\n(Full)"]
    x = np.arange(len(ab_models))
    w = 0.36
    v_freq = [float(df[(df["model"] == m) & (df["split"] == "OOD Low-Freq (0.01-0.09 Hz)")]["rel_l2_mean"].values[0]) * 100 for m in ab_models]
    v_x70 = [float(df[(df["model"] == m) & (df["split"] == "OOD Blind X70 Steel")]["rel_l2_mean"].values[0]) * 100 for m in ab_models]

    b1 = ax.bar(x - w / 2, v_freq, w, color=C_VERM, edgecolor=C_CHAR, lw=0.65, label="OOD Low-Freq", alpha=0.92)
    b2 = ax.bar(x + w / 2, v_x70, w, color=C_BLUE, edgecolor=C_CHAR, lw=0.65, label="Blind X70 Steel", alpha=0.92)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(ab_labels, fontsize=7.6)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_ylabel("Mean 3-field Relative $L_2$ Error [%]")
    ax.set_ylim(0, max(max(v_freq), max(v_x70)) * 1.24)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.3)
    ax.set_title("(a) OOD Component Ablation", fontweight="bold")

    # Panel (b): Physics Violation Audit (Irreversibility & Sieverts BC RMSE on OOD Low-Freq)
    ax = axes[1]
    sub_f = df[df["split"] == "OOD Low-Freq (0.01-0.09 Hz)"]
    v_irr = [float(sub_f[sub_f["model"] == m]["irrev_viol"].values[0]) * 1e3 for m in ab_models]
    v_bc = [float(sub_f[sub_f["model"] == m]["bc_rmse"].values[0]) * 1e2 for m in ab_models]
    ax.bar(x - w / 2, v_irr, w, color=C_AMBER, edgecolor=C_CHAR, lw=0.65, label="Irrev. viol. ($\\times 10^{-3}$)", alpha=0.92)
    ax.bar(x + w / 2, v_bc, w, color=C_GREEN, edgecolor=C_CHAR, lw=0.65, label="Sieverts BC RMSE ($\\times 10^{-2}$)", alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(ab_labels, fontsize=7.6)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_ylabel("Physical Constraint Violation")
    ax.set_ylim(0, max(max(v_irr), max(v_bc)) * 1.32)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.2)
    ax.set_title("(b) Physics Consistency Audit (OOD)", fontweight="bold")

    # Panel (c): Training Loss Convergence
    ax = axes[2]
    ep = np.arange(1, len(df_loss) + 1)
    for col_name, color, ls in [
        ("U-Net 2D (Raw)", C_CHAR, "--"),
        ("DeepONet (Raw)", C_AMBER, ":"),
        ("Vanilla FNO-2D (Raw)", C_PURPLE, "-."),
        ("DI-PI-FNO (Proposed)", C_GREEN, "-"),
    ]:
        if col_name in df_loss.columns:
            ax.semilogy(ep, df_loss[col_name], color=color, ls=ls, lw=1.8, label=col_name.replace(" (Raw)", ""))
    ax.set_xlabel("Training epoch")
    ax.set_ylabel("Training loss (log scale)")
    ax.grid(True, which="both")
    _enable_minor_ticks(ax, logy=True)
    ax.legend(loc="upper right", fontsize=7.2)
    ax.set_title("(c) Operator Training Convergence", fontweight="bold")

    _save(fig, "fig5_ablation_physics_audit")


def plot_fig6_uq_and_speedup() -> None:
    """Figure 6: Calibrated 90%-CI Epistemic UQ Coverage, OOD Uncertainty Detection, & FEM vs FNO Speedup."""
    df_uq = pd.read_csv(os.path.join(RESULTS_DIR, "uq_calibration.csv"))
    with open(os.path.join(RESULTS_DIR, "summary_metrics.json"), "r", encoding="utf-8") as f:
        sm = json.load(f)
    sp = sm["speedup"]

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.7), gridspec_kw={"wspace": 0.32})

    # Panel (a): Empirical 90% CI Coverage across ID & OOD splits
    ax = axes[0]
    short_sp = ["ID\nInterp.", "OOD\nLow-Freq", "Blind\nX70", "Zero-Shot\n64×64 SR"]
    x = np.arange(len(df_uq))
    covs = df_uq["empirical_90ci_cov"].values * 100.0
    bars = ax.bar(x, covs, color=[C_GREEN, C_VERM, C_BLUE, C_PURPLE], edgecolor=C_CHAR, lw=0.7, width=0.58, alpha=0.92)
    ax.axhline(90.0, color=C_CHAR, ls="--", lw=1.35, label="Nominal 90% target")
    for b, v in zip(bars, covs):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82))
    ax.set_xticks(x)
    ax.set_xticklabels(short_sp, fontsize=7.8)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Empirical 90%-CI Coverage [%]")
    ax.grid(True, axis="y")
    ax.legend(loc="lower right", fontsize=7.3)
    ax.set_title("(a) Calibrated 90%-CI UQ Coverage", fontweight="bold")

    # Panel (b): Mean Epistemic Uncertainty & Error-Uncertainty Correlation
    ax = axes[1]
    w = 0.36
    ax.bar(x - w / 2, df_uq["mean_epi_std_phi"].values * 1e2, w, color=C_AMBER, edgecolor=C_CHAR, lw=0.65,
           label="Mean $\\sigma_{\\rm epi}(\\phi)$ [$\\times 10^{-2}$]", alpha=0.92)
    ax.bar(x + w / 2, df_uq["err_uncertainty_corr"].values * 10.0, w, color=C_BLUE, edgecolor=C_CHAR, lw=0.65,
           label="Corr($|\\mathrm{err}|, \\sigma_{\\rm epi}$) [$\\times 10$]", alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(short_sp, fontsize=7.8)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_ylabel("Scaled UQ Diagnostic")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=7.0)
    ax.set_title("(b) OOD Uncertainty Awareness", fontweight="bold")

    # Panel (c): Wall-Clock Runtime & Speedup (Log Scale)
    ax = axes[2]
    labels = ["FEM\n32×32", "FEM\n64×64", "DI-PI-FNO\n(1×, 32²)", "DI-PI-FNO\n(5-Ens, 32²)", "DI-PI-FNO\n(1×, 64²)"]
    times_ms = [
        sp["fem_32x32_traj_ms"],
        sp["fem_64x64_traj_ms"],
        sp["dipifno_single_32_ms"],
        sp["dipifno_ens5_32_ms"],
        sp["dipifno_single_64_ms"],
    ]
    cols = [C_CHAR, C_VERM, C_GREEN, C_BLUE, C_PURPLE]
    xb = np.arange(len(labels))
    bars = ax.bar(xb, times_ms, color=cols, edgecolor=C_CHAR, lw=0.7, width=0.6, alpha=0.92)
    ax.set_yscale("log")
    for b, t_v in zip(bars, times_ms):
        ax.text(b.get_x() + b.get_width() / 2, t_v * 1.25, f"{t_v:.1f} ms", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels, fontsize=7.2)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_ylim(1.0, max(times_ms) * 5.2)
    ax.set_ylabel("5-Stage 2D Trajectory Runtime [ms]")
    ax.grid(True, which="both", axis="y")
    ax.set_title(f"(c) Real-Time Speedup ({sp['speedup_64_single']:.0f}× at 64²)", fontweight="bold")

    _save(fig, "fig6_uq_calibration_speedup")


def plot_fig7_ct_vnotch_and_active_learning() -> None:
    """Figure 7: Unstructured V-Notched ASTM E647 C(T) 4-Field Benchmark & Closed-Loop Active-Learning FE Fallback."""
    ct_npz_path = os.path.join(RESULTS_DIR, "ct_vnotch_fields.npz")
    ct_csv_path = os.path.join(RESULTS_DIR, "ct_vnotch_benchmark.csv")
    al_csv_path = os.path.join(RESULTS_DIR, "active_learning_ood.csv")
    if not (os.path.exists(ct_npz_path) and os.path.exists(ct_csv_path) and os.path.exists(al_csv_path)):
        print("  [Skipping fig7: run `python -m src.ct_and_active_studies` to generate extension data]")
        return

    ct = np.load(ct_npz_path)
    df_ct = pd.read_csv(ct_csv_path)
    df_al = pd.read_csv(al_csv_path)

    coords = ct["coords"]
    tris = ct["triangles"]
    mask = ct["mask"]
    pred_g = ct["dipifno_grid"]
    xlim = tuple(float(v) for v in ct["xlim"])
    ylim = tuple(float(v) for v in ct["ylim"])
    tip_x = float(ct["tip_x"][0])

    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.0), gridspec_kw={"wspace": 0.34, "hspace": 0.36})

    # --- Panel (a): Graded Unstructured Triangular ASTM E647 C(T) V-Notch Mesh ---
    ax = axes[0, 0]
    triang = mtri.Triangulation(coords[:, 0], coords[:, 1], tris)
    ax.triplot(triang, linewidth=0.38, color=C_BLUE, alpha=0.85)
    ax.scatter([tip_x], [0.0], c=C_VERM, s=34, zorder=5, edgecolors="white", lw=0.6)
    ax.annotate("V-notch tip\n$a_0 = 6.35$ mm", xy=(tip_x, 0.0), xytext=(tip_x + 1.5, -2.0),
                fontsize=7.6, color=C_VERM, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.2),
                arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.0))
    ax.text(4.3, 0.0, "Open\nV-notch\n$M=0$", ha="center", va="center", fontsize=7.5, color=C_CHAR, fontweight="bold")
    pad_x = 0.05 * (xlim[1] - xlim[0])
    pad_y = 0.06 * (ylim[1] - ylim[0])
    ax.set_aspect("equal")
    ax.set_xlim(xlim[0] - pad_x, xlim[1] + pad_x)
    ax.set_ylim(ylim[0] - pad_y, ylim[1] + pad_y)
    ax.grid(False)
    _enable_minor_ticks(ax)
    ax.set_xlabel("$x$ [mm]")
    ax.set_ylabel("$y$ [mm]")
    ax.set_title(f"(a) ASTM E647 C(T) Mesh ({len(tris):,} tri., {len(coords):,} nodes)", fontsize=8.8, fontweight="bold", pad=6)

    def _plot_masked_ct_field(ax_f, arr2d, cmap, vmin, vmax, title, clabel):
        ny_g, nx_g = arr2d.shape
        xs = np.linspace(xlim[0], xlim[1], nx_g)
        ys = np.linspace(ylim[0], ylim[1], ny_g)
        X, Y = np.meshgrid(xs, ys)
        z_masked = np.ma.masked_where(mask < 0.5, np.clip(arr2d, vmin, vmax))
        cmap_obj = plt.get_cmap(cmap).copy()
        cmap_obj.set_bad(color="white")
        im = ax_f.pcolormesh(X, Y, z_masked, shading="gouraud", cmap=cmap_obj, vmin=vmin, vmax=vmax, rasterized=True)
        # Clean specimen outline matching Paper 01's floating-specimen framing inside the axis ticks
        y_lip = 0.34 * (tip_x - xlim[0])
        outline_x = [xlim[0], xlim[1], xlim[1], xlim[0], xlim[0], tip_x, xlim[0], xlim[0]]
        outline_y = [ylim[0], ylim[0], ylim[1], ylim[1], y_lip, 0.0, -y_lip, ylim[0]]
        ax_f.plot(outline_x, outline_y, color="#334155", lw=0.65, zorder=6)
        ax_f.set_aspect("equal")
        ax_f.set_xlim(xlim[0] - pad_x, xlim[1] + pad_x)
        ax_f.set_ylim(ylim[0] - pad_y, ylim[1] + pad_y)
        ax_f.grid(False)
        _enable_minor_ticks(ax_f)
        ax_f.set_xlabel("$x$ [mm]")
        ax_f.set_title(title, fontsize=8.8, fontweight="bold", pad=6)
        _add_side_cbar(ax_f, im, label=clabel, n_ticks=5)

    # --- Panel (b): Blind X70 C(T) Masked DI-PI-FNO Hydrogen c_L / c_env ---
    c_max = max(float(pred_g[0][mask > 0.5].max()), 1.08)
    _plot_masked_ct_field(
        axes[0, 1], pred_g[0], "RdYlBu_r", 0.0, c_max,
        "(b) Blind X70 C(T): Masked DI-PI-FNO $c_L/c_{\\rm env}$", "$c_L/c_{\\rm env}$",
    )
    axes[0, 1].set_yticklabels([])

    # --- Panel (c): Blind X70 C(T) Masked DI-PI-FNO Equivalent Plastic Strain eq_p [%] ---
    ep_max = max(float(pred_g[3][mask > 0.5].max()), 1.0)
    _plot_masked_ct_field(
        axes[0, 2], pred_g[3], "plasma", 0.0, ep_max,
        "(c) Blind X70 C(T): Masked DI-PI-FNO $\\bar{\\varepsilon}^p$", "$\\bar{\\varepsilon}^p$ [%]",
    )
    axes[0, 2].set_yticklabels([])

    # --- Panel (d): Head-to-Head 4-Field Blind X70 C(T) Benchmark ---
    ax = axes[1, 0]
    sub_x70 = df_ct[df_ct["split"] == "CT Blind X70 Steel"]
    m_order = [
        ("Unstructured DeepONet (Raw)", "DeepONet\n(Raw Nodes)"),
        ("Unstructured DI-DeepONet", "DI-DeepONet\n(Nodes)"),
        ("Vanilla Masked FNO (Raw)", "Vanilla\nMasked FNO"),
        ("Masked DI-PI-FNO (Proposed)", "Masked\nDI-PI-FNO"),
    ]
    x = np.arange(len(m_order))
    w = 0.36
    v_mean = [float(sub_x70[sub_x70["model"] == m]["mean_4field"].values[0]) * 100.0 for m, _ in m_order]
    v_ep = [float(sub_x70[sub_x70["model"] == m]["eq_p"].values[0]) * 100.0 for m, _ in m_order]

    b1 = ax.bar(x - w / 2, v_mean, w, color=C_BLUE, edgecolor=C_CHAR, lw=0.65, alpha=0.92, label="Mean 4-Field Rel-$L_2$")
    b2 = ax.bar(x + w / 2, v_ep, w, color=C_GREEN, edgecolor=C_CHAR, lw=0.65, alpha=0.92, label="Plastic Strain $\\bar{\\varepsilon}^p$")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in m_order], fontsize=7.3)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_ylabel("Blind X70 C(T) Rel-$L_2$ Error [%]")
    ax.set_ylim(0, max(max(v_mean), max(v_ep)) * 1.22)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.2)
    ax.set_title("(d) Unstructured C(T) Blind X70 Benchmark", fontsize=8.8, fontweight="bold", pad=6)

    # --- Panel (e): Closed-Loop Active-Learning FE Fallback Error Collapse (Split B) ---
    ax = axes[1, 1]
    uq_df = df_al[df_al["strategy"] == "Uncertainty-Guided (DI-PI-FNO)"].sort_values("K_queries")
    rd_df = df_al[df_al["strategy"] == "Random Fallback"].sort_values("K_queries")
    ax.plot(rd_df["K_queries"], rd_df["rel_l2_mean"] * 100.0, color=C_VERM, ls="--", marker="s", ms=6.2,
            mfc="white", mew=1.4, lw=1.8, label="Random FE Fallback")
    ax.plot(uq_df["K_queries"], uq_df["rel_l2_mean"] * 100.0, color=C_GREEN, ls="-", marker="o", ms=6.5,
            lw=2.1, label="UQ-Guided Fallback ($\\sigma_{\\rm epi}$)")
    for k_v, e_u, e_r in zip(uq_df["K_queries"], uq_df["rel_l2_mean"] * 100.0, rd_df["rel_l2_mean"] * 100.0):
        if k_v in (2, 4):
            ax.annotate(f"{e_u:.1f}%", (k_v, e_u), textcoords="offset points", xytext=(0, -13),
                        ha="center", fontsize=7.3, color=C_GREEN, fontweight="bold")
            ax.annotate(f"{e_r:.1f}%", (k_v, e_r), textcoords="offset points", xytext=(9, 6),
                        ha="center", fontsize=7.3, color=C_VERM, fontweight="bold")
    ax.annotate("$-28.6\\%$ vs.\nRandom", xy=(4.0, 5.1), xytext=(2.5, 13.8),
                fontsize=7.6, color=C_GREEN, fontweight="bold",
                bbox=dict(facecolor="#ECFDF5", edgecolor=C_GREEN, lw=0.7, pad=2.0),
                arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.0))
    ax.set_xticks([0, 2, 4, 6])
    ax.set_xlabel("Active-learning FE fallback queries $K$")
    ax.set_ylabel("Untouched Split B OOD Rel-$L_2$ [%]")
    ax.set_ylim(2.0, 24.5)
    ax.grid(True)
    _enable_minor_ticks(ax)
    ax.legend(loc="upper right", fontsize=7.3)
    ax.set_title("(e) Closed-Loop Active-Learning FE Fallback", fontsize=8.8, fontweight="bold", pad=6)

    # --- Panel (f): Epistemic Std & Sieverts BC Contraction under Active Fallback ---
    ax = axes[1, 2]
    l1, = ax.plot(uq_df["K_queries"], uq_df["epi_phi"] * 1e2, color=C_BLUE, marker="o", ms=6.0, lw=2.0,
                  label="Mean $\\sigma_{\\rm epi}(\\phi)$ [$\\times 10^{-2}$]")
    l2, = ax.plot(uq_df["K_queries"], uq_df["bc_rmse"] * 1e2, color=C_AMBER, ls="-.", marker="^", ms=6.0, lw=1.9,
                  label="Sieverts BC RMSE [$\\times 10^{-2}$]")
    ax.set_xticks([0, 2, 4, 6])
    ax.set_xlabel("Active-learning FE fallback queries $K$")
    ax.set_ylabel("Epistemic Std & BC RMSE [$\\times 10^{-2}$]")
    ax.set_ylim(0.0, 3.4)
    ax.grid(True)
    _enable_minor_ticks(ax)

    ax_r = ax.twinx()
    l3, = ax_r.plot(uq_df["K_queries"], uq_df["cov90"] * 100.0, color=C_PURPLE, ls=":", marker="D", ms=5.5, lw=1.8,
                    label="Empirical 90%-CI Cov. [%]")
    ax_r.axhline(90.0, color=C_CHAR, ls="--", lw=0.9, alpha=0.6)
    ax_r.set_ylabel("90%-CI Coverage [%]", color=C_PURPLE)
    ax_r.tick_params(axis="y", colors=C_PURPLE)
    ax_r.set_ylim(82.0, 102.0)

    lines = [l1, l2, l3]
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", bbox_to_anchor=(0.98, 0.50), fontsize=7.0)
    ax.set_title("(f) UQ Contraction ($5.7\\times$) & BC Tightening", fontsize=8.8, fontweight="bold", pad=6)

    _save(fig, "fig7_ct_vnotch_and_active_learning")


def generate_all_figures() -> None:
    print("Generating publication-quality 600-DPI SciencePlots figures for Paper 07...")
    plot_fig1_architecture()
    plot_fig2_benchmark_bars()
    plot_fig3_ood_freq_fields()
    plot_fig4_blind_x70_and_sr64()
    plot_fig5_ablation_and_physics()
    plot_fig6_uq_and_speedup()
    plot_fig7_ct_vnotch_and_active_learning()
    print(f"All figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    generate_all_figures()

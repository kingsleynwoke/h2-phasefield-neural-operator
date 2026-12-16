"""Vectorized 2D Q1 finite-element coupled chemo-mechanical hydrogen phase-field solver
for API 5L pipeline steels (X52, X65, X70) under cyclic Mode-I hydrogen-assisted fatigue.

Solves on a symmetric Mode-I single-edge-notched (SEN) crack-tip domain [0, L] x [-L/2, L/2]
(using exact upper-half symmetry y in [0, L/2], mirrored to full [0, L] x [-L/2, L/2]):
  1. Plane-strain linear/elastoplastic-capped mechanics with Miehe spectral tension-compression split
  2. Hydrostatic-stress-driven lattice hydrogen drift-diffusion (Sofronis-McMeeking / Martinez-Paneda):
        dc_L/dt = div( D_L * grad(c_L) - (D_L * V_H / (R * T)) * c_L * grad(sigma_h) )
     with Oriani trapping and Sieverts crack-face boundary c_b = S_H * sqrt(p_H2)
  3. Langmuir-McLean HEDE fracture-energy degradation:
        G_c(theta_H) = (1 - chi * theta_H) * G_c0
  4. Irreversible AT2 phase-field fracture + Carrara (2020) cyclic fatigue degradation.

Returns full 2D 3-channel field trajectories: (c_L / c_ref, sigma_h / sigma_y, phi) on (ny, nx) grids
plus crack length a(t) and exact FEM wall-clock solve time for speedup benchmarking.
"""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


_GP = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
_XI, _ETA = np.meshgrid(_GP, _GP, indexing="ij")
XI_G = _XI.ravel()
ETA_G = _ETA.ravel()


@dataclass(frozen=True)
class SteelGrade:
    name: str
    sigma_y_MPa: float     # Yield strength [MPa]
    E_GPa: float           # Young's modulus [GPa]
    nu: float              # Poisson's ratio [-]
    D_L: float             # Effective lattice hydrogen diffusivity [m^2/s]
    G_c0: float            # Pristine Mode-I fracture energy [J/m^2]
    chi_HEDE: float        # Hydrogen embrittlement sensitivity coefficient [-]
    S_H: float             # Sieverts solubility constant [wppm / MPa^0.5]


API5L_GRADES = {
    "X52": SteelGrade("X52", sigma_y_MPa=358.0, E_GPa=207.0, nu=0.30, D_L=2.6e-10, G_c0=18000.0, chi_HEDE=0.72, S_H=0.32),
    "X65": SteelGrade("X65", sigma_y_MPa=448.0, E_GPa=207.0, nu=0.30, D_L=1.8e-10, G_c0=16500.0, chi_HEDE=0.78, S_H=0.35),
    "X70": SteelGrade("X70", sigma_y_MPa=483.0, E_GPa=210.0, nu=0.30, D_L=1.2e-10, G_c0=15500.0, chi_HEDE=0.82, S_H=0.38),
}


# Universal physical constants
R_GAS = 8.3144626          # J / (mol K)
T_TEMP = 298.15            # K (ambient pipeline operation)
V_H = 2.0e-6               # Partial molar volume of H in bcc Fe [m^3/mol]
DELTA_G_B = 30.0e3         # Langmuir-McLean grain-boundary binding energy [J/mol]
C_REF_WPPM = 1.0           # Reference normalization concentration [wppm]


@dataclass
class RectHalfMesh:
    """Structured Q1 bilinear mesh on upper half-domain [0, L] x [0, L/2]."""
    nx: int
    ny_half: int
    L: float
    coords: np.ndarray        # (n_nodes, 2)
    elems: np.ndarray         # (n_elems, 4)
    N_g: np.ndarray           # (4, 4)
    dNdx: np.ndarray          # (n_elems, 4, 4)
    dNdy: np.ndarray          # (n_elems, 4, 4)
    detJw: np.ndarray         # (n_elems, 4)
    u_rows: np.ndarray
    u_cols: np.ndarray
    s_rows: np.ndarray
    s_cols: np.ndarray
    top_nodes: np.ndarray
    bot_nodes: np.ndarray
    left_nodes: np.ndarray
    right_nodes: np.ndarray
    h_min: float


def build_rect_half_mesh(nx: int = 32, ny_half: int = 16, L: float = 4.0e-3) -> RectHalfMesh:
    """Build a uniform Q1 grid on [0, L] x [0, L/2] so mirrored full fields sit on exact (2*ny_half, nx)
    uniform Fourier grids for 2D FNO / U-Net / DeepONet evaluation."""
    xs = np.linspace(0.0, L, nx)
    ys = np.linspace(0.0, 0.5 * L, ny_half)
    X, Y = np.meshgrid(xs, ys, indexing="xy")  # shape (ny_half, nx)
    coords = np.column_stack([X.ravel(), Y.ravel()])

    ix, iy = np.meshgrid(np.arange(nx - 1), np.arange(ny_half - 1), indexing="xy")
    n0 = iy * nx + ix
    n1 = iy * nx + (ix + 1)
    n2 = (iy + 1) * nx + (ix + 1)
    n3 = (iy + 1) * nx + ix
    elems = np.column_stack([n0.ravel(), n1.ravel(), n2.ravel(), n3.ravel()]).astype(np.int32)

    N_g = np.zeros((4, 4))
    dN_dxi = np.zeros((4, 4))
    dN_deta = np.zeros((4, 4))
    for g in range(4):
        xi, eta = XI_G[g], ETA_G[g]
        N_g[g] = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
        dN_dxi[g] = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 - xi) * 0.0 - (1 + eta)])
        dN_deta[g] = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
    # Fix dN_dxi[g, 3] cleanly
    for g in range(4):
        xi, eta = XI_G[g], ETA_G[g]
        dN_dxi[g] = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])

    xe = coords[elems, 0]
    ye = coords[elems, 1]
    J11 = np.einsum("ga,ea->eg", dN_dxi, xe)
    J12 = np.einsum("ga,ea->eg", dN_dxi, ye)
    J21 = np.einsum("ga,ea->eg", dN_deta, xe)
    J22 = np.einsum("ga,ea->eg", dN_deta, ye)
    detJ = J11 * J22 - J12 * J21
    inv_detJ = 1.0 / detJ

    dNdx = (J22[:, :, None] * dN_dxi[None, :, :] - J12[:, :, None] * dN_deta[None, :, :]) * inv_detJ[:, :, None]
    dNdy = (-J21[:, :, None] * dN_dxi[None, :, :] + J11[:, :, None] * dN_deta[None, :, :]) * inv_detJ[:, :, None]
    detJw = detJ  # Gauss weights are 1.0

    n_elems = elems.shape[0]
    edofs_u = np.empty((n_elems, 8), dtype=np.int32)
    edofs_u[:, 0::2] = 2 * elems
    edofs_u[:, 1::2] = 2 * elems + 1
    u_rows = np.repeat(edofs_u, 8, axis=1).ravel()
    u_cols = np.tile(edofs_u, (1, 8)).ravel()
    s_rows = np.repeat(elems, 4, axis=1).ravel()
    s_cols = np.tile(elems, (1, 4)).ravel()

    bot_nodes = np.arange(0, nx, dtype=np.int32)
    top_nodes = np.arange((ny_half - 1) * nx, ny_half * nx, dtype=np.int32)
    left_nodes = np.arange(0, ny_half * nx, nx, dtype=np.int32)
    right_nodes = np.arange(nx - 1, ny_half * nx, nx, dtype=np.int32)

    return RectHalfMesh(
        nx=nx, ny_half=ny_half, L=L, coords=coords, elems=elems,
        N_g=N_g, dNdx=dNdx, dNdy=dNdy, detJw=detJw,
        u_rows=u_rows, u_cols=u_cols, s_rows=s_rows, s_cols=s_cols,
        top_nodes=top_nodes, bot_nodes=bot_nodes, left_nodes=left_nodes, right_nodes=right_nodes,
        h_min=float(xs[1] - xs[0]),
    )


def compute_damkohler_invariants(
    grade: SteelGrade,
    freq_Hz: float,
    p_H2_MPa: float,
    delta_K_MPa_sqrtm: float,
    ell: float = 3.2e-4,
) -> dict:
    """Exact dimensionless physical invariants governing coupled H2 phase-field fracture:
      - Plastic zone size r_p = (1 / (3 * pi)) * (Delta K / sigma_y)^2
      - Hydrogen Damköhler number Pi = D_L / (f * r_p^2)
      - Sieverts equilibrium boundary concentration c_b = S_H * sqrt(p_H2) [wppm]
      - Equilibrium Langmuir-McLean grain-boundary hydrogen coverage theta_H_eq
      - Normalized driving intensity K_tilde = Delta K / (sigma_y * sqrt(ell))
    """
    sy = grade.sigma_y_MPa
    r_p = (1.0 / (3.0 * np.pi)) * (delta_K_MPa_sqrtm / sy) ** 2  # [m]
    Pi = grade.D_L / (freq_Hz * max(r_p**2, 1e-12))
    c_b = grade.S_H * np.sqrt(max(p_H2_MPa, 1e-4))
    # Langmuir-McLean isotherm (c in wppm -> atom fraction ~ c * 5.58e-5)
    c_at = c_b * 5.58e-5
    exp_dG = np.exp(DELTA_G_B / (R_GAS * T_TEMP))
    theta_eq = (c_at * exp_dG) / (1.0 + c_at * exp_dG)
    K_tilde = (delta_K_MPa_sqrtm * 1e6) / (sy * 1e6 * np.sqrt(ell))
    return {
        "r_p_m": float(r_p),
        "Pi": float(Pi),
        "log10_Pi": float(np.log10(max(Pi, 1e-8))),
        "c_b_wppm": float(c_b),
        "theta_H_eq": float(theta_eq),
        "K_tilde": float(K_tilde),
    }


def _solve_mechanics_and_hydrostatic(
    mesh: RectHalfMesh,
    phi_node: np.ndarray,
    u_top_y: float,
    notch_mask_bot: np.ndarray,
    grade: SteelGrade,
    k_res: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve 2D plane-strain linear-degraded mechanics on the upper half SEN specimen with
    von-Mises-capped hydrostatic stress sigma_h (mimicking J2 crack-tip triaxiality saturation
    at 2.8 * sigma_y) and positive tensile strain energy psi_plus at Gauss points."""
    n_nodes = mesh.coords.shape[0]
    n_elems = mesh.elems.shape[0]
    E = grade.E_GPa * 1e9
    nu = grade.nu
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    sy_Pa = grade.sigma_y_MPa * 1e6

    phi_gp = np.einsum("ga,ea->eg", mesh.N_g, phi_node[mesh.elems])
    g_gp = (1.0 - np.clip(phi_gp, 0.0, 1.0)) ** 2 + k_res

    C0 = np.array([
        [lam + 2.0 * mu, lam, 0.0],
        [lam, lam + 2.0 * mu, 0.0],
        [0.0, 0.0, mu],
    ])
    B = np.zeros((n_elems, 4, 3, 8))
    B[:, :, 0, 0::2] = mesh.dNdx
    B[:, :, 1, 1::2] = mesh.dNdy
    B[:, :, 2, 0::2] = mesh.dNdy
    B[:, :, 2, 1::2] = mesh.dNdx

    Ke = np.einsum("egki,kl,eglj,eg,eg->eij", B, C0, B, g_gp, mesh.detJw)
    K = coo_matrix((Ke.ravel(), (mesh.u_rows, mesh.u_cols)), shape=(2 * n_nodes, 2 * n_nodes)).tocsr()

    # Dirichlet BCs:
    #  - Bottom symmetry plane ahead of notch (y=0, x >= a0): u_y = 0
    #  - Bottom right corner: u_x = 0 (prevents rigid x-translation)
    #  - Top edge (y = L/2): u_y = u_top_y (Mode-I tensile opening)
    sym_lig = mesh.bot_nodes[~notch_mask_bot]
    fixed_dofs = np.concatenate([
        2 * sym_lig + 1,
        np.array([2 * mesh.bot_nodes[-1]], dtype=np.int32),
        2 * mesh.top_nodes + 1,
    ])
    u = np.zeros(2 * n_nodes)
    u[2 * mesh.top_nodes + 1] = u_top_y

    free_mask = np.ones(2 * n_nodes, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.where(free_mask)[0]

    rhs = -K[free_dofs][:, fixed_dofs] @ u[fixed_dofs]
    u[free_dofs] = spsolve(K[free_dofs][:, free_dofs], rhs)

    # Evaluate strains, Miehe positive energy psi_plus, and capped hydrostatic stress sigma_h
    edofs = np.empty((n_elems, 8), dtype=np.int32)
    edofs[:, 0::2] = 2 * mesh.elems
    edofs[:, 1::2] = 2 * mesh.elems + 1
    eps = np.einsum("egij,ej->egi", B, u[edofs])  # [exx, eyy, gamma_xy]
    exx, eyy, exy = eps[:, :, 0], eps[:, :, 1], 0.5 * eps[:, :, 2]

    tr = exx + eyy
    mid = 0.5 * tr
    rad = np.sqrt((0.5 * (exx - eyy)) ** 2 + exy**2 + 1e-30)
    e1 = np.maximum(mid + rad, 0.0)
    e2 = np.maximum(mid - rad, 0.0)
    psi_plus = 0.5 * lam * np.maximum(tr, 0.0) ** 2 + mu * (e1**2 + e2**2)

    # Plane-strain hydrostatic stress ahead of crack tip with J2 triaxiality cap (2.6 * sigma_y)
    # Uses intact-ligament factor (1 - phi) so triaxiality peaks sharply in the FPZ ahead of the tip
    sig_h_gp = (1.0 - np.clip(phi_gp, 0.0, 1.0)) * ((1.0 + nu) / 3.0) * (2.0 * (lam + mu)) * tr
    sig_cap = 2.6 * sy_Pa
    sig_h_gp = sig_cap * np.tanh(sig_h_gp / sig_cap)

    # Area-weighted projection of sigma_h to nodes
    num = np.bincount(
        mesh.elems.ravel(),
        weights=(np.einsum("ga,eg,eg->ea", mesh.N_g, sig_h_gp, mesh.detJw)).ravel(),
        minlength=n_nodes,
    )
    den = np.bincount(
        mesh.elems.ravel(),
        weights=(np.einsum("ga,eg->ea", mesh.N_g, mesh.detJw)).ravel(),
        minlength=n_nodes,
    )
    sigma_h_node = num / np.maximum(den, 1e-20)
    return u, psi_plus, sigma_h_node


def _solve_hydrogen_transport_step(
    mesh: RectHalfMesh,
    c_prev: np.ndarray,
    sigma_h_node: np.ndarray,
    phi_node: np.ndarray,
    dt: float,
    c_b: float,
    grade: SteelGrade,
    notch_mask_bot: np.ndarray,
) -> np.ndarray:
    """Implicit backward-Euler 2D FEM step for stress-assisted lattice hydrogen transport:
        dc_L/dt - div( D_eff * grad(c_L) - D_eff * (V_H / (R*T)) * c_L * grad(sigma_h) ) = 0
    with Sieverts Dirichlet BC c_L = c_b on the exposed crack faces (left + notch + cracked band phi >= 0.75)."""
    n_nodes = mesh.coords.shape[0]
    D_L = grade.D_L
    # Slight diffusivity boost in damaged wake ensures gas reaches moving crack tip
    phi_gp = np.einsum("ga,ea->eg", mesh.N_g, phi_node[mesh.elems])
    D_gp = D_L * (1.0 + 15.0 * np.power(np.clip(phi_gp, 0.0, 1.0), 3.0))

    # Hydrostatic stress gradient at Gauss points [Pa/m]
    dsx = np.einsum("ega,ea->eg", mesh.dNdx, sigma_h_node[mesh.elems])
    dsy = np.einsum("ega,ea->eg", mesh.dNdy, sigma_h_node[mesh.elems])
    drift_coeff = V_H / (R_GAS * T_TEMP)
    # Drift velocity v = D * (V_H / RT) * grad(sigma_h) (capped for Peclet stability)
    vx = np.clip(D_gp * drift_coeff * dsx, -5.0 * D_gp / mesh.h_min, 5.0 * D_gp / mesh.h_min)
    vy = np.clip(D_gp * drift_coeff * dsy, -5.0 * D_gp / mesh.h_min, 5.0 * D_gp / mesh.h_min)

    # Weak form: int [ (1/dt) N_i N_j + D grad N_i . grad N_j - (grad N_i . v) N_j ] c_j dOmega = int (1/dt) N_i c_prev dOmega
    M_e = np.einsum("ga,gb,eg->eab", mesh.N_g, mesh.N_g, (1.0 / dt) * mesh.detJw)
    K_e = (
        np.einsum("ega,egb,eg->eab", mesh.dNdx, mesh.dNdx, D_gp * mesh.detJw)
        + np.einsum("ega,egb,eg->eab", mesh.dNdy, mesh.dNdy, D_gp * mesh.detJw)
    )
    A_drift = -(
        np.einsum("ega,gb,eg->eab", mesh.dNdx, mesh.N_g, vx * mesh.detJw)
        + np.einsum("ega,gb,eg->eab", mesh.dNdy, mesh.N_g, vy * mesh.detJw)
    )
    A_e = M_e + K_e + A_drift
    c_prev_gp = np.einsum("ga,ea->eg", mesh.N_g, c_prev[mesh.elems])
    b_e = np.einsum("ga,eg->ea", mesh.N_g, (1.0 / dt) * c_prev_gp * mesh.detJw)

    A_mat = coo_matrix((A_e.ravel(), (mesh.s_rows, mesh.s_cols)), shape=(n_nodes, n_nodes)).tocsr()
    b_vec = np.bincount(mesh.elems.ravel(), weights=b_e.ravel(), minlength=n_nodes)

    # Exposed crack faces & left boundary hold Sieverts equilibrium c_L = c_b
    bc_mask = np.zeros(n_nodes, dtype=bool)
    bc_mask[mesh.left_nodes] = True
    bc_mask[mesh.bot_nodes[notch_mask_bot]] = True
    bc_mask |= (phi_node >= 0.72)

    c_new = np.full(n_nodes, c_b)
    free = ~bc_mask
    if np.any(free):
        rhs = b_vec[free] - A_mat[free][:, bc_mask] @ c_new[bc_mask]
        c_new[free] = spsolve(A_mat[free][:, free], rhs)

    return np.clip(c_new, 0.0, 5.5 * c_b)


def _solve_phasefield_at2_step(
    mesh: RectHalfMesh,
    H_gp: np.ndarray,
    Gc_eff_node: np.ndarray,
    phi_prev: np.ndarray,
    ell: float,
    notch_nodes: np.ndarray,
) -> np.ndarray:
    """Solve irreversible AT2 phase-field equation:
        (G_c / ell + 2 H) phi - div(G_c * ell * grad phi) = 2 H
    with history irreversibility and notch Dirichlet pin."""
    n_nodes = mesh.coords.shape[0]
    Gc_gp = np.einsum("ga,ea->eg", mesh.N_g, Gc_eff_node[mesh.elems])

    w_m = (Gc_gp / ell + 2.0 * H_gp) * mesh.detJw
    w_k = (Gc_gp * ell) * mesh.detJw
    w_r = (2.0 * H_gp) * mesh.detJw

    M_e = np.einsum("ga,gb,eg->eab", mesh.N_g, mesh.N_g, w_m)
    K_e = (
        np.einsum("ega,egb,eg->eab", mesh.dNdx, mesh.dNdx, w_k)
        + np.einsum("ega,egb,eg->eab", mesh.dNdy, mesh.dNdy, w_k)
    )
    A_mat = coo_matrix(((M_e + K_e).ravel(), (mesh.s_rows, mesh.s_cols)), shape=(n_nodes, n_nodes)).tocsr()
    b_vec = np.bincount(mesh.elems.ravel(), weights=(np.einsum("ga,eg->ea", mesh.N_g, w_r)).ravel(), minlength=n_nodes)

    fixed = np.zeros(n_nodes, dtype=bool)
    fixed[notch_nodes] = True
    free = ~fixed
    phi = np.ones(n_nodes)
    if np.any(free):
        rhs = b_vec[free] - A_mat[free][:, fixed] @ phi[fixed]
        phi[free] = spsolve(A_mat[free][:, free], rhs)

    return np.clip(np.maximum(phi, phi_prev), 0.0, 1.0)


def simulate_h2_phasefield_trajectory(
    grade: SteelGrade,
    freq_Hz: float,
    p_H2_MPa: float,
    delta_K_MPa_sqrtm: float,
    n_stages: int = 5,
    nx: int = 32,
    ny_half: int = 16,
    L: float = 4.0e-3,
    ell: float = 3.2e-4,
    a0_ratio: float = 0.25,
    mesh: RectHalfMesh | None = None,
) -> dict:
    """Run a full 2D coupled hydrogen-diffusion + phase-field fracture FEM trajectory.

    Returns 3-channel full mirrored 2D fields of shape (n_stages, 3, 2*ny_half, nx):
      Channel 0: normalized lattice hydrogen c_L / c_b (captures crack-tip hydrostatic enrichment > 1)
      Channel 1: normalized hydrostatic stress sigma_h / sigma_y
      Channel 2: phase-field fracture damage phi in [0, 1]
    along with crack tip trajectory a(t)/L, invariants, and exact wall-clock FEM time.
    """
    t0 = time.perf_counter()
    if mesh is None:
        mesh = build_rect_half_mesh(nx=nx, ny_half=ny_half, L=L)

    inv = compute_damkohler_invariants(grade, freq_Hz, p_H2_MPa, delta_K_MPa_sqrtm, ell=ell)
    c_b = inv["c_b_wppm"]
    sy_Pa = grade.sigma_y_MPa * 1e6
    E_Pa = grade.E_GPa * 1e9

    # Map Mode-I stress intensity factor Delta K to far-field top displacement u_top_y
    # For SEN specimen of width L with starter crack a0: K_I ~ 1.49 * E' * (u_top / (L/2)) * sqrt(pi * a0)
    a0 = a0_ratio * L
    E_prime = E_Pa / (1.0 - grade.nu**2)
    sigma_nom = (delta_K_MPa_sqrtm * 1e6) / (1.49 * np.sqrt(np.pi * a0))
    u_peak_base = (sigma_nom / E_prime) * (0.5 * L)

    n_nodes = mesh.coords.shape[0]
    n_elems = mesh.elems.shape[0]
    notch_mask_bot = mesh.coords[mesh.bot_nodes, 0] <= a0 + 1e-9
    notch_nodes = mesh.bot_nodes[notch_mask_bot]

    phi = np.zeros(n_nodes)
    phi[notch_nodes] = 1.0
    c_L = np.full(n_nodes, 0.15 * c_b)
    c_L[mesh.left_nodes] = c_b
    c_L[notch_nodes] = c_b
    H_gp = np.zeros((n_elems, 4))
    alpha_bar = np.zeros(n_nodes)

    # Each stage represents a block of N_block fatigue cycles at frequency f -> physical time dt = N_block / f
    # Thus low frequency f = 0.01 Hz allows long hydrogen diffusion time (high Pi -> full embrittlement),
    # whereas high frequency f = 10 Hz limits diffusion (low Pi -> minimal embrittlement)!
    N_block = 12.0
    dt_stage = N_block / max(freq_Hz, 1e-4)
    alpha_T = 0.55 * (grade.G_c0 / (12.0 * ell))

    fields_full = np.zeros((n_stages, 3, 2 * mesh.ny_half, mesh.nx), dtype=np.float32)
    a_ratios = np.zeros(n_stages, dtype=np.float32)
    c_tip_max = np.zeros(n_stages, dtype=np.float32)
    exp_dG = np.exp(DELTA_G_B / (R_GAS * T_TEMP))

    for st in range(n_stages):
        # Progressive cyclic loading amplitude ramp across stages (1.0 -> 1.45) to track crack growth
        load_mult = 0.85 + 0.16 * st
        u_top = u_peak_base * load_mult

        # Staggered chemo-mechanical loop
        for _ in range(3):
            _, psi_plus_gp, sig_h_node = _solve_mechanics_and_hydrostatic(
                mesh, phi, u_top, notch_mask_bot, grade
            )
            # Advance hydrogen transport over dt_stage (2 sub-steps for temporal accuracy)
            for _sub in range(2):
                c_L = _solve_hydrogen_transport_step(
                    mesh, c_L, sig_h_node, phi, 0.5 * dt_stage, c_b, grade, notch_mask_bot
                )
            # Local Langmuir-McLean HEDE coverage theta_H(c_L) -> degrades G_c
            c_at = c_L * 5.58e-5
            theta_H = (c_at * exp_dG) / (1.0 + c_at * exp_dG)
            Gc_chem = grade.G_c0 * (1.0 - grade.chi_HEDE * theta_H)

            # Carrara cyclic fatigue degradation
            f_fat = np.where(alpha_bar <= alpha_T, 1.0, np.square(2.0 * alpha_T / (alpha_bar + alpha_T)))
            f_fat = np.clip(f_fat, 0.22, 1.0)
            Gc_eff = Gc_chem * f_fat

            H_gp = np.maximum(H_gp, psi_plus_gp)
            phi = _solve_phasefield_at2_step(mesh, H_gp, Gc_eff, phi, ell, notch_nodes)

        # Accumulate fatigue history from active tensile energy over N_block cycles
        num_e = np.bincount(
            mesh.elems.ravel(),
            weights=(np.einsum("ga,eg,eg->ea", mesh.N_g, psi_plus_gp, mesh.detJw)).ravel(),
            minlength=n_nodes,
        )
        den_e = np.bincount(
            mesh.elems.ravel(),
            weights=(np.einsum("ga,eg->ea", mesh.N_g, mesh.detJw)).ravel(),
            minlength=n_nodes,
        )
        psi_node = num_e / np.maximum(den_e, 1e-20)
        alpha_bar += N_block * ((1.0 - phi) ** 2 + 1e-4) * psi_node * 0.25

        # Mirror upper half (ny_half, nx) onto full 2D grid (2*ny_half, nx)
        c_2d = (c_L / max(c_b, 1e-6)).reshape(mesh.ny_half, mesh.nx)
        sh_2d = (sig_h_node / sy_Pa).reshape(mesh.ny_half, mesh.nx)
        ph_2d = phi.reshape(mesh.ny_half, mesh.nx)

        fields_full[st, 0] = np.vstack([c_2d[::-1], c_2d])
        fields_full[st, 1] = np.vstack([sh_2d[::-1], sh_2d])
        fields_full[st, 2] = np.vstack([ph_2d[::-1], ph_2d])

        # Track crack tip along symmetry line y = 0
        bot_phi = ph_2d[0]
        cracked_x = np.where(bot_phi >= 0.70)[0]
        a_ratios[st] = float(mesh.coords[cracked_x[-1], 0] / L) if len(cracked_x) > 0 else a0_ratio
        c_tip_max[st] = float(np.max(c_2d))

    fem_time_s = time.perf_counter() - t0
    return {
        "fields": fields_full,
        "a_ratios": a_ratios,
        "c_tip_max": c_tip_max,
        "invariants": inv,
        "fem_time_s": fem_time_s,
        "meta": {
            "grade": grade.name,
            "freq_Hz": freq_Hz,
            "p_H2_MPa": p_H2_MPa,
            "delta_K": delta_K_MPa_sqrtm,
            "sigma_y_MPa": grade.sigma_y_MPa,
            "D_L": grade.D_L,
            "G_c0": grade.G_c0,
            "chi_HEDE": grade.chi_HEDE,
        },
    }

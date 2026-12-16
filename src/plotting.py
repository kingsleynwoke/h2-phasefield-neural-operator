"""Publication-grade 600-DPI vector (PDF) + PNG figure generator for Paper 07 (CMAME):
Damköhler-Informed Neural Operators for 2D Coupled H2 Phase-Field Fracture.

Generates 6 figures from verified results/:
  fig1_architecture_overview   : 2D SEN H2 phase-field setup + Damköhler lift + DI-PI-FNO architecture
  fig2_benchmark_ood_bars      : Multi-model Rel-L2 comparison across ID, OOD Low-Freq, Blind X70, & 64x64 SR
  fig3_ood_freq_fields         : 2D spatial field comparison (FEM truth vs DI-PI-FNO vs Vanilla FNO + error + UQ) on OOD Low-Freq
  fig4_blind_x70_and_sr64      : Blind X70 steel transfer + Zero-Shot 64x64 super-resolution spatial fields & crack-axis profiles
  fig5_ablation_physics_audit  : Component ablation (Damköhler lift vs PDE/irrev loss), irreversibility violation, & training curves
  fig6_uq_calibration_speedup  : Epistemic uncertainty vs error correlation, 90%-CI coverage across splits, & FEM vs FNO speedup
"""
from __future__ import annotations
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


ROOT = os.path.dirname(os.path.dirname(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")
FIGURES_DIR = os.path.join(ROOT, "figures")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.6,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#1B365D"
C_TEAL = "#0E7C7B"
C_AMBER = "#D97706"
C_CRIMSON = "#B91C1C"
C_SLATE = "#475569"
C_PURPLE = "#6D28D9"


def _save(fig: plt.Figure, stem: str) -> None:
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIGURES_DIR, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIGURES_DIR, f"{stem}.png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_architecture() -> None:
    """Figure 1: 2D SEN coupled H2 phase-field setup + Damköhler-Informed PI-FNO architecture."""
    fig = plt.figure(figsize=(11.4, 3.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.95, 1.45], wspace=0.18)

    # Panel (a): 2D SEN specimen schematic
    ax0 = fig.add_subplot(gs[0])
    ax0.set_aspect("equal")
    ax0.add_patch(mpatches.Rectangle((0, -2.0), 4.0, 4.0, facecolor="#E2E8F0", edgecolor="#0F172A", lw=1.3))
    # Hydrogen-rich crack-tip halo
    ax0.add_patch(mpatches.Circle((1.15, 0.0), 0.55, facecolor="#99F6E4", edgecolor=C_TEAL, lw=1.0, ls="--", alpha=0.75))
    # Starter crack & growing phase-field band
    ax0.plot([0.0, 1.0], [0.0, 0.0], color="#0F172A", lw=3.0)
    ax0.plot([1.0, 2.05], [0.0, 0.0], color=C_CRIMSON, lw=2.5, ls="--")
    ax0.scatter([1.0], [0.0], c=C_CRIMSON, s=36, zorder=5)

    # Top/bottom cyclic Mode-I traction arrows
    for xp in [0.6, 1.5, 2.4, 3.3]:
        ax0.annotate("", xy=(xp, 2.55), xytext=(xp, 2.02), arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.3))
        ax0.annotate("", xy=(xp, -2.55), xytext=(xp, -2.02), arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.3))
    ax0.text(2.0, 2.72, "Cyclic Mode-I $\\Delta K(f)$, $u_y(t)$", ha="center", fontsize=8.5, color=C_NAVY, fontweight="bold")
    ax0.text(0.5, 0.32, "Notch $a_0$", ha="center", fontsize=7.8, fontweight="bold")
    ax0.text(2.2, 0.42, "Phase-field $\\phi(x,y)$", ha="center", fontsize=7.8, color=C_CRIMSON, fontweight="bold")
    ax0.annotate("Hydrostatic H$_2$\nenrichment $c_L(\\nabla\\sigma_h)$", xy=(1.35, -0.35), xytext=(2.1, -1.45),
                 fontsize=7.6, color=C_TEAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0))
    ax0.text(-0.55, 0.0, "Sieverts\n$c_L=c_b$\n($p_{\\mathrm{H}_2}$)", rotation=90, va="center", ha="center",
             fontsize=7.6, color="#1D4ED8", fontweight="bold")

    ax0.set_xlim(-0.95, 4.35)
    ax0.set_ylim(-2.85, 3.05)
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
        (0.2, 4.3, 3.0, 3.1, "#EFF6FF", C_NAVY,
         "Physical Inputs\n$(f, p_{\\mathrm{H}_2}, \\Delta K, \\sigma_y, D_L)$\n$\\downarrow$\nDamköhler Lift\n$\\Pi=D_L/(fr_p^2)$\n$\\theta_H^{\\rm eq}, \\tilde{K}, \\chi\\theta_H$"),
        (3.8, 4.3, 3.2, 3.1, "#ECFEFF", C_TEAL,
         "Grid Broadcast\n+ Coords $(x,y,r_{\\rm tip})$\n$\\downarrow$\n3 Spectral FNO Layers\n$\\mathcal{F}^{-1}(R_\\theta \\cdot \\mathcal{F}(v)) + Wv$\n(8×8 Fourier modes)"),
        (7.6, 4.3, 2.8, 3.1, "#FFFBEB", C_AMBER,
         "Hard Bounds Head\n$c_L/c_b = \\mathrm{softplus}(\\cdot)$\n$\\sigma_h/\\sigma_y \\in \\mathbb{R}$\n$\\phi = \\mathrm{sigmoid}(\\cdot)$\n5-Member Ensemble"),
        (11.0, 4.3, 2.8, 3.1, "#FEF2F2", C_CRIMSON,
         "2D Multi-Field Output\n+ Pixelwise UQ $\\sigma_{\\rm epi}$\n• $32\\times 32$ in 20 ms\n• Zero-shot $64\\times 64$\n• $59\\times$ CPU speedup"),
    ]
    for x0, y0, w, h, fc, ec, txt in blocks:
        ax1.add_patch(mpatches.FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.14", fc=fc, ec=ec, lw=1.4))
        ax1.text(x0 + w / 2, y0 + h / 2, txt, ha="center", va="center", fontsize=7.5, color="#0F172A")

    for x_a, x_b in [(3.35, 3.72), (7.15, 7.52), (10.55, 10.92)]:
        ax1.annotate("", xy=(x_b, 5.85), xytext=(x_a, 5.85), arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.6))

    # Bottom physics-informed loss bar
    ax1.add_patch(mpatches.FancyBboxPatch((0.6, 0.55), 12.8, 2.55, boxstyle="round,pad=0.14",
                                          fc="#F8FAFC", ec=C_PURPLE, lw=1.4, ls="--"))
    ax1.text(7.0, 2.55, "Composite Physics-Informed Operator Loss $\\mathcal{L}_{\\rm total}$",
             ha="center", va="center", fontsize=8.4, color=C_PURPLE, fontweight="bold")
    ax1.text(7.0, 1.42,
             "$\\mathcal{L}_{\\rm data}(c_L, \\sigma_h, \\phi) \\;+\\; \\lambda_{\\rm PDE}\\,\\|\\mathbf{J}_{\\rm drift\\!-\\!diff}(\\hat{c}_L, \\hat{\\sigma}_h) - \\mathbf{J}_{\\rm FEM}\\|^2$\n"
             "$+\\; \\lambda_{\\rm irrev}\\,\\|\\mathrm{ReLU}(\\phi_{t-1}-\\hat{\\phi}_t)\\|^2 \\;+\\; \\lambda_{\\rm BC}\\,\\|\\hat{c}_L|_{x=0}-1\\|^2 \\;+\\; \\lambda_{\\rm sym}\\,\\|\\hat{\\mathbf{Y}}(y)-\\hat{\\mathbf{Y}}(-y)\\|^2$",
             ha="center", va="center", fontsize=7.6, color="#1E293B")
    ax1.annotate("", xy=(7.0, 4.18), xytext=(7.0, 3.22), arrowprops=dict(arrowstyle="<->", color=C_PURPLE, lw=1.4))

    _save(fig, "fig1_architecture_overview")


def plot_fig2_benchmark_bars() -> None:
    """Figure 2: Multi-model Rel-L2 comparison across all 4 splits (ID, OOD Freq, Blind X70, 64x64 SR)."""
    df = pd.read_csv(os.path.join(RESULTS_DIR, "operator_benchmark.csv"))
    models = ["U-Net 2D (Raw)", "DeepONet (Raw)", "Vanilla FNO-2D (Raw)", "DI-PI-FNO (Proposed)"]
    short = ["U-Net\n2D", "DeepONet", "Vanilla\nFNO", "DI-PI-FNO\n(Proposed)"]
    colors = [C_SLATE, C_AMBER, C_PURPLE, C_TEAL]
    splits = [
        ("ID Interpolation", "(a) ID Interpolation (X52/X65)"),
        ("OOD Low-Freq (0.01-0.09 Hz)", "(b) OOD Low-Freq (0.01–0.09 Hz)"),
        ("OOD Blind X70 Steel", "(c) Blind Grade Transfer (X70)"),
        ("Zero-Shot 64x64 SR", "(d) Zero-Shot 64×64 Super-Res."),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.55), gridspec_kw={"wspace": 0.30})
    for ax, (sp, title) in zip(axes, splits):
        sub = df[df["split"] == sp]
        vals = []
        lbls = []
        cols = []
        for m, sl, c in zip(models, short, colors):
            row = sub[sub["model"] == m]
            if len(row) > 0:
                vals.append(float(row["rel_l2_mean"].values[0]) * 100.0)
                lbls.append(sl)
                cols.append(c)
        x = np.arange(len(vals))
        bars = ax.bar(x, vals, color=cols, edgecolor="#0F172A", lw=0.7, width=0.62)
        if max(vals) > 100.0:
            ax.set_yscale("log")
            ax.set_ylim(1.0, max(vals) * 2.8)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:.1f}%",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        else:
            ax.set_ylim(0, max(vals) * 1.24)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.03, f"{v:.1f}%",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(lbls, fontsize=7.5)
        ax.grid(True, axis="y", ls=":", alpha=0.45)
        ax.set_title(title, fontsize=8.8, fontweight="bold")
        if ax is axes[0]:
            ax.set_ylabel("Mean 3-field Relative $L_2$ Error [%]")

    _save(fig, "fig2_benchmark_ood_bars")


def plot_fig3_ood_freq_fields() -> None:
    """Figure 3: 3x4 spatial field comparison on OOD Low-Frequency (0.01-0.09 Hz) hydrogen embrittlement."""
    data = np.load(os.path.join(RESULTS_DIR, "visual_comparison_fields.npz"))
    y_true = data["test_ood_freq_true"]
    y_di = data["test_ood_freq_dipifno_mean"]
    y_std = data["test_ood_freq_dipifno_std"]
    y_vf = data["test_ood_freq_vfno"]

    field_meta = [
        (0, "Hydrogen $c_L / c_b$", "YlGnBu", 0.0, max(float(y_true[0].max()), 1.5)),
        (1, "Hydrostatic $\\sigma_h / \\sigma_y$", "coolwarm", -0.6, 2.2),
        (2, "Phase-Field $\\phi$", "inferno", 0.0, 1.0),
    ]
    ext = [0.0, 4.0, -2.0, 2.0]

    fig, axes = plt.subplots(3, 4, figsize=(11.8, 7.6), gridspec_kw={"wspace": 0.30, "hspace": 0.30})
    col_titles = ["2D FEM Ground Truth", "DI-PI-FNO (Proposed)", "Vanilla FNO Error $|\\Delta|$", "DI-PI-FNO Error $|\\Delta|$"]

    for r_idx, (ch, flabel, cmap, vmin, vmax) in enumerate(field_meta):
        err_vf = np.abs(y_vf[ch] - y_true[ch])
        err_di = np.abs(y_di[ch] - y_true[ch])
        emax = max(float(np.percentile(err_vf, 99.5)), float(np.percentile(err_di, 99.5)), 0.08)

        im0 = axes[r_idx, 0].imshow(y_true[ch], origin="lower", extent=ext, cmap=cmap, vmin=vmin, vmax=vmax)
        im1 = axes[r_idx, 1].imshow(y_di[ch], origin="lower", extent=ext, cmap=cmap, vmin=vmin, vmax=vmax)
        im2 = axes[r_idx, 2].imshow(err_vf, origin="lower", extent=ext, cmap="magma", vmin=0.0, vmax=emax)
        im3 = axes[r_idx, 3].imshow(err_di, origin="lower", extent=ext, cmap="magma", vmin=0.0, vmax=emax)

        plt.colorbar(im1, ax=axes[r_idx, 1], fraction=0.046, pad=0.03).ax.tick_params(labelsize=7.0)
        plt.colorbar(im3, ax=axes[r_idx, 3], fraction=0.046, pad=0.03).ax.tick_params(labelsize=7.0)

        axes[r_idx, 0].set_ylabel(f"{flabel}\n$y$ [mm]", fontsize=8.5, fontweight="bold")
        for c_idx in range(4):
            if r_idx == 0:
                axes[r_idx, c_idx].set_title(col_titles[c_idx], fontsize=9.0, fontweight="bold")
            if r_idx == 2:
                axes[r_idx, c_idx].set_xlabel("$x$ [mm]")
            if c_idx > 0:
                axes[r_idx, c_idx].set_yticks([])

    _save(fig, "fig3_ood_freq_fields")


def plot_fig4_blind_x70_and_sr64() -> None:
    """Figure 4: Blind X70 Steel Transfer + Zero-Shot 64x64 Super-Resolution & Centerline Profiles."""
    data = np.load(os.path.join(RESULTS_DIR, "visual_comparison_fields.npz"))
    ext = [0.0, 4.0, -2.0, 2.0]

    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.2), gridspec_kw={"wspace": 0.30, "hspace": 0.34})

    # Row 1: Blind X70 Steel Transfer (32x32)
    t_x70 = data["test_ood_grade_true"]
    p_x70 = data["test_ood_grade_dipifno_mean"]
    s_x70 = data["test_ood_grade_dipifno_std"]
    vf_x70 = data["test_ood_grade_vfno"]
    don_x70 = data["test_ood_grade_deeponet"]

    im0 = axes[0, 0].imshow(t_x70[2], origin="lower", extent=ext, cmap="inferno", vmin=0, vmax=1)
    axes[0, 0].set_title("(a) Blind X70: FEM Damage $\\phi$", fontweight="bold")
    axes[0, 0].set_ylabel("$y$ [mm]")
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.03)

    im1 = axes[0, 1].imshow(p_x70[2], origin="lower", extent=ext, cmap="inferno", vmin=0, vmax=1)
    axes[0, 1].set_title("(b) Blind X70: DI-PI-FNO $\\hat{\\phi}$", fontweight="bold")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.03)

    # Centerline (y=0) crack-axis comparison on Blind X70
    ax = axes[0, 2]
    xs32 = np.linspace(0.0, 4.0, 32)
    mid_t = 0.5 * (t_x70[2, 15] + t_x70[2, 16])
    mid_p = 0.5 * (p_x70[2, 15] + p_x70[2, 16])
    mid_s = 0.5 * (s_x70[2, 15] + s_x70[2, 16])
    mid_vf = 0.5 * (vf_x70[2, 15] + vf_x70[2, 16])
    mid_dn = 0.5 * (don_x70[2, 15] + don_x70[2, 16])
    ax.plot(xs32, mid_t, "k-", lw=2.0, label="FEM Truth")
    ax.plot(xs32, mid_p, color=C_TEAL, lw=1.8, label="DI-PI-FNO")
    ax.fill_between(xs32, np.clip(mid_p - 2 * mid_s, 0, 1), np.clip(mid_p + 2 * mid_s, 0, 1), color=C_TEAL, alpha=0.22, label="$\\pm 2\\sigma_{\\rm epi}$")
    ax.plot(xs32, mid_vf, color=C_PURPLE, ls="--", lw=1.3, label="Vanilla FNO")
    ax.plot(xs32, mid_dn, color=C_AMBER, ls=":", lw=1.5, label="DeepONet")
    ax.set_xlabel("Crack axis $x$ [mm]")
    ax.set_ylabel("Damage $\\phi(x, 0)$ [-]")
    ax.set_ylim(-0.04, 1.06)
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=6.9, frameon=True, framealpha=0.92)
    ax.set_title("(c) Blind X70 Centerline Profile", fontweight="bold")

    # Row 2: Zero-Shot 64x64 Super-Resolution (trained only on 32x32!)
    t_64 = data["test_sr64_true"]
    p_64 = data["test_sr64_dipifno_mean"]
    s_64 = data["test_sr64_dipifno_std"]

    im2 = axes[1, 0].imshow(t_64[0], origin="lower", extent=ext, cmap="YlGnBu", vmin=0, vmax=max(float(t_64[0].max()), 1.5))
    axes[1, 0].set_title("(d) 64×64 FEM Truth: $c_L/c_b$", fontweight="bold")
    axes[1, 0].set_xlabel("$x$ [mm]")
    axes[1, 0].set_ylabel("$y$ [mm]")
    plt.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.03)

    im3 = axes[1, 1].imshow(p_64[0], origin="lower", extent=ext, cmap="YlGnBu", vmin=0, vmax=max(float(t_64[0].max()), 1.5))
    axes[1, 1].set_title("(e) Zero-Shot 64×64 DI-PI-FNO", fontweight="bold")
    axes[1, 1].set_xlabel("$x$ [mm]")
    plt.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.03)

    im4 = axes[1, 2].imshow(s_64[2], origin="lower", extent=ext, cmap="plasma")
    axes[1, 2].set_title("(f) 64×64 Epistemic Std $\\sigma_{\\rm epi}(\\phi)$", fontweight="bold")
    axes[1, 2].set_xlabel("$x$ [mm]")
    plt.colorbar(im4, ax=axes[1, 2], fraction=0.046, pad=0.03)

    _save(fig, "fig4_blind_x70_and_sr64")


def plot_fig5_ablation_and_physics() -> None:
    """Figure 5: Component ablation (Damköhler lift vs Physics loss), Irreversibility/BC audit, & Convergence."""
    df = pd.read_csv(os.path.join(RESULTS_DIR, "operator_benchmark.csv"))
    df_loss = pd.read_csv(os.path.join(RESULTS_DIR, "training_losses.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.65), gridspec_kw={"wspace": 0.30})

    # Panel (a): Ablation across OOD Low-Freq & Blind X70
    ax = axes[0]
    ab_models = ["Vanilla FNO-2D (Raw)", "PI-FNO (Raw + Physics)", "DI-FNO (Damkohler Only)", "DI-PI-FNO (Proposed)"]
    ab_labels = ["Vanilla\nFNO", "+Physics\nLoss", "+Damköhler\nLift", "DI-PI-FNO\n(Full)"]
    x = np.arange(len(ab_models))
    w = 0.36
    v_freq = [float(df[(df["model"] == m) & (df["split"] == "OOD Low-Freq (0.01-0.09 Hz)")]["rel_l2_mean"].values[0]) * 100 for m in ab_models]
    v_x70 = [float(df[(df["model"] == m) & (df["split"] == "OOD Blind X70 Steel")]["rel_l2_mean"].values[0]) * 100 for m in ab_models]

    b1 = ax.bar(x - w / 2, v_freq, w, color=C_CRIMSON, edgecolor="k", lw=0.6, label="OOD Low-Freq")
    b2 = ax.bar(x + w / 2, v_x70, w, color=C_NAVY, edgecolor="k", lw=0.6, label="Blind X70 Steel")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(ab_labels, fontsize=7.6)
    ax.set_ylabel("Mean 3-field Relative $L_2$ Error [%]")
    ax.set_ylim(0, max(max(v_freq), max(v_x70)) * 1.24)
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.3, frameon=True)
    ax.set_title("(a) OOD Component Ablation", fontweight="bold")

    # Panel (b): Physics Violation Audit (Irreversibility & Sieverts BC RMSE on OOD Low-Freq)
    ax = axes[1]
    sub_f = df[df["split"] == "OOD Low-Freq (0.01-0.09 Hz)"]
    v_irr = [float(sub_f[sub_f["model"] == m]["irrev_viol"].values[0]) * 1e3 for m in ab_models]
    v_bc = [float(sub_f[sub_f["model"] == m]["bc_rmse"].values[0]) * 1e2 for m in ab_models]
    ax.bar(x - w / 2, v_irr, w, color=C_AMBER, edgecolor="k", lw=0.6, label="Irrev. viol. ($\\times 10^{-3}$)")
    ax.bar(x + w / 2, v_bc, w, color=C_TEAL, edgecolor="k", lw=0.6, label="Sieverts BC RMSE ($\\times 10^{-2}$)")
    ax.set_xticks(x)
    ax.set_xticklabels(ab_labels, fontsize=7.6)
    ax.set_ylabel("Physical Constraint Violation")
    ax.set_ylim(0, max(max(v_irr), max(v_bc)) * 1.32)
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True)
    ax.set_title("(b) Physics Consistency Audit (OOD)", fontweight="bold")

    # Panel (c): Training Loss Convergence
    ax = axes[2]
    ep = np.arange(1, len(df_loss) + 1)
    for col_name, color, ls in [
        ("U-Net 2D (Raw)", C_SLATE, "--"),
        ("DeepONet (Raw)", C_AMBER, ":"),
        ("Vanilla FNO-2D (Raw)", C_PURPLE, "-."),
        ("DI-PI-FNO (Proposed)", C_TEAL, "-"),
    ]:
        if col_name in df_loss.columns:
            ax.semilogy(ep, df_loss[col_name], color=color, ls=ls, lw=1.6, label=col_name.replace(" (Raw)", ""))
    ax.set_xlabel("Training epoch")
    ax.set_ylabel("Training loss (log scale)")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True)
    ax.set_title("(c) Operator Training Convergence", fontweight="bold")

    _save(fig, "fig5_ablation_physics_audit")


def plot_fig6_uq_and_speedup() -> None:
    """Figure 6: Calibrated 90%-CI Epistemic UQ Coverage, OOD Uncertainty Detection, & FEM vs FNO Speedup."""
    df_uq = pd.read_csv(os.path.join(RESULTS_DIR, "uq_calibration.csv"))
    with open(os.path.join(RESULTS_DIR, "summary_metrics.json"), "r", encoding="utf-8") as f:
        sm = json.load(f)
    sp = sm["speedup"]

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.6), gridspec_kw={"wspace": 0.32})

    # Panel (a): Empirical 90% CI Coverage across ID & OOD splits
    ax = axes[0]
    short_sp = ["ID\nInterp.", "OOD\nLow-Freq", "Blind\nX70", "Zero-Shot\n64×64 SR"]
    x = np.arange(len(df_uq))
    covs = df_uq["empirical_90ci_cov"].values * 100.0
    bars = ax.bar(x, covs, color=[C_TEAL, C_CRIMSON, C_NAVY, C_PURPLE], edgecolor="k", lw=0.7, width=0.58)
    ax.axhline(90.0, color="k", ls="--", lw=1.3, label="Nominal 90% target")
    for b, v in zip(bars, covs):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82))
    ax.set_xticks(x)
    ax.set_xticklabels(short_sp, fontsize=7.8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Empirical 90%-CI Coverage [%]")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=7.3)
    ax.set_title("(a) Calibrated 90%-CI UQ Coverage", fontweight="bold")

    # Panel (b): Mean Epistemic Uncertainty & Error-Uncertainty Correlation
    ax = axes[1]
    w = 0.36
    b1 = ax.bar(x - w / 2, df_uq["mean_epi_std_phi"].values * 1e2, w, color=C_AMBER, edgecolor="k", lw=0.6, label="Mean $\\sigma_{\\rm epi}(\\phi)$ [$\\times 10^{-2}$]")
    b2 = ax.bar(x + w / 2, df_uq["err_uncertainty_corr"].values * 10.0, w, color=C_TEAL, edgecolor="k", lw=0.6, label="Corr($|\\mathrm{err}|, \\sigma_{\\rm epi}$) [$\\times 10$]")
    ax.set_xticks(x)
    ax.set_xticklabels(short_sp, fontsize=7.8)
    ax.set_ylabel("Scaled UQ Diagnostic")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.0, frameon=True)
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
    cols = [C_SLATE, C_CRIMSON, C_TEAL, C_NAVY, C_PURPLE]
    xb = np.arange(len(labels))
    bars = ax.bar(xb, times_ms, color=cols, edgecolor="k", lw=0.7, width=0.6)
    ax.set_yscale("log")
    for b, t_v in zip(bars, times_ms):
        ax.text(b.get_x() + b.get_width() / 2, t_v * 1.25, f"{t_v:.1f} ms", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylim(1.0, max(times_ms) * 5.0)
    ax.set_ylabel("5-Stage 2D Trajectory Runtime [ms]")
    ax.grid(True, which="both", axis="y", ls=":", alpha=0.45)
    ax.set_title(f"(c) Real-Time Speedup ({sp['speedup_64_single']:.0f}× at 64²)", fontweight="bold")

    _save(fig, "fig6_uq_calibration_speedup")


def generate_all_figures() -> None:
    print("Generating 6 publication-quality 600-DPI figures for Paper 07...")
    plot_fig1_architecture()
    plot_fig2_benchmark_bars()
    plot_fig3_ood_freq_fields()
    plot_fig4_blind_x70_and_sr64()
    plot_fig5_ablation_and_physics()
    plot_fig6_uq_and_speedup()
    print(f"All 6 figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    generate_all_figures()

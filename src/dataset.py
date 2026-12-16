"""Dataset generator and strict ID / OOD split builder for 2D H2 phase-field neural operators.

Generates 84 full 2D coupled FEM trajectories (5 stages each -> 420 3-channel 2D field snapshots
on 32x32 uniform grids) plus 6 high-resolution 64x64 zero-shot super-resolution test trajectories:
  - Train (54 trajectories): X52 & X65 steels, f in [0.2, 10.0] Hz, p_H2 in [0.2, 20] MPa, dK in [14, 28]
  - Split A (ID Interpolation, 10 trajectories): held-out (f, p_H2, dK) inside training hull on X52 & X65
  - Split B (OOD Low-Frequency Extrapolation, 10 trajectories): unseen f in [0.01, 0.1] Hz (10-20x slower!)
  - Split C (Blind Steel-Grade Transfer, 10 trajectories): unseen API 5L X70 steel (higher sigma_y, lower D_L)
  - Split D (Zero-Shot Super-Resolution, 6 trajectories on 64x64 grid): unseen X65/X70 high-res FEM truth
"""
from __future__ import annotations
import os
import time
import numpy as np
from src.h2_pf_fem import API5L_GRADES, build_rect_half_mesh, simulate_h2_phasefield_trajectory


def _pack_samples(trajs: list[dict]) -> dict:
    """Pack trajectory list into dense numpy tensors for PyTorch Dataset loading."""
    n = len(trajs)
    n_stages, C, H, W = trajs[0]["fields"].shape
    # Raw dimensional features (8): [log10(f), log10(p_H2), dK, sigma_y, log10(D_L), G_c0/1e4, chi_HEDE, stage_frac]
    # Damköhler physics-lifted features (6): [log10(Pi), theta_H_eq, K_tilde, chi_HEDE*theta_H_eq, log10(c_b), stage_frac]
    raw_feats = np.zeros((n * n_stages, 8), dtype=np.float32)
    phys_feats = np.zeros((n * n_stages, 6), dtype=np.float32)
    Y = np.zeros((n * n_stages, C, H, W), dtype=np.float32)
    Y_prev_phi = np.zeros((n * n_stages, 1, H, W), dtype=np.float32)
    a_true = np.zeros(n * n_stages, dtype=np.float32)
    traj_ids = np.zeros(n * n_stages, dtype=np.int32)
    stage_ids = np.zeros(n * n_stages, dtype=np.int32)
    fem_times = np.array([t["fem_time_s"] for t in trajs], dtype=np.float32)

    idx = 0
    for ti, tr in enumerate(trajs):
        m = tr["meta"]
        inv = tr["invariants"]
        for st in range(n_stages):
            s_frac = (st + 1) / float(n_stages)
            raw_feats[idx] = [
                np.log10(m["freq_Hz"]),
                np.log10(m["p_H2_MPa"]),
                m["delta_K"],
                m["sigma_y_MPa"],
                np.log10(m["D_L"]),
                m["G_c0"] / 1e4,
                m["chi_HEDE"],
                s_frac,
            ]
            phys_feats[idx] = [
                inv["log10_Pi"],
                inv["theta_H_eq"],
                inv["K_tilde"],
                m["chi_HEDE"] * inv["theta_H_eq"],
                np.log10(max(inv["c_b_wppm"], 1e-4)),
                s_frac,
            ]
            Y[idx] = tr["fields"][st]
            if st == 0:
                # Initial starter notch field
                phi0 = np.zeros((H, W), dtype=np.float32)
                phi0[H // 2 - 1 : H // 2 + 1, : int(0.25 * W) + 1] = 1.0
                Y_prev_phi[idx, 0] = phi0
            else:
                Y_prev_phi[idx, 0] = tr["fields"][st - 1, 2]
            a_true[idx] = tr["a_ratios"][st]
            traj_ids[idx] = ti
            stage_ids[idx] = st
            idx += 1

    return {
        "raw_feats": raw_feats,
        "phys_feats": phys_feats,
        "Y": Y,
        "Y_prev_phi": Y_prev_phi,
        "a_true": a_true,
        "traj_ids": traj_ids,
        "stage_ids": stage_ids,
        "fem_times": fem_times,
    }


def generate_benchmark_dataset(save_path: str, seed: int = 2026) -> dict:
    """Generate and cache all 84 (32x32) + 6 (64x64) 2D coupled H2 phase-field FEM trajectories."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    mesh32 = build_rect_half_mesh(nx=32, ny_half=16)
    mesh64 = build_rect_half_mesh(nx=64, ny_half=32)

    def _sample_trajs(grades, n_traj, f_lo, f_hi, p_lo, p_hi, dk_lo, dk_hi, mesh):
        out = []
        for k in range(n_traj):
            g_name = grades[k % len(grades)]
            f_val = float(10.0 ** rng.uniform(np.log10(f_lo), np.log10(f_hi)))
            p_val = float(10.0 ** rng.uniform(np.log10(p_lo), np.log10(p_hi)))
            dk_val = float(rng.uniform(dk_lo, dk_hi))
            out.append(simulate_h2_phasefield_trajectory(
                API5L_GRADES[g_name], f_val, p_val, dk_val, n_stages=5, mesh=mesh
            ))
        return out

    train_t = _sample_trajs(["X52", "X65"], 54, 0.20, 10.0, 0.20, 20.0, 14.0, 28.0, mesh32)
    id_t = _sample_trajs(["X52", "X65"], 10, 0.25, 8.0, 0.30, 18.0, 15.0, 27.0, mesh32)
    ood_freq_t = _sample_trajs(["X52", "X65"], 10, 0.01, 0.09, 0.50, 20.0, 15.0, 27.0, mesh32)
    ood_grade_t = _sample_trajs(["X70"], 10, 0.05, 6.0, 0.50, 20.0, 16.0, 28.0, mesh32)
    sr64_t = _sample_trajs(["X65", "X70"], 6, 0.05, 5.0, 0.50, 18.0, 16.0, 26.0, mesh64)

    splits = {
        "train": _pack_samples(train_t),
        "test_id": _pack_samples(id_t),
        "test_ood_freq": _pack_samples(ood_freq_t),
        "test_ood_grade": _pack_samples(ood_grade_t),
        "test_sr64": _pack_samples(sr64_t),
    }

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    flat = {}
    for sname, sdict in splits.items():
        for k, v in sdict.items():
            flat[f"{sname}__{k}"] = v
    np.savez_compressed(save_path, **flat)
    elapsed = time.perf_counter() - t0
    print(f"[Dataset] Generated 84 (32x32) + 6 (64x64) 2D H2 FEM trajectories in {elapsed:.1f} s -> {save_path}", flush=True)
    return splits


def load_benchmark_dataset(save_path: str) -> dict:
    """Load cached split dictionary from .npz."""
    raw = np.load(save_path)
    splits: dict[str, dict] = {}
    for key in raw.files:
        sname, field = key.split("__", 1)
        splits.setdefault(sname, {})[field] = raw[key]
    return splits

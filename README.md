# Damköhler-Informed Physics-Constrained Neural Operators for 2D Coupled Hydrogen Phase-Field Fracture

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kingsleynwoke/h2-phasefield-neural-operator/blob/main/notebooks/colab_runner.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

PyTorch neural-operator framework and benchmark suite for real-time prediction of **full 2D spatial coupled hydrogen concentration $c_L(x,y)$, hydrostatic triaxiality $\sigma_h(x,y)$, and irreversible phase-field damage $\phi(x,y)$** across API 5L pipeline steels (X52, X65, X70), plus a standalone **FEniCSx ASTM E647 C(T) `.xdmf`/`.h5` geometry-masked bridge** (`src/fenicsx_ct_bridge.py`).

## Key Results (Verified 6-Model × 4-Split Benchmark)
| Model | ID Interp. (32²) | OOD Low-Freq (0.01–0.09 Hz) | Blind API 5L X70 | Zero-Shot 64×64 SR |
|---|---:|---:|---:|---:|
| U-Net 2D (Raw) | 7.43% | 20.54% | 579.0% | N/A |
| DeepONet (Raw) | 12.71% | 25.63% | 67.97% | 37.93% |
| Vanilla FNO-2D (Raw) | **2.53%** | **14.31%** | 5.05% | 13.20% |
| PI-FNO (Raw + Physics) | 3.99% | 22.56% | 39.05% | 25.82% |
| DI-FNO (Damköhler Only) | 2.62% | 18.78% | **3.35%** | 13.38% |
| **DI-PI-FNO 5-Ensemble (Proposed)** | **2.75%** | **15.33%** | **3.38%** | **12.82%** |

- **Blind X70 Steel Transfer:** Cuts error to **3.38%** (**33% below Vanilla FNO**, **11.6× below raw PI-FNO**, **20× below DeepONet**, **171× below U-Net**) and reduces Sieverts boundary RMSE **10.2×** (`0.0042` vs. `0.0430`).
- **Zero-Shot 64×64 Super-Resolution & Speedup:** Leads all operators (**12.82%** Rel-$L_2$, **6.03%** hydrostatic stress error) in **25.0 ms** per 5-stage 2D trajectory (**58.8× CPU speedup** over 2D FE).
- **Calibrated Epistemic UQ & Closed-Loop Active FE Fallback:** Achieves **85.9%** empirical 90%-CI coverage on unseen X70 steel, triggers a **5.0×–6.0× epistemic variance surge** under severe 20× low-frequency extrapolation, and closes the gap with just **K = 2–4 uncertainty-selected FE queries** (**3.4×–4.2× error drop**, **28.6% lower error than random fallback**).
- **Unstructured V-Notched ASTM E647 C(T) 4-Field Benchmark & FEniCSx Bridge (`src/ct_and_active_studies.py`, `src/fenicsx_ct_bridge.py`):** Solves 4 coupled fields (`c_L/c_env`, `sigma_h/sigma_y`, `d`, `eq_plastic_strain`) on a graded 2,204-triangle C(T) V-notch mesh, where **Masked 4-Field DI-PI-FNO** attains **16.53%** blind X70 error (**7.71%** on plastic strain $\bar{\varepsilon}^p$) — beating Vanilla Masked FNO by **44%** (`29.42%`), Unstructured DI-DeepONet by **2.0×** (`33.50%`), and Raw Unstructured DeepONet by **3.3×** (`55.33%`). Also ingests external FEniCSx `.xdmf`/`.h5` runs directly in Colab Cell 5.

## Quick Start
```bash
pip install -r requirements.txt
python run_pipeline.py                    # Runs 7/7 tests -> 2D SEN benchmark -> Figs. 1-6 (600 DPI)
python -m src.ct_and_active_studies       # Runs Unstructured C(T) 4-field & Active-Learning studies -> Fig. 7
```

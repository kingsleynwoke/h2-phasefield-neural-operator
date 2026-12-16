"""Single-entry reproducible runner for Paper 07 (tests -> dataset -> training -> 6 figures)."""
import os
import sys
import torch  # Import torch before numpy/scipy on Windows to avoid OpenMP DLL collision
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.train_benchmark import run_all_benchmarks
from src.plotting import generate_all_figures


def main() -> None:
    print("=== [STEP 1/3] Running Automated Unit Tests ===")
    loader = unittest.TestLoader()
    suite = loader.discover(os.path.join(ROOT, "tests"))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)

    print("\n=== [STEP 2/3] Generating 2D H2 FEM Dataset & Benchmarking 6 Neural Operators ===")
    run_all_benchmarks(force_regen=False)

    print("\n=== [STEP 3/3] Rendering 6 Publication-Quality 600-DPI Figures ===")
    generate_all_figures()
    print("\nPIPELINE COMPLETE!")


if __name__ == "__main__":
    main()

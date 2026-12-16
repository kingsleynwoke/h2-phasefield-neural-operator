"""Automated unit tests for 2D coupled H2 phase-field FEM & PyTorch Neural Operators."""
import unittest
import torch  # Load torch first on Windows
import numpy as np

from src.h2_pf_fem import (
    API5L_GRADES,
    build_rect_half_mesh,
    compute_damkohler_invariants,
    simulate_h2_phasefield_trajectory,
)
from src.operators import (
    UNet2DSurrogate,
    DeepONet2D,
    FNO2D,
    compute_physics_informed_loss,
)


class TestH2PhaseFieldOperators(unittest.TestCase):
    def test_damkohler_frequency_physics(self):
        """Lower frequency increases Damköhler Pi, crack-tip hydrogen enrichment, and crack growth."""
        mesh = build_rect_half_mesh(nx=24, ny_half=12)
        g = API5L_GRADES["X65"]
        r_hi = simulate_h2_phasefield_trajectory(g, freq_Hz=10.0, p_H2_MPa=10.0, delta_K_MPa_sqrtm=22.0, n_stages=4, mesh=mesh)
        r_lo = simulate_h2_phasefield_trajectory(g, freq_Hz=0.02, p_H2_MPa=10.0, delta_K_MPa_sqrtm=22.0, n_stages=4, mesh=mesh)
        self.assertGreater(r_lo["invariants"]["Pi"], r_hi["invariants"]["Pi"] * 100.0)
        # Hydrostatic drift concentrates hydrogen > 1.0 ahead of the crack tip
        self.assertGreater(float(np.max(r_lo["fields"][-1, 0])), 1.15)
        # Longer diffusion time causes greater embrittlement and crack extension
        self.assertGreaterEqual(float(r_lo["a_ratios"][-1]), float(r_hi["a_ratios"][-1]))
        # Mirror symmetry & phase-field bounds [0, 1]
        phi_f = r_lo["fields"][-1, 2]
        self.assertTrue(np.all((phi_f >= 0.0) & (phi_f <= 1.0)))
        np.testing.assert_allclose(phi_f, phi_f[::-1, :], atol=1e-6)

    def test_fno_zero_shot_resolution_invariance(self):
        """FNO-2D evaluates seamlessly on 32x32 and 64x64 grids with exact physical output bounds."""
        model = FNO2D(in_params=6, width=16, modes=6, n_layers=2)
        x = torch.randn(2, 6)
        y32 = model(x, H=32, W=32)
        y64 = model(x, H=64, W=64)
        self.assertEqual(tuple(y32.shape), (2, 3, 32, 32))
        self.assertEqual(tuple(y64.shape), (2, 3, 64, 64))
        self.assertTrue(torch.all(y64[:, 0] >= 0.0))
        self.assertTrue(torch.all((y64[:, 2] >= 0.0) & (y64[:, 2] <= 1.0)))

    def test_deeponet_and_unet_shapes(self):
        """DeepONet (resolution-independent) and U-Net produce valid 3-channel outputs."""
        x = torch.randn(3, 8)
        don = DeepONet2D(in_params=8, latent_dim=24, hidden=32)
        unet = UNet2DSurrogate(in_params=8, base_ch=12)
        self.assertEqual(tuple(don(x, H=32, W=32).shape), (3, 3, 32, 32))
        self.assertEqual(tuple(don(x, H=64, W=64).shape), (3, 3, 64, 64))
        self.assertEqual(tuple(unet(x, H=32, W=32).shape), (3, 3, 32, 32))

    def test_physics_informed_loss_gradients(self):
        """Composite PDE + irreversibility + Sieverts BC loss produces finite gradients."""
        model = FNO2D(in_params=6, width=16, modes=6, n_layers=2)
        x = torch.randn(4, 6)
        y_true = torch.rand(4, 3, 32, 32)
        y_prev = torch.rand(4, 1, 32, 32) * 0.5
        pred = model(x, H=32, W=32)
        loss, parts = compute_physics_informed_loss(pred, y_true, y_prev)
        loss.backward()
        self.assertTrue(np.isfinite(parts["total"]))
        grad_norm = sum(float(p.grad.norm()) for p in model.parameters() if p.grad is not None)
        self.assertGreater(grad_norm, 0.0)

    def test_invariants_monotonicity(self):
        """Verify Damköhler Pi decreases with frequency and theta_H increases with H2 pressure."""
        g = API5L_GRADES["X52"]
        i1 = compute_damkohler_invariants(g, freq_Hz=1.0, p_H2_MPa=1.0, delta_K_MPa_sqrtm=20.0)
        i2 = compute_damkohler_invariants(g, freq_Hz=0.1, p_H2_MPa=10.0, delta_K_MPa_sqrtm=20.0)
        self.assertAlmostEqual(i2["Pi"] / i1["Pi"], 10.0, places=5)
        self.assertGreater(i2["theta_H_eq"], i1["theta_H_eq"])


if __name__ == "__main__":
    unittest.main()

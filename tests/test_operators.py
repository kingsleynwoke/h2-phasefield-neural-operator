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
from src.fenicsx_ct_bridge import (
    MaskedDIPIFNO4Field,
    UnstructuredDeepONet4Field,
    make_synthetic_ct_vnotch_mesh_and_fields,
    masked_ct_operator_loss,
    package_unstructured_deeponet_sample,
    project_ct_roi_to_grid,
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

    def test_ct_bridge_masked_roi_and_vnotch_mask(self):
        """FEniCSx C(T) bridge masks the open V-notch cutout cleanly and packages raw nodes for DeepONet."""
        coords, tris, fields = make_synthetic_ct_vnotch_mesh_and_fields()
        grid, mask = project_ct_roi_to_grid(coords, tris, fields, nx=48, ny=32, sigma_y_MPa=450.0)
        self.assertEqual(grid.shape, (4, 32, 48))
        self.assertEqual(mask.shape, (32, 48))
        self.assertTrue(np.all(np.isfinite(grid)))
        # Open V-notch cutout must contain masked zeros, while intact ligament is strictly solid (1.0)
        self.assertGreater(float((mask == 0.0).sum()), 20.0)
        self.assertGreater(float((mask == 1.0).sum()), 500.0)
        self.assertEqual(float(mask[16, 0]), 0.0)   # inside open V-notch at x=5, y=0
        self.assertEqual(float(mask[16, -1]), 1.0)  # intact steel ligament at x=14.5, y=0

        node_coords, nodal_targets = package_unstructured_deeponet_sample(coords, fields, sigma_y_MPa=450.0)
        self.assertEqual(node_coords.shape[1], 3)
        self.assertEqual(nodal_targets.shape, (len(node_coords), 4))

    def test_masked_4field_dipifno_and_unstructured_deeponet(self):
        """4-field Masked DI-PI-FNO and Unstructured C(T) DeepONet respect bounds and finite gradients."""
        coords, tris, fields = make_synthetic_ct_vnotch_mesh_and_fields()
        grid, mask = project_ct_roi_to_grid(coords, tris, fields, nx=32, ny=32, sigma_y_MPa=450.0)
        node_coords, _ = package_unstructured_deeponet_sample(coords, fields, sigma_y_MPa=450.0)

        params = torch.randn(2, 6)
        mask_t = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).expand(2, 1, 32, 32)
        target_t = torch.from_numpy(grid).unsqueeze(0).expand(2, 4, 32, 32)

        model = MaskedDIPIFNO4Field(in_params=6, width=16, modes=6, n_layers=2)
        pred = model(params, mask_t)
        self.assertEqual(tuple(pred.shape), (2, 4, 32, 32))
        self.assertTrue(torch.all(pred[:, 0] >= 0.0))
        self.assertTrue(torch.all((pred[:, 2] >= 0.0) & (pred[:, 2] <= 1.0)))
        self.assertTrue(torch.all(pred[:, 3] >= 0.0))
        # Outside solid steel mask must be strictly zero
        self.assertEqual(float(pred[:, :, 16, 0].abs().max().item()), 0.0)

        loss, parts = masked_ct_operator_loss(pred, target_t, mask_t, prev_d=target_t[:, 2:3] * 0.5)
        loss.backward()
        self.assertTrue(np.isfinite(parts["total"]))

        don = UnstructuredDeepONet4Field(in_params=6, latent_dim=24, hidden=32)
        y_nodes = don(params, torch.from_numpy(node_coords))
        self.assertEqual(tuple(y_nodes.shape), (2, len(node_coords), 4))
        self.assertTrue(torch.all(y_nodes[:, :, 0] >= 0.0))
        self.assertTrue(torch.all((y_nodes[:, :, 2] >= 0.0) & (y_nodes[:, :, 2] <= 1.0)))
        self.assertTrue(torch.all(y_nodes[:, :, 3] >= 0.0))


if __name__ == "__main__":
    unittest.main()

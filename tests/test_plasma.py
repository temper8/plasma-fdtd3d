"""Тесты подготовки профилей и безразмерных коэффициентов (CPU)."""

import unittest

import numpy as np

from plasma_fdtd3d import config
from plasma_fdtd3d.plasma import prepare

C = 2.99792458e8


class TestPrepare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = config.load_config("nano")
        cls.params = prepare(cls.cfg)

    def test_shapes(self):
        p = self.params
        shape = (p.Nx, p.Ny, p.Nz)
        for name in ("ne", "wp2_eff", "Oz", "alpha", "inv_1_O2", "damping_mask"):
            self.assertEqual(getattr(p, name).shape, shape, name)
        self.assertEqual(p.src_profile.shape, (p.Ny, p.Nz))

    def test_finite(self):
        p = self.params
        for name in ("ne", "wp2_eff", "Oz", "alpha", "inv_1_O2",
                     "damping_mask", "src_profile"):
            self.assertTrue(np.isfinite(getattr(p, name)).all(), name)

    def test_derived_values(self):
        p = self.params
        cfg = self.cfg
        self.assertEqual(p.Nx, cfg["grid"]["Nx"])
        self.assertEqual(p.n_steps, cfg["time"]["n_steps"])
        self.assertAlmostEqual(p.dt, p.S * p.dx / C)
        self.assertEqual(p.src_x,
                         cfg["absorber"]["pml_width"] + cfg["source"]["offset_from_pml"])

    def test_nonnegative_density(self):
        self.assertTrue((self.params.ne >= 0).all())
        self.assertTrue((self.params.wp2_eff >= 0).all())

    def test_damping_mask_range(self):
        mask = self.params.damping_mask
        self.assertGreater(mask.min(), 0.0)
        self.assertLessEqual(mask.max(), 1.0)


if __name__ == "__main__":
    unittest.main()

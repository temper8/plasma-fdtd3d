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

    def test_per_axis_pml_z_disabled(self):
        base = config.load_config("nano")
        cfg = {**base, "absorber": {**base["absorber"], "pml_width": [5, 5, 0]}}
        mask = prepare(cfg).damping_mask
        # по Z поглощения нет — маска не зависит от z
        self.assertTrue(np.allclose(mask, mask[:, :, :1]))

    def test_periodic_flags_from_pml(self):
        base = config.load_config("nano")
        cfg = {**base, "absorber": {**base["absorber"], "pml_width": [5, 5, 0]}}
        self.assertEqual(prepare(cfg).periodic, (False, False, True))
        # nano использует скалярный pml_width — периодических осей нет
        self.assertEqual(self.params.periodic, (False, False, False))

    def test_pml_width_bad_length(self):
        base = config.load_config("nano")
        cfg = {**base, "absorber": {**base["absorber"], "pml_width": [5, 5]}}
        with self.assertRaises(ValueError):
            prepare(cfg)

    def test_prepare_with_tokamak(self):
        base = config.load_config("nano")
        # убираем b0/b0_grad, чтобы они вывелись из установки
        physics = {k: v for k, v in base["physics"].items()
                   if k not in ("b0", "b0_grad")}
        cfg = {**base, "physics": physics, "tokamak": {"machine": "t15md"}}
        params = prepare(cfg)
        self.assertTrue(np.isfinite(params.Oz).all())
        self.assertEqual(params.Nx, base["grid"]["Nx"])


if __name__ == "__main__":
    unittest.main()

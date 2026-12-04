"""Тесты подготовки профилей и безразмерных коэффициентов (CPU)."""

import math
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
        self.assertEqual(p.src_cos.shape, (p.Ny, p.Nz))
        self.assertEqual(p.src_sin.shape, (p.Ny, p.Nz))

    def test_finite(self):
        p = self.params
        for name in ("ne", "wp2_eff", "Oz", "alpha", "inv_1_O2",
                     "damping_mask", "src_profile", "src_cos", "src_sin"):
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

    def test_source_phase_zero_angle(self):
        # При нулевых углах фронт не наклонён: cos φ = 1, sin φ = 0, поэтому
        # источник совпадает с прежним ненаклонённым пучком (src_cos == src_profile).
        p = self.params
        self.assertTrue(np.array_equal(p.src_cos, p.src_profile))
        self.assertTrue(np.all(p.src_sin == 0.0))

    def test_source_angle_defaults_to_zero(self):
        # Конфиги без ключей угла (обратная совместимость) дают нулевой наклон.
        base = config.load_config("nano")
        src = {k: v for k, v in base["source"].items()
               if k not in ("poloidal_angle_deg", "toroidal_angle_deg")}
        p = prepare({**base, "source": src})
        self.assertTrue(np.array_equal(p.src_cos, p.src_profile))
        self.assertTrue(np.all(p.src_sin == 0.0))

    def test_source_phase_poloidal_angle(self):
        base = config.load_config("nano")
        cfg = {**base, "source": {**base["source"], "poloidal_angle_deg": 20.0}}
        p = prepare(cfg)
        self.assertTrue(np.isfinite(p.src_cos).all())
        self.assertTrue(np.isfinite(p.src_sin).all())
        # полоидальный угол сохраняется в параметрах (для стрелки на графиках)
        self.assertAlmostEqual(p.theta_p, math.radians(20.0))
        # фаза меняется вдоль y: профиль уже не совпадает с ненаклонённым
        self.assertFalse(np.allclose(p.src_cos, p.src_profile))
        self.assertGreater(np.abs(p.src_sin).max(), 0.0)

    def test_source_phase_toroidal_angle(self):
        base = config.load_config("nano")
        cfg = {**base, "source": {**base["source"], "toroidal_angle_deg": 20.0}}
        p = prepare(cfg)
        # тороидальный наклон не трогает полоидальный
        self.assertEqual(p.theta_p, 0.0)
        # фаза меняется вдоль z: профиль уже не совпадает с ненаклонённым
        self.assertFalse(np.allclose(p.src_cos, p.src_profile))

    def test_source_angle_out_of_range(self):
        base = config.load_config("nano")
        for key, value in (("poloidal_angle_deg", 90.0),
                           ("toroidal_angle_deg", -90.0)):
            cfg = {**base, "source": {**base["source"], key: value}}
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

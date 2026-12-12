"""Тесты подготовки профилей и безразмерных коэффициентов (CPU)."""

import math
import unittest

import numpy as np

from plasma_fdtd3d import config
from plasma_fdtd3d.plasma import _ne_from_flux, flux_label, ne_profile, prepare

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

    def test_prepare_with_machine(self):
        base = config.load_config("nano")
        # убираем b0/b0_grad, чтобы они вывелись из установки
        physics = {k: v for k, v in base["physics"].items()
                   if k not in ("b0", "b0_grad")}
        cfg = {**base, "physics": physics,
               "machine": config.load_machine("t15md")}
        params = prepare(cfg)
        self.assertTrue(np.isfinite(params.Oz).all())
        self.assertEqual(params.Nx, base["grid"]["Nx"])


class TestFluxProfile(unittest.TestCase):
    """Профиль ne(rho) по метке потока (этап B)."""

    TABLE = {"ne_rho": [0.0, 0.5, 1.0],
             "ne_values": [2.0e20, 1.0e20, 3.0e19]}

    def _physics(self, **over):
        base = dict(R0=2.0, a=0.5, kappa=1.0, Z_start=0.0,
                    R_start=2.5, radial_sign=-1, **self.TABLE)
        base.update(over)
        return base

    def _ne(self, physics, x, y=0.0):
        X = np.array([[[x]]], dtype=np.float64)
        Y = np.array([[[y]]], dtype=np.float64)
        return float(_ne_from_flux(physics, X, Y)[0, 0, 0])

    def test_lcfs_both_boards(self):
        # x = 0 (LCFS) на обоих бортах: rho = 1, ne = край таблицы
        self.assertAlmostEqual(
            self._ne(self._physics(R_start=2.5, radial_sign=-1), 0.0), 3.0e19)
        self.assertAlmostEqual(
            self._ne(self._physics(R_start=1.5, radial_sign=1), 0.0), 3.0e19)

    def test_lcfs_decimal_machine(self):
        # значения как у ТРТ (R0=2.15, a=0.57): x = 0 на LCFS не должно
        # проваливаться в вакуум из-за округления (R0+a)/a.
        p = self._physics(R0=2.15, a=0.57, R_start=2.72, radial_sign=-1,
                          ne_values=[1.42e20, 7.0e19, 3.3e19])
        self.assertAlmostEqual(self._ne(p, 0.0), 3.3e19)

    def test_table_interpolation(self):
        # на середине таблицы (rho = 0.5) ровно среднее значение
        self.assertAlmostEqual(self._ne(self._physics(), 0.25), 1.0e20)

    def test_vacuum_beyond_lcfs(self):
        # rho > 1 (за LCFS) -> вакуум
        self.assertEqual(self._ne(self._physics(), 0.0, y=1.0), 0.0)
        self.assertEqual(self._ne(self._physics(), -0.1), 0.0)

    def test_missing_machine_raises(self):
        p = self._physics()
        zeros = np.zeros((1, 1, 1))
        for key in ("R0", "a", "kappa", "R_start", "radial_sign"):
            q = {k: v for k, v in p.items() if k != key}
            with self.subTest(missing=key):
                with self.assertRaises(ValueError):
                    _ne_from_flux(q, zeros, zeros)

    def test_bad_tables(self):
        zeros = np.zeros((1, 1, 1))
        for bad in ({"ne_rho": [0.0, 0.5]},              # длина не совпадает
                    {"ne_rho": [0.5, 0.0, 1.0]},         # не возрастает
                    {"ne_rho": [0.0, 1.0]}):             # длина не совпадает
            with self.subTest(ne_rho=bad["ne_rho"]):
                with self.assertRaises(ValueError):
                    _ne_from_flux(self._physics(**bad), zeros, zeros)

    def test_unpaired_table_in_prepare(self):
        base = config.load_config("nano")
        cfg = {**base, "physics": {**base["physics"], "ne_rho": [0.0, 1.0]}}
        with self.assertRaises(ValueError):
            prepare(cfg)

    def test_prepare_with_table(self):
        base = config.load_config("nano")
        physics = {k: v for k, v in base["physics"].items()
                   if k not in ("b0", "b0_grad")}
        physics.update(self.TABLE)
        cfg = {**base, "physics": physics,
               "machine": {"R0": 2.0, "a": 0.5, "B0": 8.0,
                           "kappa": 1.0, "delta": 0.0},
               "geometry": {"R_start": 2.5, "radial_sign": -1}}
        p = prepare(cfg)
        self.assertEqual(p.ne.shape, (p.Nx, p.Ny, p.Nz))
        self.assertTrue(np.isfinite(p.ne).all())
        self.assertTrue((p.ne >= 0).all())
        self.assertTrue((p.ne <= 2.0e20).all())

    ANALYTIC = {"ne0": 2.0e20, "ne_edge": 3.0e19,
                "ne_alpha": 1.5, "ne_gamma": 0.5}

    def _analytic_cfg(self):
        base = config.load_config("nano")
        physics = {k: v for k, v in base["physics"].items()
                   if k not in ("b0", "b0_grad", "density_x_start",
                                "density_gradient")}
        physics.update(self.ANALYTIC)
        return {**base, "physics": physics,
                "machine": {"R0": 2.0, "a": 0.5, "B0": 8.0,
                            "kappa": 1.0, "delta": 0.0},
                "geometry": {"R_start": 2.5, "radial_sign": -1}}

    def test_analytic_profile_shape(self):
        rho = np.array([0.0, 0.5, 1.0, 1.5])
        ne = ne_profile(self.ANALYTIC, rho)
        self.assertAlmostEqual(ne[0], 2.0e20)   # ось
        self.assertAlmostEqual(ne[2], 3.0e19)   # LCFS
        self.assertEqual(ne[3], 0.0)            # за LCFS
        self.assertGreater(ne[1], 3.0e19)
        self.assertLess(ne[1], 2.0e20)

    def test_prepare_with_analytic(self):
        # Аналитика считается в ядре: таблицы и density_* нет.
        p = prepare(self._analytic_cfg())
        self.assertEqual(p.ne.shape, (p.Nx, p.Ny, p.Nz))
        self.assertTrue(np.isfinite(p.ne).all())
        self.assertTrue((p.ne >= 0).all())
        self.assertTrue((p.ne <= 2.0e20).all())

    def test_prepare_analytic_matches_ne_profile(self):
        # Ядро и viz считают одну формулу (второй реализации нет).
        cfg = self._analytic_cfg()
        p = prepare(cfg)
        resolved = config.resolve_physics(cfg)
        x = np.arange(p.Nx, dtype=np.float64) * p.dx
        y = (np.arange(p.Ny, dtype=np.float64) - p.Ny / 2.0) * p.dx
        X, Y = np.meshgrid(x, y, indexing="ij")
        expected = ne_profile(resolved, flux_label(resolved, X, Y))
        # ne не зависит от z: сверяем срез на первом слое.
        np.testing.assert_allclose(p.ne[..., 0], expected)

    def test_repo_analytic_run_matches_table(self):
        # Рабочий аналитический прогон trt_2d/o_mode_85ghz_2040x2040_analytic
        # отличается от табличного только представлением ne; профили близки.
        table = config.resolve_physics(
            config.load_config("trt_2d/o_mode_85ghz_2040x2040"))
        analytic = config.resolve_physics(
            config.load_config("trt_2d/o_mode_85ghz_2040x2040_analytic"))
        self.assertIsNone(analytic.get("ne_rho"))
        self.assertIn("ne0", analytic)
        rho = np.linspace(0.0, 1.0, 201)
        nt = ne_profile(table, rho)
        na = ne_profile(analytic, rho)
        rel = np.abs(na - nt) / np.maximum(nt, 1.0)
        self.assertLess(rel.mean(), 0.02)   # среднее расхождение < 2%


if __name__ == "__main__":
    unittest.main()

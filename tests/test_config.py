"""Тесты загрузки конфигурации и разбора аргументов CLI."""

import unittest

import numpy as np

from plasma_fdtd3d import config


class TestConfig(unittest.TestCase):
    def test_load_all_configs(self):
        for name in ("default", "smoke", "nano", "vacuum", "vacuum_nano",
                     "vacuum_a15", "vacuum_2d", "vacuum_2d_a15",
                     "t15md_2d", "t15md_2d_a15", "t15md_2d_a45"):
            cfg = config.load_config(name)
            for section in ("grid", "time", "physics", "source", "absorber",
                            "output", "visualization", "compute", "logging"):
                self.assertIn(section, cfg, f"{name}: нет секции {section}")

    def test_missing_config_raises(self):
        with self.assertRaises(FileNotFoundError):
            config.load_config("__does_not_exist__")

    def test_resolve_config_path(self):
        self.assertEqual(config.resolve_config_path("foo").name, "foo.toml")
        self.assertEqual(config.resolve_config_path("foo.toml").name, "foo.toml")
        self.assertEqual(config.resolve_config_path("default"),
                         config.CONFIG_DIR / "default.toml")

    def test_parse_args_default(self):
        args = config.parse_args([])
        self.assertEqual(args.config, config.DEFAULT_CONFIG)

    def test_parse_args_explicit(self):
        args = config.parse_args(["smoke"])
        self.assertEqual(args.config, "smoke")

    def test_parse_args_gpu(self):
        self.assertIsNone(config.parse_args([]).gpu)
        self.assertEqual(config.parse_args(["--gpu", "1"]).gpu, 1)
        self.assertEqual(config.parse_args(["smoke", "--gpu", "3"]).gpu, 3)


class TestResolvePhysics(unittest.TestCase):
    def test_without_tokamak_is_identity(self):
        cfg = config.load_config("nano")
        self.assertEqual(config.resolve_physics(cfg), cfg["physics"])

    def test_machine_derives_b0(self):
        cfg = {"physics": {}, "tokamak": {"machine": "t15md"}}
        physics = config.resolve_physics(cfg)
        machine = config.load_machine("t15md")
        self.assertAlmostEqual(physics["b0"], machine["B0"])
        self.assertAlmostEqual(physics["b0_grad"], 1.0 / machine["R0"])

    def test_explicit_physics_overrides(self):
        cfg = {"physics": {"b0": 9.9}, "tokamak": {"machine": "t15md"}}
        physics = config.resolve_physics(cfg)
        self.assertEqual(physics["b0"], 9.9)
        self.assertAlmostEqual(physics["b0_grad"],
                               1.0 / config.load_machine("t15md")["R0"])

    def test_tokamak_without_machine_raises(self):
        with self.assertRaises(ValueError):
            config.resolve_physics({"physics": {}, "tokamak": {}})

    def test_missing_machine_raises(self):
        with self.assertRaises(FileNotFoundError):
            config.load_machine("__does_not_exist__")

    def test_machine_files_have_geometry(self):
        for name in ("t15md", "globus_m2", "ft2"):
            machine = config.load_machine(name)
            for key in ("R0", "a", "B0", "kappa", "delta"):
                self.assertIn(key, machine, f"{name}: нет ключа {key}")

    def test_t15md_config_resolves(self):
        cfg = config.load_config("t15md")
        physics = config.resolve_physics(cfg)
        machine = config.load_machine(cfg["tokamak"]["machine"])
        self.assertAlmostEqual(physics["b0"], machine["B0"])


class TestVacuumConfig(unittest.TestCase):
    """Контрольные прогоны без плазмы: ne == 0 и та же геометрия, что у базы."""

    # Полноразмерная пара, быстрый nano-аналог и наклонный вариант
    PAIRS = (("vacuum", "default"), ("vacuum_nano", "nano"),
             ("vacuum_a15", "default"))

    # Секции, которые должны совпадать у вариантов вакуумного конфига
    SECTIONS = ("grid", "time", "physics", "source", "absorber", "output",
                "compute", "logging")

    def test_all_configs_have_no_plasma(self):
        from plasma_fdtd3d.plasma import prepare

        for name, _ in self.PAIRS:
            with self.subTest(config=name):
                params = prepare(config.load_config(name))
                self.assertEqual(float(params.ne.max()), 0.0)
                self.assertEqual(float(params.wp2_eff.max()), 0.0)

    def test_vacuum_matches_base_geometry(self):
        from plasma_fdtd3d.plasma import prepare

        for name, base_name in self.PAIRS:
            with self.subTest(config=name, base=base_name):
                vacuum = prepare(config.load_config(name))
                base = prepare(config.load_config(base_name))
                for attr in ("Nx", "Ny", "Nz", "n_steps", "dx", "dt", "S", "src_x"):
                    self.assertEqual(getattr(vacuum, attr), getattr(base, attr), attr)
                self.assertEqual(vacuum.periodic, base.periodic)

    def test_configs_have_title(self):
        for name, _ in self.PAIRS:
            with self.subTest(config=name):
                self.assertTrue(config.load_config(name)["visualization"]["title"])

    def test_a15_differs_only_in_poloidal_angle(self):
        """vacuum_a15 — это vacuum ровно с одним изменённым параметром."""
        diff = {}
        for section in self.SECTIONS:
            base = config.load_config("vacuum")[section]
            tilted = config.load_config("vacuum_a15")[section]
            for key in set(base) | set(tilted):
                if base.get(key) != tilted.get(key):
                    diff[f"{section}.{key}"] = (base.get(key), tilted.get(key))
        self.assertEqual(diff, {"source.poloidal_angle_deg": (0.0, 15.0)})

    def test_a15_tilts_the_wavefront_in_vacuum(self):
        """Наклон меняет фазу фронта, но не амплитудный профиль и не плотность."""
        from plasma_fdtd3d.plasma import prepare

        flat = prepare(config.load_config("vacuum"))
        tilted = prepare(config.load_config("vacuum_a15"))
        self.assertEqual(float(tilted.ne.max()), 0.0)
        self.assertEqual(float(tilted.wp2_eff.max()), 0.0)
        # Угол задаётся поперечной фазой источника (src_cos/src_sin), а не
        # гауссовым профилем амплитуды — см. plasma.py.
        self.assertTrue(np.array_equal(flat.src_profile, tilted.src_profile))
        self.assertTrue(np.allclose(flat.src_sin, 0.0))  # при 0° фаза нулевая
        self.assertFalse(np.allclose(tilted.src_sin, 0.0))
        self.assertFalse(np.allclose(flat.src_cos, tilted.src_cos))
        self.assertEqual((tilted.Nx, tilted.Ny, tilted.Nz),
                         (flat.Nx, flat.Ny, flat.Nz))


class TestVacuum2DConfig(unittest.TestCase):
    """Честное 2D: один слой по Z, ось Z периодическая, ne == 0."""

    PAIRS = (("vacuum_2d", "t15md_2d"), ("vacuum_2d_a15", "t15md_2d_a15"))
    SECTIONS = ("grid", "time", "physics", "source", "absorber", "output",
                "compute", "logging")

    def test_is_honest_2d_and_has_no_plasma(self):
        from plasma_fdtd3d.plasma import prepare

        for name, _ in self.PAIRS:
            with self.subTest(config=name):
                cfg = config.load_config(name)
                self.assertEqual(cfg["grid"]["Nz"], 1)          # один слой
                self.assertEqual(cfg["absorber"]["pml_width"][2], 0)
                params = prepare(cfg)
                self.assertEqual(params.Nz, 1)
                # ось Z без PML трактуется как периодическая
                self.assertEqual(params.periodic, (False, False, True))
                self.assertEqual(float(params.ne.max()), 0.0)
                self.assertEqual(float(params.wp2_eff.max()), 0.0)

    def test_matches_2d_base_except_density(self):
        """Отличие от 2D-пары с плазмой — только нулевая плотность."""
        for name, base_name in self.PAIRS:
            with self.subTest(config=name, base=base_name):
                diff = {}
                for section in self.SECTIONS:
                    left = config.load_config(name)[section]
                    right = config.load_config(base_name)[section]
                    for key in set(left) | set(right):
                        if left.get(key) != right.get(key):
                            diff[f"{section}.{key}"] = (left.get(key),
                                                         right.get(key))
                self.assertEqual(diff, {
                    "physics.density_gradient": (0.0, 1.5e21),
                })
                self.assertTrue(
                    config.load_config(name)["visualization"]["title"])

    def test_a15_differs_only_in_poloidal_angle(self):
        diff = {}
        for section in self.SECTIONS:
            flat = config.load_config("vacuum_2d")[section]
            tilted = config.load_config("vacuum_2d_a15")[section]
            for key in set(flat) | set(tilted):
                if flat.get(key) != tilted.get(key):
                    diff[f"{section}.{key}"] = (flat.get(key),
                                                 tilted.get(key))
        self.assertEqual(diff, {"source.poloidal_angle_deg": (0.0, 15.0)})

    def test_tilted_beam_fits_the_box(self):
        """Наклонный пучок и его пятно должны укладываться в бокс без PML.

        Именно из-за этого 2D-конфиги взяли полоидальный бокс t15md_2d
        (40 см по y), а не бокс default (5 см).
        """
        from plasma_fdtd3d.plasma import prepare

        for name, _ in self.PAIRS:
            with self.subTest(config=name):
                cfg = config.load_config(name)
                params = prepare(cfg)
                w0 = cfg["source"]["waist_lambda"] * \
                    cfg["physics"]["cells_per_wavelength"] * params.dx
                drift = (params.Nx * params.dx - params.src_x * params.dx) * \
                    np.tan(np.radians(cfg["source"]["poloidal_angle_deg"]))
                usable_half = (params.Ny / 2 - cfg["absorber"]["pml_width"][1]) \
                    * params.dx
                self.assertLess(drift + w0, usable_half,
                                f"{name}: пучок не влезает в бокс")


class TestPlasma2DConfig(unittest.TestCase):
    """Полоидальные 2D-конфиги Т-15МД: Nz = 1, ось Z периодическая, плазма есть."""

    SECTIONS = ("grid", "time", "physics", "source", "absorber", "output",
                "compute", "logging")

    def test_base_configs_are_honest_2d(self):
        from plasma_fdtd3d.plasma import prepare

        for name in ("t15md_2d", "t15md_2d_a15", "t15md_2d_a45"):
            with self.subTest(config=name):
                cfg = config.load_config(name)
                self.assertEqual(cfg["grid"]["Nz"], 1)
                self.assertEqual(cfg["absorber"]["pml_width"][2], 0)
                params = prepare(cfg)
                self.assertEqual(params.Nz, 1)
                self.assertEqual(params.periodic, (False, False, True))
                self.assertGreater(float(params.ne.max()), 0.0)

    def test_tilt_variants_differ_only_in_angle(self):
        for name, angle in (("t15md_2d_a15", 15.0), ("t15md_2d_a45", 45.0)):
            with self.subTest(config=name):
                diff = {}
                for section in self.SECTIONS:
                    base = config.load_config("t15md_2d")[section]
                    tilted = config.load_config(name)[section]
                    for key in set(base) | set(tilted):
                        if base.get(key) != tilted.get(key):
                            diff[f"{section}.{key}"] = (base.get(key),
                                                         tilted.get(key))
                self.assertEqual(diff,
                                 {"source.poloidal_angle_deg": (0.0, angle)})


if __name__ == "__main__":
    unittest.main()

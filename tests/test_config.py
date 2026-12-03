"""Тесты загрузки конфигурации и разбора аргументов CLI."""

import unittest

from plasma_fdtd3d import config


class TestConfig(unittest.TestCase):
    def test_load_all_configs(self):
        for name in ("default", "smoke", "nano", "vacuum", "vacuum_nano"):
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

    # Полноразмерная пара и быстрый nano-аналог
    PAIRS = (("vacuum", "default"), ("vacuum_nano", "nano"))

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


if __name__ == "__main__":
    unittest.main()

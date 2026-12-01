"""Тесты загрузки конфигурации и разбора аргументов CLI."""

import unittest

from plasma_fdtd3d import config


class TestConfig(unittest.TestCase):
    def test_load_all_configs(self):
        for name in ("default", "smoke", "nano"):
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


if __name__ == "__main__":
    unittest.main()

"""Тесты загрузки конфигурации и разбора аргументов CLI."""

import unittest

import numpy as np

from plasma_fdtd3d import config

# Все прогоны репозитория — идентификаторы ``<setup>/<имя>`` (configs/*/runs/).
ALL_CONFIGS = tuple(config.available_configs())


def _sibling(name, derived_from):
    """Разрешает ``derived_from`` внутри той же связки, что и ``name``."""
    return f"{name.split('/', 1)[0]}/{derived_from}"

# Секции, задающие сам расчёт: вывод, визуализация и метаданные не в счёт
DIFF_SECTIONS = ("grid", "time", "physics", "source", "absorber")

# Ожидаемое отличие производного конфига от базы: {«секция.ключ»: (база, производный)}.
# Благодаря этой таблице [meta].derived_from проверяется, а не остаётся подписью.
DERIVED_DIFFS = {
    "base_x2": {"grid.Nx": (300, 600), "time.n_steps": (900, 1800)},
    "base_x3": {"grid.Nx": (300, 900), "time.n_steps": (900, 2700)},
    "nano": {"absorber.pml_width": (20, 5), "grid.Nx": (300, 40),
             "grid.Ny": (200, 32), "grid.Nz": (200, 16),
             "source.ramp_steps": (60, 5), "time.n_steps": (900, 30)},
    "smoke": {"absorber.pml_width": (20, [20, 20, 0]), "grid.Nz": (200, 16)},
    # У семейства x_mode плотность начинается с 2 см, у базы base — с 1.5 см,
    # а поле задано явно (b0 = 2.0 Тл, b0_grad = 1/R0).
    "x_mode_3d_300x200x200": {
        "physics.b0": (1.8, 2.0),
        "physics.b0_grad": (0.3, 0.6756756756756757),
        "physics.density_x_start": (0.015, 0.02),
    },
    # Лестница x_mode_* целиком считает на density_gradient = 0.5e21 и начале
    # роста плотности density_x_start = 0.02: малый и большой боксы отличаются
    # от среднего только сеткой, а x_mode_vacuum_2d_900x1600x1 — тем, что
    # градиент обнулён (ne ≡ 0), поэтому там density_x_start оставлен
    # историческим 0.015.
    "x_mode_2d_600x800x1": {"grid.Nx": (900, 600), "grid.Ny": (1600, 800)},
    "x_mode_2d_1200x3200x1": {"grid.Nx": (900, 1200), "grid.Ny": (1600, 3200)},
    "x_mode_2d_900x1600x1_a15": {"source.poloidal_angle_deg": (0.0, 15.0)},
    "x_mode_2d_900x1600x1_a45": {"source.poloidal_angle_deg": (0.0, 45.0)},
    # Реперы слабого поглощения (damping = 0.015 против 0.3 у базовых):
    # базовые отличаются только демпфированием, наклонные — ещё и углом.
    "x_mode_2d_900x1600x1_weak": {"absorber.damping": (0.3, 0.015)},
    "x_mode_2d_900x1600x1_weak_a15": {"source.poloidal_angle_deg": (0.0, 15.0)},
    "x_mode_2d_900x1600x1_weak_a45": {"source.poloidal_angle_deg": (0.0, 45.0)},
    "x_mode_vacuum_2d_900x1600x1_weak": {"absorber.damping": (0.3, 0.015)},
    "x_mode_vacuum_2d_900x1600x1_weak_a15": {"source.poloidal_angle_deg": (0.0, 15.0)},
    "o_mode_2d_900x1600x1_weak": {"absorber.damping": (0.3, 0.015)},
    "o_mode_2d_900x1600x1_weak_a45": {"source.poloidal_angle_deg": (0.0, 45.0)},
    "circ_2d_900x1600x1_weak": {"absorber.damping": (0.3, 0.015)},
    "circ_2d_900x1600x1_weak_a15": {"source.poloidal_angle_deg": (0.0, 15.0)},
    "circ_vacuum_2d_900x1600x1_weak": {"absorber.damping": (0.3, 0.015)},
    "vacuum": {"physics.density_gradient": (1.5e21, 0.0)},
    "vacuum_nano": {"physics.density_gradient": (1.5e21, 0.0)},
    "vacuum_a15": {"source.poloidal_angle_deg": (0.0, 15.0)},
    "x_mode_vacuum_2d_900x1600x1": {
        "physics.density_gradient": (0.5e21, 0.0),
        "physics.density_x_start": (0.02, 0.015),
    },
    "x_mode_vacuum_2d_900x1600x1_a15": {"source.poloidal_angle_deg": (0.0, 15.0)},
    # O-мода и круговая: та же геометрия/плазма, отличие — поляризация источника.
    "o_mode_2d_900x1600x1": {
        "source.amplitude_ey": (0.05, 0.0),
        "source.amplitude_ez": (0.0, 0.05),
    },
    # a15 считался с увеличенным n_steps (6000) — отличие задокументировано.
    "o_mode_2d_900x1600x1_a15": {
        "source.poloidal_angle_deg": (0.0, 15.0),
        "time.n_steps": (3000, 6000),
    },
    "o_mode_2d_900x1600x1_a45": {"source.poloidal_angle_deg": (0.0, 45.0)},
    "circ_vacuum_2d_900x1600x1": {
        "source.amplitude_ez": (0.0, 0.05),
        "source.phase_ez_deg": (0.0, 90.0),
    },
    "circ_2d_900x1600x1": {
        "source.amplitude_ez": (0.0, 0.05),
        "source.phase_ez_deg": (0.0, 90.0),
    },
    "circ_2d_900x1600x1_a15": {"source.poloidal_angle_deg": (0.0, 15.0)},
}


def _config_diff(left, right):
    """Плоский diff двух конфигов по секциям расчёта: {«секция.ключ»: (a, b)}."""
    diff = {}
    for section in DIFF_SECTIONS:
        a, b = left.get(section, {}), right.get(section, {})
        for key in set(a) | set(b):
            if a.get(key) != b.get(key):
                diff[f"{section}.{key}"] = (a.get(key), b.get(key))
    return diff


class TestMeta(unittest.TestCase):
    """Секция [meta]: имя, заголовок, описание и родословная конфигов."""

    def test_all_configs_have_meta(self):
        for name in ALL_CONFIGS:
            with self.subTest(config=name):
                meta = config.meta(config.load_config(name))
                self.assertTrue(meta["name"], name)
                self.assertTrue(meta["title"], name)
                self.assertTrue(meta["description"], name)

    def test_all_configs_have_known_tags(self):
        """Каждый конфиг помечен непустыми тегами из словаря config.META_TAGS."""
        for name in ALL_CONFIGS:
            with self.subTest(config=name):
                tags = config.meta(config.load_config(name))["tags"]
                self.assertTrue(tags, f"{name}: нет тегов")
                for tag in tags:
                    self.assertIn(tag, config.META_TAGS, f"{name}: {tag}")

    def test_missing_section_gives_empty_defaults(self):
        """Конфиг без [meta] допустим: все поля пустые, заголовки исторические."""
        self.assertEqual(config.meta({}), config.META_DEFAULTS)
        self.assertEqual(config.meta({"grid": {}})["title"], "")

    def test_derived_from_points_to_existing_config(self):
        for name in ALL_CONFIGS:
            derived_from = config.meta(config.load_config(name))["derived_from"]
            if not derived_from:
                continue
            with self.subTest(config=name):
                target = _sibling(name, derived_from)
                self.assertNotEqual(target, name)
                self.assertIn(target, ALL_CONFIGS)

    def test_derived_configs_differ_as_documented(self):
        """Отличие производного конфига от базы — ровно задокументированное."""
        for name in ALL_CONFIGS:
            derived_from = config.meta(config.load_config(name))["derived_from"]
            if not derived_from:
                continue
            with self.subTest(config=name):
                key = name.split("/", 1)[1]
                self.assertIn(key, DERIVED_DIFFS,
                              f"{name}: опишите отличие от {derived_from}")
                diff = _config_diff(config.load_config(_sibling(name, derived_from)),
                                    config.load_config(name))
                self.assertEqual(diff, DERIVED_DIFFS[key])


class TestConfig(unittest.TestCase):
    def test_load_all_configs(self):
        self.assertGreater(len(ALL_CONFIGS), 10)
        for name in ALL_CONFIGS:
            cfg = config.load_config(name)
            for section in ("grid", "time", "source", "absorber",
                            "output", "visualization", "compute", "logging"):
                self.assertIn(section, cfg, f"{name}: нет секции {section}")
            # Физика: либо [physics] (non-tokamak), либо [discharge] (токaмак).
            self.assertTrue("physics" in cfg or "discharge" in cfg,
                            f"{name}: нет ни [physics], ни [discharge]")

    def test_missing_config_raises(self):
        with self.assertRaises(FileNotFoundError):
            config.load_config("__does_not_exist__")

    def test_resolve_config_path(self):
        self.assertEqual(config.resolve_config_path("foo").name, "foo.toml")
        self.assertEqual(config.resolve_config_path("foo.toml").name, "foo.toml")
        # Одиночное имя ищется по папкам runs/ всех связок
        self.assertEqual(config.resolve_config_path("base"),
                         config.CONFIG_DIR / "box_3d" / "runs" / "base.toml")
        # Адрес <setup>/<имя> указывает на configs/<setup>/runs/<имя>.toml
        self.assertEqual(
            config.resolve_config_path("box_2d/x_mode_2d_900x1600x1"),
            config.CONFIG_DIR / "box_2d" / "runs" / "x_mode_2d_900x1600x1.toml")
        # runs/ можно указать и явно
        self.assertEqual(
            config.resolve_config_path("box_2d/runs/x_mode_2d_900x1600x1"),
            config.CONFIG_DIR / "box_2d" / "runs" / "x_mode_2d_900x1600x1.toml")
        # Файлы установок конфигами не считаются
        self.assertFalse(config.resolve_config_path("t15md").is_file())

    def test_resolve_ambiguous_bare_name_raises(self):
        # Имя прогона повторяется в box_2d и t15md_2d — нужен адрес со связкой.
        with self.assertRaises(ValueError):
            config.resolve_config_path("x_mode_2d_900x1600x1")

    def test_resolve_rejects_traversal_and_absolute(self):
        for bad in ("../secrets", "box_2d/../../etc/passwd", "C:/Windows/system"):
            with self.subTest(name=bad):
                with self.assertRaises(ValueError):
                    config.resolve_config_path(bad)

    def test_config_argument_is_required(self):
        with self.assertRaises(SystemExit):
            config.parse_args([])

    def test_parse_args_explicit(self):
        args = config.parse_args(["smoke"])
        self.assertEqual(args.config, "smoke")

    def test_parse_args_gpu(self):
        self.assertIsNone(config.parse_args(["nano"]).gpu)
        self.assertEqual(config.parse_args(["nano", "--gpu", "1"]).gpu, 1)
        self.assertEqual(config.parse_args(["smoke", "--gpu", "3"]).gpu, 3)


class TestAddressSelection(unittest.TestCase):
    """Двухуровневый выбор конфига: связка → прогон."""

    def test_grouped_configs_covers_all_bundle_runs(self):
        groups = config.grouped_configs()
        setups = [s for s, _ in groups]
        self.assertEqual(setups, sorted(setups))
        for setup, runs in groups:
            self.assertTrue(runs)
            self.assertEqual(runs, sorted(runs, key=config.run_sort_key))
            # диагностические прогоны error* — в самом конце списка
            self.assertEqual([r.startswith("error") for r in runs],
                             sorted(r.startswith("error") for r in runs))
            for run in runs:
                self.assertIn(f"{setup}/{run}", config.available_configs())
        bundled = [n for n in config.available_configs() if "/" in n]
        self.assertEqual(sum(len(runs) for _, runs in groups), len(bundled))

    def test_run_sort_key_puts_error_runs_last(self):
        # Диагностические error* прогоны сортируются в конец (сейчас их нет,
        # но правило важно для появления будущих фикстур ошибок).
        names = ["o_mode_2400x1600", "error_demo", "a_mode"]
        self.assertEqual(sorted(names, key=config.run_sort_key),
                         ["a_mode", "o_mode_2400x1600", "error_demo"])

    def test_trt_runs_sorted(self):
        runs = dict(config.grouped_configs())["trt_2d"]
        self.assertEqual(runs, sorted(runs, key=config.run_sort_key))
        self.assertEqual(runs[0], "o_mode_2400x1600")

    def test_grouped_configs_has_known_setups(self):
        groups = dict(config.grouped_configs())
        for setup in ("box_2d", "box_3d", "t15md_2d"):
            self.assertIn(setup, groups)
        self.assertIn("x_mode_2d_900x1600x1", groups["box_2d"])
        self.assertIn("x_mode_2d_900x1600x1", groups["t15md_2d"])

    def test_split_address(self):
        self.assertEqual(config.split_address("box_2d/nano"), ("box_2d", "nano"))
        self.assertEqual(config.split_address("nano"), (None, "nano"))

    def test_select_address_full_address(self):
        self.assertEqual(config.select_address("t15md_2d/x_mode_2d_900x1600x1"),
                         ("t15md_2d", "x_mode_2d_900x1600x1"))

    def test_select_address_bare_unique_run(self):
        self.assertEqual(config.select_address("smoke"), ("box_3d", "smoke"))

    def test_select_address_ambiguous_bare_run_picks_first_setup(self):
        setup, run = config.select_address("x_mode_2d_900x1600x1")
        self.assertEqual(run, "x_mode_2d_900x1600x1")
        self.assertIn("x_mode_2d_900x1600x1", dict(config.grouped_configs())[setup])

    def test_select_address_unknown_falls_back_to_first(self):
        first_setup, first_runs = config.grouped_configs()[0]
        expected = (first_setup, first_runs[0])
        self.assertEqual(config.select_address(), expected)
        self.assertEqual(config.select_address("__nope__"), expected)
        self.assertEqual(config.select_address("__nope__/__nope__"), expected)


class TestResolveSource(unittest.TestCase):
    """Частота зондирования живёт в ``[source]`` (переехала из ``[physics]``)."""

    def test_returns_source_with_freq(self):
        source = config.resolve_source(
            {"source": {"freq": 1e11, "ramp_steps": 10}})
        self.assertEqual(source["freq"], 1e11)
        self.assertEqual(source["ramp_steps"], 10)

    def test_missing_freq_raises(self):
        with self.assertRaises(ValueError):
            config.resolve_source({"source": {"ramp_steps": 10}})

    def test_freq_in_physics_is_not_used(self):
        # Обратной совместимости нет: старое место не подхватывается.
        with self.assertRaises(ValueError):
            config.resolve_source({"physics": {"freq": 1e11}, "source": {}})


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

    def test_machine_section_derives_b0(self):
        """Секция [machine] (вариант B) выводит b0/b0_grad, как [tokamak]."""
        cfg = {"physics": {}, "machine": {"R0": 1.48, "B0": 2.0}}
        physics = config.resolve_physics(cfg)
        self.assertAlmostEqual(physics["b0"], 2.0)
        self.assertAlmostEqual(physics["b0_grad"], 1.0 / 1.48)

    def test_geometry_anchors_field_at_r_start(self):
        """[geometry].R_start задаёт якорь поля: b0 = B0·R0/R_start."""
        cfg = {"physics": {}, "machine": {"R0": 1.48, "B0": 2.0},
               "geometry": {"R_start": 1.48}}
        physics = config.resolve_physics(cfg)
        self.assertAlmostEqual(physics["b0"], 2.0)
        self.assertAlmostEqual(physics["b0_grad"], 1.0 / 1.48)

    def test_geometry_off_r0_shifts_the_field(self):
        """Бокс, начатый не в R0, пересчитывает якорь b0 и b0_grad."""
        cfg = {"physics": {}, "machine": {"R0": 1.48, "B0": 2.0},
               "geometry": {"R_start": 1.0}}
        physics = config.resolve_physics(cfg)
        self.assertAlmostEqual(physics["b0"], 2.0 * 1.48 / 1.0)
        self.assertAlmostEqual(physics["b0_grad"], 1.0)

    def test_physics_overrides_geometry(self):
        cfg = {"physics": {"b0": 9.9},
               "machine": {"R0": 1.48, "B0": 2.0},
               "geometry": {"R_start": 1.0}}
        physics = config.resolve_physics(cfg)
        self.assertEqual(physics["b0"], 9.9)
        self.assertAlmostEqual(physics["b0_grad"], 1.0)

    def test_geometry_without_machine_raises(self):
        with self.assertRaises(ValueError):
            config.resolve_physics({"physics": {}, "geometry": {"R_start": 1.0}})

    def test_geometry_bad_r_start_raises(self):
        for geometry in ({}, {"R_start": 0.0}, {"R_start": -1.0},
                         {"R_start": "1.48"}, {"R_start": True}):
            with self.subTest(geometry=geometry):
                with self.assertRaises(ValueError):
                    config.resolve_physics(
                        {"physics": {}, "machine": {"R0": 1.48, "B0": 2.0},
                         "geometry": geometry})

    def test_t15md_bundle_uses_geometry(self):
        """t15md_2d привязан к [geometry]; поле выводится, а не задано явно."""
        cfg = config.load_config("t15md_2d/x_mode_2d_900x1600x1")
        self.assertIn("geometry", cfg)
        # Токaмаковая связка: физика в [discharge], [physics] запрещена.
        self.assertIn("discharge", cfg)
        self.assertNotIn("physics", cfg)
        physics = config.resolve_physics(cfg)
        machine, geometry = cfg["machine"], cfg["geometry"]
        r_start, sign = geometry["R_start"], geometry["radial_sign"]
        self.assertAlmostEqual(physics["b0"], machine["B0"] * machine["R0"] / r_start)
        self.assertAlmostEqual(physics["b0_grad"], sign / r_start)

    def test_t15md_bundle_derives_field_from_machine(self):
        cfg = config.load_config("t15md_2d/x_mode_2d_900x1600x1")
        machine, geometry = cfg["machine"], cfg["geometry"]
        r_start = geometry["R_start"]
        # Бокс у внешнего края, radial_sign = -1: x = 0 на внешней грани, а
        # внешняя грань лежит на границе шнура R0 + a (зазора нет), значит
        # R_start = R0 + a.
        self.assertEqual(geometry["radial_sign"], -1)
        self.assertAlmostEqual(r_start, machine["R0"] + machine["a"], places=6)
        physics = config.resolve_physics(cfg)
        self.assertAlmostEqual(physics["b0"], machine["B0"] * machine["R0"] / r_start)
        self.assertAlmostEqual(physics["b0_grad"], -1.0 / r_start)

    def test_geometry_sign_flips_gradient(self):
        """radial_sign = -1 обращает знак b0_grad: R = R_start + radial_sign·x."""
        out = config.resolve_physics(
            {"physics": {}, "machine": {"R0": 1.48, "B0": 2.0},
             "geometry": {"R_start": 2.15, "radial_sign": -1}})
        self.assertAlmostEqual(out["b0"], 2.0 * 1.48 / 2.15)
        self.assertAlmostEqual(out["b0_grad"], -1.0 / 2.15)

    def test_geometry_bad_radial_sign_raises(self):
        for sign in (0, 0.5, 2, -2, "1", True):
            with self.subTest(radial_sign=sign):
                with self.assertRaises(ValueError):
                    config.resolve_physics(
                        {"physics": {}, "machine": {"R0": 1.48, "B0": 2.0},
                         "geometry": {"R_start": 1.0, "radial_sign": sign}})

    def test_t15md_inboard_bundle(self):
        """Проверочный внутренний бокс: radial_sign = +1, R_start = R0 - a."""
        cfg = config.load_config("t15md_2d/x_mode_2d_900x1600x1_inboard")
        machine, geometry = cfg["machine"], cfg["geometry"]
        r_start = geometry["R_start"]
        self.assertEqual(geometry["radial_sign"], 1)
        self.assertAlmostEqual(r_start, machine["R0"] - machine["a"], places=6)
        physics = config.resolve_physics(cfg)
        self.assertAlmostEqual(physics["b0"], machine["B0"] * machine["R0"] / r_start)
        self.assertAlmostEqual(physics["b0_grad"], 1.0 / r_start)

    def test_missing_machine_raises(self):
        with self.assertRaises(FileNotFoundError):
            config.load_machine("__does_not_exist__")

    def test_machine_files_have_geometry(self):
        for name in ("t15md", "globus_m2", "ft2"):
            machine = config.load_machine(name)
            for key in ("R0", "a", "B0", "kappa", "delta"):
                self.assertIn(key, machine, f"{name}: нет ключа {key}")

    def test_machine_exposes_section_and_box(self):
        """[machine]+[geometry] пробрасывают форму сечения и привязку бокса (этап B)."""
        cfg = {"physics": {},
               "machine": {"R0": 2.15, "a": 0.57, "B0": 8.0,
                           "kappa": 1.8, "delta": 0.4},
               "geometry": {"R_start": 2.72, "radial_sign": -1,
                            "Z_start": 0.0, "poloidal_tilt_deg": 0.0}}
        physics = config.resolve_physics(cfg)
        self.assertEqual(physics["R0"], 2.15)
        self.assertEqual(physics["a"], 0.57)
        self.assertEqual(physics["kappa"], 1.8)
        self.assertEqual(physics["delta"], 0.4)
        self.assertEqual(physics["R_start"], 2.72)
        self.assertEqual(physics["radial_sign"], -1)
        self.assertEqual(physics["Z_start"], 0.0)
        self.assertEqual(physics["poloidal_tilt_deg"], 0.0)

    def test_partial_machine_omits_section(self):
        """Частичный [machine] без a/kappa/delta не падает; привязка — от R0."""
        physics = config.resolve_physics(
            {"physics": {}, "machine": {"R0": 1.48, "B0": 2.0}})
        self.assertNotIn("a", physics)
        self.assertNotIn("kappa", physics)
        self.assertEqual(physics["R0"], 1.48)
        self.assertEqual(physics["R_start"], 1.48)
        self.assertEqual(physics["radial_sign"], 1)

    def test_explicit_physics_overrides_section(self):
        """Явный ключ [physics] перекрывает выведенную форму сечения."""
        physics = config.resolve_physics(
            {"physics": {"a": 0.9},
             "machine": {"R0": 2.15, "a": 0.57, "B0": 8.0}})
        self.assertEqual(physics["a"], 0.9)

    def test_x_mode_3d_300x200x200_field_matches_machine(self):
        """Поле x_mode_3d_300x200x200 задано явно и совпадает со значениями установки t15md."""
        cfg = config.load_config("x_mode_3d_300x200x200")
        physics = config.resolve_physics(cfg)
        machine = config.load_machine("t15md")
        self.assertAlmostEqual(physics["b0"], machine["B0"])
        self.assertAlmostEqual(physics["b0_grad"], 1.0 / machine["R0"])


class TestModeRule(unittest.TestCase):
    """Жёсткое правило режима: токaмак — только [discharge], иначе — [physics]."""

    def test_real_configs_obey_mode_rule(self):
        for name in config.available_configs():
            cfg = config.load_config(name)
            tokamak = "machine" in cfg or "tokamak" in cfg
            with self.subTest(name=name, tokamak=tokamak):
                if tokamak:
                    self.assertIn("discharge", cfg)
                    self.assertNotIn("physics", cfg)
                else:
                    self.assertIn("physics", cfg)
                    self.assertNotIn("discharge", cfg)

    def test_tokamak_bundles_have_nu_from_discharge(self):
        for name in ("t15md_2d/x_mode_2d_900x1600x1", "trt_2d/o_mode_2400x1600"):
            with self.subTest(name=name):
                cfg = config.load_config(name)
                physics = config.resolve_physics(cfg)
                self.assertEqual(physics["nu"], cfg["discharge"]["nu"])

    def test_groups_without_physics_for_tokamak(self):
        # В токaмаковых связках группа physics больше не используется.
        cfg = config.load_config("t15md_2d/x_mode_2d_900x1600x1")
        self.assertNotIn("physics", cfg)


class TestDischargeConflict(unittest.TestCase):
    """Профиль разряда в [physics] и [discharge] одновременно — ошибка.

    Запасной путь для конфигов, собранных вручную: в собранных связках жёсткое
    правило режима не допускает самого гибрида [machine] + [physics] + [discharge].
    """

    def test_overlap_raises(self):
        cfg = {"physics": {"ne0": 1e19}, "discharge": {"ne0": 2e19}}
        with self.assertRaises(ValueError):
            config.check_discharge_conflicts(cfg)

    def test_table_vs_analytic_raises(self):
        # разные имена ключей, но одна величина (плотность) — тоже конфликт
        cfg = {"physics": {"ne_rho": [0.0, 1.0], "ne_values": [1e20, 1e19]},
               "discharge": {"ne0": 2e20, "ne_edge": 3e19}}
        with self.assertRaises(ValueError):
            config.check_discharge_conflicts(cfg)

    def test_different_quantities_pass(self):
        # плотность в [physics], температура в [discharge] — разные величины
        cfg = {"physics": {"ne_rho": [0.0, 1.0], "ne_values": [1e20, 1e19]},
               "discharge": {"Te0": 1e3, "Te_edge": 50.0}}
        config.check_discharge_conflicts(cfg)  # не должно бросать

    def test_no_overlap_passes(self):
        cfg = {"physics": {"nu": 1e8}, "discharge": {"ne0": 2e19}}
        config.check_discharge_conflicts(cfg)  # не должно бросать

    def test_without_discharge_passes(self):
        config.check_discharge_conflicts({"physics": {"ne_rho": [0.0, 1.0]}})


class TestDischargeMerge(unittest.TestCase):
    """Профиль разряда переносится из [discharge] в [physics] (этап C)."""

    RUN = "trt_2d/o_mode_2400x1600"

    def test_run_gets_profile_from_discharge(self):
        cfg = config.load_config(self.RUN)
        self.assertNotIn("physics", cfg)  # у токaмака [physics] запрещена
        self.assertIn("ne_rho", cfg["discharge"])
        physics = config.resolve_physics(cfg)
        self.assertEqual(physics["ne_rho"], cfg["discharge"]["ne_rho"])
        self.assertEqual(physics["ne_values"], cfg["discharge"]["ne_values"])

    def test_metadata_not_merged(self):
        cfg = config.load_config(self.RUN)
        physics = config.resolve_physics(cfg)
        self.assertNotIn("name", physics)
        self.assertNotIn("Ip", physics)

    def test_explicit_physics_wins(self):
        cfg = {"physics": {"ne0": 1.0e19},
               "discharge": {"Zeff": 2.0, "lnLambda": 10.0}}
        physics = config.resolve_physics(cfg)
        self.assertEqual(physics["ne0"], 1.0e19)
        self.assertEqual(physics["Zeff"], 2.0)
        self.assertEqual(physics["lnLambda"], 10.0)


class TestVacuumConfig(unittest.TestCase):
    """Контрольные прогоны без плазмы: ne == 0 и та же геометрия, что у базы."""

    # Полноразмерная пара, быстрый nano-аналог и наклонный вариант
    PAIRS = (("vacuum", "base"), ("vacuum_nano", "nano"),
             ("vacuum_a15", "base"))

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

    PAIRS = (("x_mode_vacuum_2d_900x1600x1", "box_2d/x_mode_2d_900x1600x1"),
             ("x_mode_vacuum_2d_900x1600x1_a15", "x_mode_2d_900x1600x1_a15"))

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

    def test_tilted_beam_fits_the_box(self):
        """Наклонный пучок и его пятно должны укладываться в бокс без PML.

        Именно из-за этого 2D-конфиги взяли полоидальный бокс x_mode_2d_900x1600x1
        (40 см по y), а не бокс base (5 см).
        """
        from plasma_fdtd3d.plasma import prepare

        for name, _ in self.PAIRS:
            with self.subTest(config=name):
                cfg = config.load_config(name)
                params = prepare(cfg)
                w0 = cfg["source"]["waist_lambda"] * \
                    cfg["grid"]["cells_per_wavelength"] * params.dx
                drift = (params.Nx * params.dx - params.src_x * params.dx) * \
                    np.tan(np.radians(cfg["source"]["poloidal_angle_deg"]))
                usable_half = (params.Ny / 2 - cfg["absorber"]["pml_width"][1]) \
                    * params.dx
                self.assertLess(drift + w0, usable_half,
                                f"{name}: пучок не влезает в бокс")


class TestPlasma2DConfig(unittest.TestCase):
    """Полоидальные 2D-конфиги X-моды: Nz = 1, ось Z периодическая, плазма есть."""

    FAMILY = ("x_mode_2d_600x800x1", "box_2d/x_mode_2d_900x1600x1",
              "x_mode_2d_1200x3200x1", "x_mode_2d_900x1600x1_a15",
              "x_mode_2d_900x1600x1_a45", "x_mode_2d_900x1600x1_weak",
              "x_mode_2d_900x1600x1_weak_a15",
              "x_mode_2d_900x1600x1_weak_a45",
              "o_mode_2d_900x1600x1",
              "o_mode_2d_900x1600x1_a15", "o_mode_2d_900x1600x1_a45",
              "o_mode_2d_900x1600x1_weak",
              "o_mode_2d_900x1600x1_weak_a45",
              "circ_2d_900x1600x1", "circ_2d_900x1600x1_a15",
              "circ_2d_900x1600x1_weak", "circ_2d_900x1600x1_weak_a15")

    def test_family_is_honest_2d(self):
        from plasma_fdtd3d.plasma import prepare

        for name in self.FAMILY:
            with self.subTest(config=name):
                cfg = config.load_config(name)
                self.assertEqual(cfg["grid"]["Nz"], 1)
                self.assertEqual(cfg["absorber"]["pml_width"][2], 0)
                params = prepare(cfg)
                self.assertEqual(params.Nz, 1)
                self.assertEqual(params.periodic, (False, False, True))
                self.assertGreater(float(params.ne.max()), 0.0)


class TestPolarizationConfig(unittest.TestCase):
    """Поляризация источника: O-мода (Ez) и круговая (Ey + Ez, сдвиг 90°)."""

    def test_o_mode_drives_ez(self):
        cfg = config.load_config("o_mode_2d_900x1600x1")
        self.assertIn("o-mode", config.meta(cfg)["tags"])
        self.assertEqual(cfg["source"]["amplitude_ey"], 0.0)
        self.assertGreater(cfg["source"]["amplitude_ez"], 0.0)
        # Кадры и финальный график должны брать возбуждённую компоненту.
        self.assertEqual(cfg["output"]["plot_components"], ["Ez"])

    def test_oblique_o_mode_tilts_only_the_angle(self):
        """Наклонные O-модные конфиги — та же поляризация, другой угол."""
        base = config.load_config("o_mode_2d_900x1600x1")
        for name, angle in (("o_mode_2d_900x1600x1_a15", 15.0),
                            ("o_mode_2d_900x1600x1_a45", 45.0)):
            with self.subTest(config=name):
                cfg = config.load_config(name)
                tags = config.meta(cfg)["tags"]
                self.assertIn("o-mode", tags)
                self.assertIn("oblique", tags)
                self.assertEqual(cfg["source"]["poloidal_angle_deg"], angle)
                self.assertEqual(cfg["source"]["amplitude_ey"], 0.0)
                self.assertEqual(cfg["source"]["amplitude_ez"],
                                 base["source"]["amplitude_ez"])
                self.assertEqual(cfg["output"]["plot_components"], ["Ez"])

    def test_circular_has_equal_amplitudes_and_quarter_phase(self):
        cfg = config.load_config("circ_vacuum_2d_900x1600x1")
        src = cfg["source"]
        self.assertGreater(src["amplitude_ey"], 0.0)
        self.assertAlmostEqual(src["amplitude_ey"], src["amplitude_ez"])
        self.assertAlmostEqual(src["phase_ez_deg"], 90.0)
        # У круговой показаны обе поперечные компоненты.
        self.assertEqual(cfg["output"]["plot_components"], ["Ey", "Ez"])

    def test_circular_in_plasma_keeps_polarization_and_has_plasma(self):
        from plasma_fdtd3d.plasma import prepare

        base = config.load_config("circ_2d_900x1600x1")
        src = base["source"]
        self.assertGreater(src["amplitude_ey"], 0.0)
        self.assertAlmostEqual(src["amplitude_ey"], src["amplitude_ez"])
        self.assertAlmostEqual(src["phase_ez_deg"], 90.0)
        self.assertEqual(src["poloidal_angle_deg"], 0.0)
        self.assertEqual(base["output"]["plot_components"], ["Ey", "Ez"])
        self.assertGreater(float(prepare(base).ne.max()), 0.0)

        tilted = config.load_config("circ_2d_900x1600x1_a15")
        self.assertEqual(tilted["source"]["poloidal_angle_deg"], 15.0)
        self.assertAlmostEqual(tilted["source"]["amplitude_ez"],
                               src["amplitude_ez"])
        self.assertIn("oblique", config.meta(tilted)["tags"])
        self.assertEqual(tilted["output"]["plot_components"], ["Ey", "Ez"])
        self.assertGreater(float(prepare(tilted).ne.max()), 0.0)


class TestPlotComponents(unittest.TestCase):
    """``[output].plot_components``: обязательный непустой список компонент."""

    def test_reads_output_section(self):
        cfg = {"output": {"plot_components": ["Ey", "Ez"]}}
        self.assertEqual(config.plot_components(cfg), ["Ey", "Ez"])

    def test_deduplicates_preserving_order(self):
        cfg = {"output": {"plot_components": ["Ez", "Ey", "Ez"]}}
        self.assertEqual(config.plot_components(cfg), ["Ez", "Ey"])

    def test_missing_is_an_error(self):
        with self.assertRaises(ValueError):
            config.plot_components({"output": {}})

    def test_empty_is_an_error(self):
        with self.assertRaises(ValueError):
            config.plot_components({"output": {"plot_components": []}})

    def test_unknown_component_is_an_error(self):
        with self.assertRaises(ValueError):
            config.plot_components({"output": {"plot_components": ["Ex", "Nope"]}})

    def test_non_list_is_an_error(self):
        with self.assertRaises(ValueError):
            config.plot_components({"output": {"plot_components": "Ey"}})

    def test_all_repo_configs_have_plot_components(self):
        for name in ALL_CONFIGS:
            with self.subTest(config=name):
                comps = config.plot_components(config.load_config(name))
                self.assertTrue(comps, name)
                for comp in comps:
                    self.assertIn(comp, config.FIELD_COMPONENTS, name)


class TestContourLevels(unittest.TestCase):
    """Нормализация ``[visualization].contour_levels``: записи ``{value, color, label}``."""

    def test_tables_are_normalized(self):
        raw = [{"value": 0.3e19, "color": "#1b9e77", "label": "R-отсечка X-моды"}]
        self.assertEqual(config.normalize_contour_levels(raw), raw)

    def test_defaults_are_filled(self):
        self.assertEqual(config.normalize_contour_levels([{"value": 1.0e19}]),
                         [{"value": 1.0e19, "color": "", "label": ""}])

    def test_plain_numbers_are_accepted(self):
        self.assertEqual(config.normalize_contour_levels([1.5e19]),
                         [{"value": 1.5e19, "color": "", "label": ""}])

    def test_missing_value_is_an_error(self):
        with self.assertRaises(ValueError):
            config.normalize_contour_levels([{"color": "#1b9e77"}])

    def test_unknown_key_is_an_error(self):
        with self.assertRaises(ValueError):
            config.normalize_contour_levels([{"value": 1e19, "colour": "#1b9e77"}])

    def test_non_list_is_an_error(self):
        with self.assertRaises(ValueError):
            config.normalize_contour_levels(1.5e19)

    def test_contour_levels_reads_visualization_section(self):
        cfg = {"visualization": {"contour_levels": [1.5e19]}}
        self.assertEqual(config.contour_levels(cfg),
                         [{"value": 1.5e19, "color": "", "label": ""}])
        self.assertEqual(config.contour_levels({}), [])

    def test_all_repo_configs_use_level_records(self):
        """Каждый конфиг переведён на записи; цвет — hex, отсечки подписаны."""
        for name in ALL_CONFIGS:
            with self.subTest(config=name):
                specs = config.contour_levels(config.load_config(name))
                self.assertTrue(specs, f"{name}: нет уровней контуров")
                for spec in specs:
                    self.assertEqual(set(spec), {"value", "color", "label"})
                    self.assertGreater(spec["value"], 0.0)
                    self.assertTrue(spec["color"].startswith("#"), name)


class TestAxisAspect(unittest.TestCase):
    """Нормализация ``[visualization].axis_aspect``: пара ``(x, y)`` или авто."""

    def test_zero_pair_is_auto(self):
        self.assertEqual(config.normalize_axis_aspect([0, 0]), (0.0, 0.0))

    def test_pair_becomes_floats(self):
        self.assertEqual(config.normalize_axis_aspect([1, 2]), (1.0, 2.0))

    def test_partial_zero_is_an_error(self):
        for raw in ([0, 2], [2, 0], [0, 1.5]):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    config.normalize_axis_aspect(raw)

    def test_negative_is_an_error(self):
        with self.assertRaises(ValueError):
            config.normalize_axis_aspect([-1, 1])

    def test_wrong_shape_is_an_error(self):
        for raw in ([1], [1, 2, 3], 1.0, "1,1", [True, True], ["1", "1"]):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    config.normalize_axis_aspect(raw)

    def test_axis_aspect_reads_visualization_section(self):
        cfg = {"visualization": {"axis_aspect": [1, 1]}}
        self.assertEqual(config.axis_aspect(cfg), (1.0, 1.0))
        self.assertEqual(config.axis_aspect({}), config.AXIS_ASPECT_AUTO)

    def test_all_repo_configs_use_2_1(self):
        for name in ALL_CONFIGS:
            with self.subTest(config=name):
                self.assertEqual(config.axis_aspect(config.load_config(name)),
                                 (2.0, 1.0))


if __name__ == "__main__":
    unittest.main()

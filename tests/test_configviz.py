"""Тесты визуализатора конфигурации (без GUI)."""

import os
import tempfile
import tomllib
import unittest

import matplotlib
import numpy as np

# Неинтерактивный бэкенд фиксируется здесь явно (как и в `test_visualization`):
# сам файл тестов «без GUI», а бэкенд по умолчанию на Windows — TkAgg, и
# figure() начинает создавать окна.
matplotlib.use("Agg")

from matplotlib.backends.backend_agg import FigureCanvasAgg

from plasma_fdtd3d import config, configviz


class TestCutoffs(unittest.TestCase):
    def test_o_mode_cutoff(self):
        # Для 60 ГГц O-модная отсечка ≈ 4.46e19 м⁻³.
        ne_c = configviz.o_mode_cutoff_density(60e9)
        self.assertAlmostEqual(ne_c / 1e19, 4.46, places=1)

    def test_x_mode_cutoffs_ordering(self):
        ne_r, ne_l = configviz.x_mode_cutoff_densities(60e9, 2.0)
        # L-отсечка всегда выше R-отсечки.
        self.assertGreater(ne_l, ne_r)
        self.assertGreater(ne_l, 0.0)


class TestConfigFigure(unittest.TestCase):
    def test_build_and_save(self):
        cfg = config.load_config("nano")
        fig = configviz.build_figure(cfg, "nano")
        self.addCleanup(fig.clear)
        self.assertGreaterEqual(len(fig.axes), 6)  # 6 панелей + colorbar'ы
        FigureCanvasAgg(fig)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.png")
            fig.savefig(path)
            self.assertGreater(os.path.getsize(path), 0)

    def test_absorber_hatch_vs_heatmap(self):
        cfg = config.load_config("nano")
        hatch = configviz.build_figure(cfg, "nano")
        self.addCleanup(hatch.clear)
        heat = configviz.build_figure(cfg, "nano", show_absorber_heatmap=True)
        self.addCleanup(heat.clear)

        def box_axes(fig):
            return [ax for ax in fig.axes if ax.get_title().startswith("Схема бокса")]

        self.assertEqual(len(box_axes(hatch)), 2)
        self.assertEqual(len(box_axes(heat)), 2)
        self.assertFalse(any(ax.images for ax in box_axes(hatch)))
        self.assertTrue(all(ax.images for ax in box_axes(heat)))

    def test_poloidal_angle_label(self):
        def texts(fig):
            return [t.get_text() for ax in fig.axes for t in ax.texts]

        base = configviz.build_figure(config.load_config("nano"), "nano")
        self.addCleanup(base.clear)
        cfg = config.load_config("nano")
        cfg["source"]["poloidal_angle_deg"] = 30.0
        tilted = configviz.build_figure(cfg, "nano")
        self.addCleanup(tilted.clear)

        self.assertFalse(any("θ_p" in s for s in texts(base)))
        self.assertTrue(any("θ_p" in s for s in texts(tilted)))

    def test_available_configs(self):
        names = configviz._available_configs()
        for name in ("box_3d/base", "box_3d/smoke", "box_3d/nano",
                     "box_3d/vacuum", "box_3d/vacuum_nano",
                     "box_3d/vacuum_a15", "box_2d/x_mode_vacuum_2d_900x1600x1",
                     "box_2d/x_mode_vacuum_2d_900x1600x1_a15",
                     "box_3d/x_mode_3d_300x200x200", "box_2d/x_mode_2d_600x800x1",
                     "box_2d/x_mode_2d_900x1600x1", "box_2d/x_mode_2d_1200x3200x1",
                     "box_2d/x_mode_2d_900x1600x1_a15", "box_2d/x_mode_2d_900x1600x1_a45",
                     "box_2d/o_mode_2d_900x1600x1", "box_2d/o_mode_2d_900x1600x1_a15",
                     "box_2d/o_mode_2d_900x1600x1_a45", "box_2d/circ_vacuum_2d_900x1600x1",
                     "box_2d/circ_2d_900x1600x1", "box_2d/circ_2d_900x1600x1_a15"):
            self.assertIn(name, names)

    def test_title_from_config(self):
        """[meta].title идёт в заголовок дашборда и в сводку."""
        cfg = config.load_config("nano")
        cfg["meta"]["title"] = "Проверка описания"
        fig = configviz.build_figure(cfg, "nano")
        self.addCleanup(fig.clear)
        self.assertIn("Проверка описания", fig.get_suptitle())
        texts = [t.get_text() for ax in fig.axes for t in ax.texts]
        self.assertTrue(any("Проверка описания" in s for s in texts), texts)

    def test_name_and_lineage_in_summary(self):
        """[meta].name и [meta].derived_from видны в текстовой сводке."""
        fig = configviz.build_figure(config.load_config("x_mode_vacuum_2d_900x1600x1"),
                                     "x_mode_vacuum_2d_900x1600x1")
        self.addCleanup(fig.clear)
        texts = [t.get_text() for ax in fig.axes for t in ax.texts]
        self.assertTrue(any("X-мода, вакуум 2D" in s for s in texts), texts)
        self.assertTrue(any("x_mode_2d_900x1600x1" in s for s in texts), texts)

    def test_title_absent_keeps_historical_header(self):
        cfg = config.load_config("nano")
        cfg.pop("meta", None)
        fig = configviz.build_figure(cfg, "nano")
        self.addCleanup(fig.clear)
        self.assertTrue(fig.get_suptitle().startswith("Параметры расчёта"))
        texts = [t.get_text() for ax in fig.axes for t in ax.texts]
        self.assertFalse(any("Описание" in s for s in texts), texts)
        self.assertFalse(any("Имя" in s for s in texts), texts)
        self.assertTrue(any("Конфигурация : nano" in s for s in texts), texts)

    def test_vacuum_title_in_header_and_summary(self):
        fig = configviz.build_figure(config.load_config("vacuum"), "vacuum")
        self.addCleanup(fig.clear)
        self.assertTrue(fig.get_suptitle().startswith("Вакуум"), fig.get_suptitle())
        texts = [t.get_text() for ax in fig.axes for t in ax.texts]
        self.assertTrue(any("Описание" in s for s in texts), texts)


class TestCutoffStyle(unittest.TestCase):
    """Цвет и подпись кривых отсечек берутся из уровней контуров (допуск 1 %)."""

    LEVELS = [{"value": 4.46e19, "color": "#d95f02", "label": "O-отсечка"}]

    def test_matched_level_takes_color_and_label(self):
        color, label = configviz._cutoff_style(self.LEVELS, 4.4656e19,
                                               "tab:orange", "O-мода")
        self.assertEqual(color, "#d95f02")
        self.assertEqual(label, "O-отсечка (4.46e19)")

    def test_unmatched_keeps_defaults(self):
        color, label = configviz._cutoff_style(self.LEVELS, 0.3e19,
                                               "tab:green", "X-мода R")
        self.assertEqual((color, label), ("tab:green", "X-мода R"))

    def test_empty_color_keeps_default_color(self):
        levels = [{"value": 0.3e19, "color": "", "label": "R-отсечка X-моды"}]
        color, label = configviz._cutoff_style(levels, 0.2988e19,
                                               "tab:green", "X-мода R")
        self.assertEqual(color, "tab:green")
        self.assertEqual(label, "R-отсечка X-моды (0.30e19)")

    def test_matched_level_without_label_keeps_default_label(self):
        levels = [{"value": 0.3e19, "color": "#1b9e77", "label": ""}]
        color, label = configviz._cutoff_style(levels, 0.2988e19,
                                               "tab:green", "X-мода R")
        self.assertEqual((color, label), ("#1b9e77", "X-мода R"))

    def test_nan_cutoff_does_not_match(self):
        color, label = configviz._cutoff_style(self.LEVELS, float("nan"),
                                               "tab:purple", "X-мода L")
        self.assertEqual((color, label), ("tab:purple", "X-мода L"))

    def test_dashboard_uses_config_cutoff_labels(self):
        cfg = config.load_config("box_2d/x_mode_2d_900x1600x1")
        fig = configviz.build_figure(cfg, "box_2d/x_mode_2d_900x1600x1")
        self.addCleanup(fig.clear)
        panel = [ax for ax in fig.axes if ax.get_title() == "Плотность и отсечки"][0]
        labels = [text.get_text() for text in panel.get_legend().get_texts()]
        self.assertIn("R-отсечка X-моды (0.30e19)", labels)
        self.assertIn("O-отсечка (4.46e19)", labels)


class TestMachineGeometryLabels(unittest.TestCase):
    """Сводка читает секции [machine]/[geometry]."""

    def test_machine_label_from_section(self):
        cfg = {"machine": {"R0": 1.48, "B0": 2.0}}
        self.assertEqual(configviz._machine_label(cfg), "R0=1.48 м, B0=2 Тл")

    def test_machine_label_absent(self):
        self.assertEqual(configviz._machine_label({}), "—")

    def test_geometry_label(self):
        cfg = {"geometry": {"R_start": 1.48, "Z_start": 0.0}}
        self.assertEqual(configviz._geometry_label(cfg),
                         "R_start = 1.48 м, Z_start = 0 м")

    def test_geometry_label_absent(self):
        self.assertIsNone(configviz._geometry_label({}))

    def test_t15md_summary_shows_machine_and_geometry(self):
        cfg = config.load_config("t15md_2d/x_mode_2d_900x1600x1")
        fig = configviz.build_figure(cfg, "t15md_2d/x_mode_2d_900x1600x1")
        self.addCleanup(fig.clear)
        summary = "\n".join(t.get_text() for ax in fig.axes for t in ax.texts)
        self.assertIn("Установка    : R0=1.48 м, B0=2 Тл", summary)
        r_start = cfg["geometry"]["R_start"]
        self.assertIn(f"Геометрия    : R_start = {r_start:g} м, Z_start = 0 м", summary)
        self.assertNotIn("Установка    : —", summary)


class TestGeometryPanel(unittest.TestCase):
    """Панель «Геометрия»: сечение Миллера, заглушки, отрисовка без GUI."""

    def test_miller_boundary_is_closed_and_scaled(self):
        machine = {"R0": 1.48, "a": 0.67, "kappa": 1.7, "delta": 0.3}
        R, Z = configviz.miller_boundary(machine)
        self.assertAlmostEqual(R[0], R[-1])
        self.assertAlmostEqual(Z[0], Z[-1])
        self.assertAlmostEqual(max(abs(Z)), 1.7 * 0.67, places=2)

    def test_plasma_geometry_for_machine_config(self):
        cfg = config.load_config("t15md_2d/x_mode_2d_900x1600x1")
        fig = configviz.build_geometry_figure(
            cfg, "Плазма", "t15md_2d/x_mode_2d_900x1600x1")
        self.addCleanup(fig.clear)
        labels = [line.get_label() for ax in fig.axes for line in ax.get_lines()]
        self.assertIn("граница плазмы", labels)
        self.assertIn("магнитная ось", labels)
        FigureCanvasAgg(fig)

    def test_box_sits_at_outboard_edge(self):
        cfg = config.load_config("t15md_2d/x_mode_2d_900x1600x1")
        fig = configviz.build_geometry_figure(cfg, "Плазма")
        self.addCleanup(fig.clear)
        boxes = [p for ax in fig.axes for p in ax.patches
                 if isinstance(p, configviz.Rectangle)]
        self.assertEqual(len(boxes), 1)
        box = boxes[0]
        machine, geometry = cfg["machine"], cfg["geometry"]
        dx = (2.99792458e8 / cfg["source"]["freq"]) / \
            cfg["grid"]["cells_per_wavelength"]
        Lx = cfg["grid"]["Nx"] * dx
        # radial_sign = -1: x = 0 на внешней грани, бокс уходит внутрь; внешняя грань — на LCFS.
        self.assertEqual(geometry["radial_sign"], -1)
        self.assertAlmostEqual(geometry["R_start"], machine["R0"] + machine["a"],
                               places=6)
        self.assertAlmostEqual(box.get_x(), geometry["R_start"] - Lx, places=6)
        self.assertAlmostEqual(box.get_x() + box.get_width(),
                               machine["R0"] + machine["a"], places=6)

    def test_inboard_box_and_source(self):
        cfg = config.load_config("t15md_2d/x_mode_2d_900x1600x1_inboard")
        fig = configviz.build_geometry_figure(cfg, "Плазма")
        self.addCleanup(fig.clear)
        box = [p for ax in fig.axes for p in ax.patches
               if isinstance(p, configviz.Rectangle)][0]
        machine, geometry = cfg["machine"], cfg["geometry"]
        # radial_sign = +1: x = 0 на внутренней грани = R0 - a, бокс уходит наружу.
        self.assertEqual(geometry["radial_sign"], 1)
        self.assertAlmostEqual(geometry["R_start"], machine["R0"] - machine["a"],
                               places=6)
        self.assertAlmostEqual(box.get_x(), geometry["R_start"], places=6)
        star = [line for ax in fig.axes for line in ax.get_lines()
                if line.get_label() == "источник"][0]
        # источник у внутреннего края: чуть больше R_start, но внутри бокса
        self.assertGreater(star.get_xdata()[0], geometry["R_start"])
        self.assertLess(star.get_xdata()[0], box.get_x() + box.get_width())

    def test_source_star_in_box(self):
        cfg = config.load_config("t15md_2d/x_mode_2d_900x1600x1")
        fig = configviz.build_geometry_figure(cfg, "Плазма")
        self.addCleanup(fig.clear)
        stars = [line for ax in fig.axes for line in ax.get_lines()
                 if line.get_label() == "источник"]
        self.assertEqual(len(stars), 1)
        star = stars[0]
        self.assertEqual(star.get_marker(), "*")
        self.assertEqual(star.get_color(), "gold")
        dx = (2.99792458e8 / cfg["source"]["freq"]) / \
            cfg["grid"]["cells_per_wavelength"]
        src_x = configviz._pml_width(cfg)[0] + cfg["source"]["offset_from_pml"]
        r_start, sign = cfg["geometry"]["R_start"], cfg["geometry"]["radial_sign"]
        self.assertAlmostEqual(star.get_xdata()[0], r_start + sign * src_x * dx)
        self.assertAlmostEqual(star.get_ydata()[0], cfg["geometry"]["Z_start"])
        # звезда — внутри бокса по R
        lo, hi = sorted((r_start, r_start + sign * cfg["grid"]["Nx"] * dx))
        self.assertGreater(star.get_xdata()[0], lo)
        self.assertLess(star.get_xdata()[0], hi)

    def test_geometry_without_machine_is_stub(self):
        cfg = config.load_config("box_3d/nano")
        fig = configviz.build_geometry_figure(cfg, "Плазма")
        self.addCleanup(fig.clear)
        texts = " ".join(t.get_text() for ax in fig.axes for t in ax.texts)
        self.assertIn("Нет установки", texts)

    def test_unimplemented_variant_is_stub(self):
        cfg = config.load_config("t15md_2d/x_mode_2d_900x1600x1")
        variant = configviz.GEOMETRY_VARIANTS[1]
        fig = configviz.build_geometry_figure(cfg, variant)
        self.addCleanup(fig.clear)
        texts = " ".join(t.get_text() for ax in fig.axes for t in ax.texts)
        self.assertIn("заглушка", texts)
        self.assertIn(variant, fig.get_suptitle())

    def test_geometry_with_summary(self):
        label = "t15md_2d/x_mode_2d_900x1600x1"
        cfg = config.load_config(label)
        fig = configviz.build_geometry_figure(cfg, "Плазма", label, with_summary=True)
        self.addCleanup(fig.clear)
        labels = [line.get_label() for ax in fig.axes for line in ax.get_lines()]
        texts = " ".join(t.get_text() for ax in fig.axes for t in ax.texts)
        self.assertIn("граница плазмы", labels)
        self.assertIn("Конфигурация : " + label, texts)


class TestProfilesMidplane(unittest.TestCase):
    """Профиль ne(x) на вкладке «Профили» берётся по оси пучка (y = 0), не по кромке.

    Регрессия: раньше использовался срез ``ne[:, 0, 0]`` (нижняя кромка
    ``y = -Ly/2``). Для полносеченческого бокса это давало «ноль везде, кроме
    полочки в центре».
    """

    def _cfg_params(self):
        cfg = config.load_config("t15md_2d/x_mode_2d_900x1600x1")
        return cfg, configviz.prepare(cfg)

    def test_field_data_uses_midplane(self):
        cfg, params = self._cfg_params()
        d = configviz._field_data(cfg, params=params)
        mid = params.ne[:, params.Ny // 2, params.Nz // 2]
        np.testing.assert_array_equal(d.ne, mid)
        # на краевом боксе кромка y = -Ly/2 даёт заметно меньшее ne
        self.assertGreater(d.ne.max(), params.ne[:, 0, 0].max())

    def test_summary_max_ne_uses_midplane(self):
        cfg, params = self._cfg_params()
        text = configviz._summary_text(cfg, params, "t15md_2d/x_mode_2d_900x1600x1")
        mid_max = params.ne[:, params.Ny // 2, params.Nz // 2].max()
        self.assertIn(f"Max ne       : {mid_max / 1e19:.2f} e19", text)


class TestCliArgs(unittest.TestCase):
    """CLI конфигуратора: конфиг необязателен (''''pfdtd-viz [config]'''')."""

    def test_config_optional(self):
        self.assertIsNone(configviz._parse_args([]).config)

    def test_explicit_config(self):
        self.assertEqual(configviz._parse_args(["box_3d/nano"]).config,
                         "box_3d/nano")


class TestWindowTitle(unittest.TestCase):
    """Путь открытого конфига идёт в заголовок окна, а не в статусную строку."""

    def test_base_title_without_path(self):
        self.assertEqual(configviz.window_title(), configviz.WINDOW_TITLE)

    def test_path_appended_to_title(self):
        self.assertEqual(configviz.window_title("/tmp/x.toml"),
                         f"{configviz.WINDOW_TITLE} — /tmp/x.toml")


class TestLaunchLive(unittest.TestCase):
    """Кнопка «Открыть live»: запуск pfdtd-live с текущим конфигом."""

    def test_live_command_module_and_config(self):
        cmd = configviz.live_command("box_2d/x_mode_2d_900x1600x1")
        self.assertEqual(cmd[1:], ["-m", configviz.LIVE_MODULE,
                                   "box_2d/x_mode_2d_900x1600x1"])

    def test_pythonw_preferred_when_present(self):
        import os
        import sys
        from pathlib import Path
        expected = sys.executable
        if os.name == "nt":
            windowed = Path(sys.executable).with_name("pythonw.exe")
            if windowed.is_file():
                expected = str(windowed)
        self.assertEqual(configviz.pythonw_executable(), expected)


class TestLiveCliArgs(unittest.TestCase):
    """pfdtd-live: конфиг тоже необязателен (первый прогон по умолчанию)."""

    def test_config_optional(self):
        try:
            from plasma_fdtd3d import live
        except Exception as exc:  # pragma: no cover - без CUDA/SDK
            self.skipTest(f"live недоступен: {exc}")
        self.assertIsNone(live._parse_args([]).config)
        self.assertEqual(live._parse_args(["nano"]).config, "nano")
        self.assertIsNone(live._parse_args([]).gpu)


class TestTabs(unittest.TestCase):
    """Вкладки по физике и дамп собранного конфига."""

    def test_profiles_tab(self):
        cfg = config.load_config("box_2d/x_mode_2d_900x1600x1")
        fig = configviz.build_profiles_figure(cfg, "box_2d/x_mode_2d_900x1600x1")
        self.addCleanup(fig.clear)
        titles = [ax.get_title() for ax in fig.axes]
        self.assertIn("Плотность и отсечки", titles)
        self.assertIn("Магнитное поле B0_z(x)", titles)

    def test_source_tab(self):
        fig = configviz.build_source_figure(config.load_config("box_3d/nano"),
                                            "box_3d/nano")
        self.addCleanup(fig.clear)
        self.assertTrue(any(ax.get_title().startswith("Пучок источника")
                            for ax in fig.axes))

    def test_schematics_tab_heatmap(self):
        cfg = config.load_config("box_3d/nano")
        fig = configviz.build_schematics_figure(cfg, "box_3d/nano",
                                                show_absorber_heatmap=True)
        self.addCleanup(fig.clear)
        boxes = [ax for ax in fig.axes if ax.get_title().startswith("Схема бокса")]
        self.assertEqual(len(boxes), 2)
        self.assertTrue(all(ax.images for ax in boxes))
        self.assertTrue(any(ax.get_title().startswith("Пучок источника")
                            for ax in fig.axes))

    def test_summary_tab(self):
        fig = configviz.build_summary_figure(config.load_config("nano"), "nano")
        self.addCleanup(fig.clear)
        texts = " ".join(t.get_text() for ax in fig.axes for t in ax.texts)
        self.assertIn("Конфигурация : nano", texts)

    def test_discharge_tab(self):
        name = "trt_2d/o_mode_2400x1600"
        cfg = config.load_config(name)
        fig = configviz.build_discharge_figure(cfg, name)
        self.addCleanup(fig.clear)
        titles = [ax.get_title() for ax in fig.axes]
        self.assertIn("Плотность ne(ρ)", titles)
        self.assertIn("Te(ρ) и ν_ei(ρ)", titles)
        texts = " ".join(t.get_text() for ax in fig.axes for t in ax.texts)
        self.assertIn("Профиль : ne: таблица", texts)

    def test_discharge_conflict_raises(self):
        # Собранный вручную гибрид [physics]+[discharge] отвергается.
        cfg = {"physics": {"ne0": 2e19}, "discharge": {"ne0": 1e19},
               "__validation__": "конфликт профиля"}
        with self.assertRaises(ValueError):
            configviz.build_discharge_figure(cfg, "synthetic")

    def test_error_figure(self):
        fig = configviz.draw_error(configviz.Figure(),
                                   "Профиль задан дважды: ne_rho", "demo")
        self.addCleanup(fig.clear)
        texts = " ".join(t.get_text() for ax in fig.axes for t in ax.texts)
        self.assertIn("Профиль задан дважды", texts)

    def test_discharge_tab_without_section_is_stub(self):
        name = "box_2d/x_mode_2d_900x1600x1"
        fig = configviz.build_discharge_figure(config.load_config(name), name)
        self.addCleanup(fig.clear)
        texts = " ".join(t.get_text() for ax in fig.axes for t in ax.texts)
        self.assertIn("Разряд не задан", texts)

    def test_config_dump_roundtrip(self):
        cfg = config.load_config("t15md_2d/x_mode_2d_900x1600x1")
        dumped = configviz.config_dump(cfg)
        self.assertIn("[machine]", dumped)
        self.assertIn("[geometry]", dumped)
        self.assertEqual(tomllib.loads(dumped), cfg)

    def test_config_dump_skips_validation(self):
        cfg = {"grid": {"Nx": 2}, "__validation__": "текст ошибки"}
        self.assertIn("__validation__", cfg)
        self.assertNotIn("__validation__", configviz.config_dump(cfg))

    def test_config_dump_escapes_strings(self):
        cfg = {"meta": {"title": 'a "b" c'}, "grid": {"Nx": 2}}
        parsed = tomllib.loads(configviz.config_dump(cfg))
        self.assertEqual(parsed["meta"]["title"], 'a "b" c')


if __name__ == "__main__":
    unittest.main()

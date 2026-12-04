"""Тесты заголовков, диапазона шкалы поля, контуров плотности и стрелки пучка."""

import math
import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

import matplotlib

# Бэкенд фиксируется до импорта pyplot: GUI-бэкенд (TkAgg по умолчанию) даёт
# окна, из-за которых `unittest discover` подвешивается, а проверки размера
# канваса в `test_plot_final_uses_the_adapted_canvas` разбираются иначе
# (канвас 6.4×4.8 дюйма вместо адаптивного размера).
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.text import Annotation

from plasma_fdtd3d.visualization import (BEAM_ARROW_ALPHA, BEAM_ARROW_HALFY,
                                         BEAM_ARROW_SCALE, BEAM_ARROW_XMAX,
                                         FIG_COLORBAR, FIG_DPI, FIG_FIELD_WIDTH,
                                         FIG_HEIGHT, FIG_MARGIN_X, FIG_MARGIN_Y,
                                         FIG_WIDTH, _axes, _axis_aspect,
                                         _beam_axis, _contour_colors,
                                         _contour_label, _contour_levels,
                                         _draw_density_contours, _figure_size,
                                         _final_title, _resolve_range,
                                         _title_text, plot_final, save_animation)

HISTORICAL = "3D FDTD в FP32: Отражение X-моды (60 ГГц)"


class TestTitles(unittest.TestCase):
    """[meta].title в заголовках графиков; пустое значение — как раньше."""

    def setUp(self):
        self.params = SimpleNamespace(freq=60e9)

    def test_empty_title_keeps_historical_text(self):
        self.assertEqual(_title_text("", self.params), HISTORICAL)
        self.assertEqual(_title_text("", self.params, suffix="шаг 120"),
                         HISTORICAL + ", шаг 120")
        self.assertEqual(_final_title("", self.params),
                         HISTORICAL + " от замагниченной плазмы")

    def test_custom_title_replaces_subject(self):
        title = "Вакуум: ne == 0"
        self.assertEqual(_title_text(title, self.params),
                         "Вакуум: ne == 0 (60 ГГц)")
        self.assertEqual(_title_text(title, self.params, suffix="шаг 120"),
                         "Вакуум: ne == 0 (60 ГГц), шаг 120")
        self.assertEqual(_final_title(title, self.params), "Вакуум: ne == 0 (60 ГГц)")


class TestResolveRange(unittest.TestCase):
    def test_both_zero_is_auto_symmetric(self):
        field = np.array([[-0.2, 0.5], [0.3, -0.1]])
        vmin, vmax = _resolve_range({"vmin": 0, "vmax": 0}, field)
        self.assertAlmostEqual(vmax, 0.5)
        self.assertAlmostEqual(vmin, -0.5)

    def test_explicit_range_unchanged(self):
        field = np.array([[-0.2, 0.5], [0.3, -0.1]])
        vmin, vmax = _resolve_range({"vmin": -0.3, "vmax": 0.3}, field)
        self.assertEqual((vmin, vmax), (-0.3, 0.3))

    def test_single_zero_boundary_is_auto(self):
        field = np.array([-2.0, 1.0, 0.5])
        vmin, vmax = _resolve_range({"vmin": -0.3, "vmax": 0}, field)
        self.assertEqual(vmin, -0.3)      # явная граница не тронута
        self.assertAlmostEqual(vmax, 2.0)  # авто = max|поле|

    def test_lower_zero_boundary_is_auto(self):
        field = np.array([-2.0, 1.0, 0.5])
        vmin, vmax = _resolve_range({"vmin": 0, "vmax": 0.4}, field)
        self.assertAlmostEqual(vmin, -2.0)
        self.assertEqual(vmax, 0.4)

    def test_missing_keys_default_to_auto(self):
        field = np.array([3.0, -1.0])
        vmin, vmax = _resolve_range({}, field)
        self.assertEqual((vmin, vmax), (-3.0, 3.0))

    def test_range_covers_all_arrays(self):
        # Для анимации диапазон должен считаться по всем кадрам сразу.
        frames = np.stack([
            np.full((4, 4), 0.1),
            np.full((4, 4), -0.7),
        ])
        vmin, vmax = _resolve_range({"vmin": 0, "vmax": 0}, frames)
        self.assertEqual((vmin, vmax), (-0.7, 0.7))

    def test_all_zero_field_is_non_degenerate(self):
        field = np.zeros((3, 3))
        vmin, vmax = _resolve_range({"vmin": 0, "vmax": 0}, field)
        self.assertLess(vmin, vmax)


class TestContours(unittest.TestCase):
    """Контуры плотности: уровни из конфига, цвета и легенда."""

    VIS = {"contour_levels": [
        {"value": 0.3e19, "color": "#1b9e77", "label": "R-отсечка X-моды"},
        {"value": 1.0e19, "color": "", "label": ""},
        {"value": 4.46e19, "color": "#d95f02", "label": "O-отсечка"},
    ]}

    def test_levels_outside_ne_are_skipped(self):
        ne = np.array([[0.0, 1.2e19], [1.5e19, 2.0e19]])
        self.assertEqual(_contour_levels(self.VIS, ne),
                         [{"value": 0.3e19, "color": "#1b9e77",
                           "label": "R-отсечка X-моды"},
                          {"value": 1.0e19, "color": "", "label": ""}])

    def test_level_at_maximum_is_skipped(self):
        # уровень ровно на максимуме даёт вырожденный контур
        ne = np.array([[0.0, 1.0e19]])
        self.assertEqual([s["value"] for s in _contour_levels(self.VIS, ne)],
                         [0.3e19])

    def test_levels_are_sorted_by_value(self):
        vis = {"contour_levels": [{"value": 2.0e19}, {"value": 0.3e19}]}
        ne = np.array([[0.0, 3.0e19]])
        self.assertEqual([s["value"] for s in _contour_levels(vis, ne)],
                         [0.3e19, 2.0e19])

    def test_zero_density_has_no_levels(self):
        self.assertEqual(_contour_levels(self.VIS, np.zeros((2, 2))), [])

    def test_missing_key_has_no_levels(self):
        # без ключа контуры не рисуются
        self.assertEqual(_contour_levels({}, np.array([[0.0, 1.0]])), [])

    def test_colors_come_from_config_and_auto_otherwise(self):
        specs = _contour_levels(self.VIS, np.array([[0.0, 2.0e19]]))
        colors = _contour_colors(specs)
        by_value = {spec["value"]: color for spec, color in zip(specs, colors)}
        self.assertEqual(by_value[0.3e19], "#1b9e77")
        self.assertNotIn(by_value[1.0e19], ("#1b9e77", "#d95f02"))
        self.assertEqual(len(set(colors)), len(colors))

    def test_label_text_includes_value(self):
        self.assertEqual(_contour_label(
            {"value": 0.3e19, "color": "", "label": "R-отсечка X-моды"}),
            "R-отсечка X-моды (0.30e19)")
        self.assertEqual(_contour_label({"value": 1.0e19, "color": "", "label": ""}),
                         "1.00e19")

    def test_legend_lists_levels_with_values(self):
        x = np.linspace(0.0, 10.0, 31)
        y = np.linspace(-5.0, 5.0, 31)
        ne = np.tile(np.linspace(0.0, 4.0e19, 31), (31, 1))
        fig, ax = plt.subplots()
        try:
            cs = _draw_density_contours(ax, x, y, ne, self.VIS)
            # 4.46e19 выше максимума ne — не рисуется
            self.assertEqual(list(cs.levels), [0.3e19, 1.0e19])
            labels = [text.get_text() for text in ax.get_legend().get_texts()]
            self.assertEqual(labels, ["R-отсечка X-моды (0.30e19)", "1.00e19"])
            self.assertFalse(cs.labelTexts)  # подписи только в легенде, не на линиях
        finally:
            plt.close(fig)

    def test_zero_density_draws_nothing(self):
        x = np.linspace(0.0, 10.0, 11)
        fig, ax = plt.subplots()
        try:
            self.assertIsNone(
                _draw_density_contours(ax, x, x, np.zeros((11, 11)), self.VIS))
            self.assertIsNone(ax.get_legend())
        finally:
            plt.close(fig)


class TestAxisAspect(unittest.TestCase):
    """Масштаб осей ``[visualization].axis_aspect``: анимация и финальный PNG."""

    VIS = {"axis_aspect": [1, 2]}

    def setUp(self):
        self.params = SimpleNamespace(Nx=8, Ny=6, dx=0.25e-3, freq=60e9,
                                      src_x=2, theta_p=0.0)
        self.ey = np.zeros((8, 6))
        self.meta = {"title": ""}

    def tearDown(self):
        plt.close("all")

    def test_auto_by_default(self):
        self.assertEqual(_axis_aspect({}), "auto")
        self.assertEqual(_axis_aspect({"axis_aspect": [0, 0]}), "auto")

    def test_pair_becomes_ratio(self):
        self.assertEqual(_axis_aspect({"axis_aspect": [1, 1]}), 1.0)
        self.assertEqual(_axis_aspect({"axis_aspect": [2, 1]}), 0.5)
        self.assertEqual(_axis_aspect({"axis_aspect": [1, 2]}), 2.0)

    def test_bad_pair_is_an_error(self):
        with self.assertRaises(ValueError):
            _axis_aspect({"axis_aspect": [0, 2]})

    def test_plot_final_sets_axes_aspect(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plot_final(self.ey, self.ey, self.params, self.VIS, self.meta, show=True)
        self.assertEqual(plt.gca().get_aspect(), 2.0)

    def test_animation_passes_aspect_to_imshow(self):
        calls = []
        real = plt.Axes.imshow

        def spy(ax, *args, **kwargs):
            calls.append(kwargs)
            return real(ax, *args, **kwargs)

        frames = np.zeros((2, 8, 6))
        # ``plt.close`` глушим, иначе фигура закроется до замера её размера
        with mock.patch.object(plt.Axes, "imshow", spy), \
                mock.patch("plasma_fdtd3d.visualization.FuncAnimation") as anim_cls, \
                mock.patch("plasma_fdtd3d.visualization.plt.close"):
            save_animation("unused", frames, self.ey, self.params, self.VIS,
                           self.meta, frame_every=1, fps=5)
            canvas = tuple(plt.gcf().get_size_inches())
        self.assertEqual(calls[0]["aspect"], 2.0)
        # кадры анимации — того же размера и разрешения, что финальный PNG
        self.assertEqual(canvas, _figure_size(self.VIS, _axes(self.params)[0]))
        self.assertEqual(anim_cls.return_value.save.call_args.kwargs["dpi"],
                         FIG_DPI)


class TestFigureSize(unittest.TestCase):
    """Холст подстраивается под ``axis_aspect``, чтобы не было пустых полей."""

    def setUp(self):
        self.params = SimpleNamespace(Nx=8, Ny=6, dx=0.25e-3, freq=60e9,
                                      src_x=2, theta_p=0.0)
        self.meta = {"title": ""}
        self.extent = _axes(self.params)[0]

    def tearDown(self):
        plt.close("all")

    def test_auto_keeps_historical_canvas(self):
        self.assertEqual(_figure_size({"axis_aspect": [0, 0]}, self.extent),
                         (FIG_WIDTH, FIG_HEIGHT))
        self.assertEqual(_figure_size({}, self.extent), (FIG_WIDTH, FIG_HEIGHT))

    def test_canvas_matches_field_shape(self):
        # бокс 0.2 x 0.15 см при [2, 1] даёт область 0.2 x 0.075 -> H/W = 0.375
        vis = {"axis_aspect": [2, 1]}
        fig_w, fig_h = _figure_size(vis, self.extent)
        lx = self.extent[1] - self.extent[0]
        ly = self.extent[3] - self.extent[2]
        self.assertAlmostEqual(fig_w, FIG_FIELD_WIDTH + FIG_COLORBAR + FIG_MARGIN_X)
        self.assertAlmostEqual(
            fig_h, FIG_FIELD_WIDTH * _axis_aspect(vis) * ly / lx + FIG_MARGIN_Y)

    def test_taller_box_gives_taller_canvas(self):
        flat = _figure_size({"axis_aspect": [1, 1]}, [0.0, 1.0, -0.1, 0.1])
        tall = _figure_size({"axis_aspect": [1, 1]}, [0.0, 1.0, -1.0, 1.0])
        self.assertLess(flat[1], tall[1])
        self.assertEqual(flat[0], tall[0])   # ширина холста не зависит от бокса

    def test_plot_final_uses_the_adapted_canvas(self):
        ey = np.zeros((8, 6))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plot_final(ey, ey, self.params, {"axis_aspect": [2, 1]}, self.meta,
                       show=True)
        self.assertEqual(tuple(plt.gcf().get_size_inches()),
                         _figure_size({"axis_aspect": [2, 1]}, self.extent))

    def test_png_is_saved_at_figure_dpi(self):
        ey = np.zeros((8, 6))
        with mock.patch.object(plt.Figure, "savefig") as savefig:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                plot_final(ey, ey, self.params, {"axis_aspect": [0, 0]},
                           self.meta, save_path="final.png")
        self.assertEqual(savefig.call_args.kwargs["dpi"], FIG_DPI)


class TestBeamArrow(unittest.TestCase):
    """Стрелка направления пучка на графиках поля."""

    def setUp(self):
        self.params = SimpleNamespace(Nx=8, Ny=6, dx=0.25e-3, freq=60e9,
                                      src_x=2, theta_p=0.0)
        self.meta = {"title": ""}
        self.vis = {"axis_aspect": [0, 0]}

    def tearDown(self):
        plt.close("all")

    def _render(self):
        ey = np.zeros((8, 6))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plot_final(ey, ey, self.params, self.vis, self.meta, show=True)

    def _annotations(self):
        return [t for t in plt.gca().texts if isinstance(t, Annotation)]

    def test_straight_beam_reaches_x_max(self):
        self.assertEqual(_beam_axis(1.0, 0.0, 5.0, 10.0), (5.0, 0.0))

    def test_positive_angle_goes_to_plus_y_and_is_trimmed(self):
        ex, ey = _beam_axis(0.0, 45.0, 100.0, 1.0)
        self.assertAlmostEqual(ex, 1.0)
        self.assertAlmostEqual(ey, 1.0)

    def test_negative_angle_goes_to_minus_y(self):
        ex, ey = _beam_axis(0.0, -45.0, 100.0, 1.0)
        self.assertAlmostEqual(ey, -1.0)

    def test_arrow_drawn_without_any_label(self):
        for angle_deg in (0.0, 15.0):
            with self.subTest(angle=angle_deg):
                plt.close("all")
                self.params.theta_p = math.radians(angle_deg)
                self._render()
                ax = plt.gca()
                # ровно одна аннотация — сама стрелка, текста у неё нет
                self.assertEqual(len(self._annotations()), 1)
                self.assertFalse([t.get_text() for t in ax.texts if t.get_text()])

    def test_arrow_is_shortened_by_a_third_and_faded(self):
        self.params.theta_p = math.radians(15.0)
        self._render()
        ann = self._annotations()[0]
        sx = self.params.src_x * self.params.dx * 100
        extent, _, _ = _axes(self.params)
        ex, ey = _beam_axis(sx, 15.0, extent[1] * BEAM_ARROW_XMAX,
                            extent[3] * BEAM_ARROW_HALFY)
        short = math.hypot(ann.xy[0] - sx, ann.xy[1])
        full = math.hypot(ex - sx, ey)
        self.assertAlmostEqual(short / full, BEAM_ARROW_SCALE)
        self.assertAlmostEqual(ann.arrow_patch.get_alpha(), BEAM_ARROW_ALPHA)

    def test_arrow_starts_at_source_plane_going_plus_x(self):
        self._render()
        ann = self._annotations()[0]
        sx = self.params.src_x * self.params.dx * 100
        self.assertAlmostEqual(ann.xyann[0], sx)
        self.assertEqual(ann.xyann[1], 0.0)
        self.assertGreater(ann.xy[0], sx)


if __name__ == "__main__":
    unittest.main()

"""Тесты заголовков, диапазона шкалы поля и контуров плотности."""

import unittest
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from plasma_fdtd3d.visualization import (_contour_colors, _contour_label,
                                         _contour_levels, _draw_density_contours,
                                         _final_title, _resolve_range,
                                         _title_text)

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


if __name__ == "__main__":
    unittest.main()

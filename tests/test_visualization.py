"""Тесты заголовков, диапазона шкалы поля и контуров плотности."""

import unittest
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from plasma_fdtd3d.visualization import (_contour_colors, _contour_levels,
                                         _draw_density_contours, _final_title,
                                         _resolve_range, _title_text)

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
    """Контуры плотности: уровни из конфига, цвета и подписи."""

    VIS = {"contour_levels": [0.3e19, 1.0e19, 4.46e19]}

    def test_levels_outside_ne_are_skipped(self):
        ne = np.array([[0.0, 1.2e19], [1.5e19, 2.0e19]])
        self.assertEqual(_contour_levels(self.VIS, ne), [0.3e19, 1.0e19])

    def test_level_at_maximum_is_skipped(self):
        # уровень ровно на максимуме даёт вырожденный контур без подписи
        ne = np.array([[0.0, 1.0e19]])
        self.assertEqual(_contour_levels(self.VIS, ne), [0.3e19])

    def test_zero_density_has_no_levels(self):
        self.assertEqual(_contour_levels(self.VIS, np.zeros((2, 2))), [])

    def test_missing_key_has_no_levels(self):
        self.assertEqual(_contour_levels({}, np.array([[0.0, 1.0]])), [])

    def test_colors_are_distinct_and_match_levels(self):
        levels = [0.3e19, 1.0e19, 2.0e19]
        colors = _contour_colors(levels)
        self.assertEqual(len(colors), len(levels))
        self.assertEqual(len(set(colors)), len(levels))

    def test_single_level_has_single_color(self):
        self.assertEqual(len(_contour_colors([1.0e19])), 1)

    def test_levels_are_labelled_on_the_axes(self):
        x = np.linspace(0.0, 10.0, 31)
        y = np.linspace(-5.0, 5.0, 31)
        ne = np.tile(np.linspace(0.0, 4.0e19, 31), (31, 1))
        fig, ax = plt.subplots()
        try:
            cs = _draw_density_contours(ax, x, y, ne, self.VIS)
            self.assertEqual(list(cs.levels), [0.3e19, 1.0e19])
            labels = [text.get_text() for text in cs.labelTexts]
            self.assertEqual(len(labels), 2)
            self.assertIn("0.30e19", labels)
            self.assertIn("1.00e19", labels)
        finally:
            plt.close(fig)

    def test_zero_density_draws_nothing(self):
        x = np.linspace(0.0, 10.0, 11)
        fig, ax = plt.subplots()
        try:
            self.assertIsNone(
                _draw_density_contours(ax, x, x, np.zeros((11, 11)), self.VIS))
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()

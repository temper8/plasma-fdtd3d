"""Тесты автоматического выбора диапазона шкалы поля (``_resolve_range``)."""

import unittest
from types import SimpleNamespace

import numpy as np

from plasma_fdtd3d.visualization import _final_title, _resolve_range, _title_text

HISTORICAL = "3D FDTD в FP32: Отражение X-моды (60 ГГц)"


class TestTitles(unittest.TestCase):
    """[visualization].title в заголовках графиков; пустое значение — как раньше."""

    def setUp(self):
        self.params = SimpleNamespace(freq=60e9)

    def test_empty_title_keeps_historical_text(self):
        self.assertEqual(_title_text("", self.params), HISTORICAL)
        self.assertEqual(_title_text("", self.params, suffix="шаг 120"),
                         HISTORICAL + ", шаг 120")
        self.assertEqual(_final_title({}, self.params),
                         HISTORICAL + " от замагниченной плазмы")

    def test_custom_title_replaces_subject(self):
        vis = {"title": "Вакуум: ne == 0"}
        self.assertEqual(_title_text(vis["title"], self.params),
                         "Вакуум: ne == 0 (60 ГГц)")
        self.assertEqual(_title_text(vis["title"], self.params, suffix="шаг 120"),
                         "Вакуум: ne == 0 (60 ГГц), шаг 120")
        self.assertEqual(_final_title(vis, self.params), "Вакуум: ne == 0 (60 ГГц)")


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


if __name__ == "__main__":
    unittest.main()

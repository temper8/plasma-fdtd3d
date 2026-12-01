"""Тесты визуализатора конфигурации (без GUI)."""

import os
import tempfile
import unittest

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

    def test_available_configs(self):
        names = configviz._available_configs()
        for name in ("default", "smoke", "nano", "t15md"):
            self.assertIn(name, names)


if __name__ == "__main__":
    unittest.main()

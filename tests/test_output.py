"""Тесты сохранения результатов."""

import os
import tempfile
import unittest

import numpy as np

from plasma_fdtd3d import output


class TestSaveFields(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.fields = {name: np.zeros((4, 3, 2), dtype=np.float32)
                       for name in ("Ex", "Ey", "Bz")}
        self.frames = {"Ey": np.zeros((2, 4, 3), dtype=np.float32)}
        self.meta = dict(Nx=4, Ny=3, Nz=2, dx=0.25e-3)

    def tearDown(self):
        self.tmp.cleanup()

    def test_save_and_load(self):
        path = output.save_fields(self.dir, self.fields, self.frames,
                                  self.meta, ["Ey", "Bz"])
        self.assertTrue(os.path.isfile(path))
        with np.load(path) as z:
            self.assertIn("Ey", z.files)
            self.assertIn("Bz", z.files)
            self.assertNotIn("Ex", z.files)
            self.assertEqual(z["Ey"].shape, (4, 3, 2))
            self.assertEqual(z["frames_Ey"].shape, (2, 4, 3))
            self.assertEqual(list(z["frame_components"]), ["Ey"])
            self.assertEqual(int(z["Nx"]), 4)

    def test_multiple_plot_components(self):
        frames = {"Ey": np.zeros((2, 4, 3), dtype=np.float32),
                  "Ez": np.ones((2, 4, 3), dtype=np.float32)}
        path = output.save_fields(self.dir, self.fields, frames, self.meta, ["Ey"])
        with np.load(path) as z:
            self.assertIn("frames_Ey", z.files)
            self.assertIn("frames_Ez", z.files)
            self.assertEqual(list(z["frame_components"]), ["Ey", "Ez"])

    def test_frames_none(self):
        path = output.save_fields(self.dir, self.fields, None, self.meta, ["Ey"])
        with np.load(path) as z:
            self.assertFalse([k for k in z.files if k.startswith("frames_")])

    def test_unknown_component_raises(self):
        with self.assertRaises(ValueError):
            output.save_fields(self.dir, self.fields, self.frames, self.meta, ["Nope"])


class TestMakeRunDir(unittest.TestCase):
    def test_creates_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = output.make_run_dir(tmp)
            self.assertTrue(os.path.isdir(run_dir))
            self.assertEqual(os.path.dirname(run_dir), tmp)


class TestLiveMetricsWriter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        # Вложенный путь проверяет и авто-создание родительской папки
        self.path = os.path.join(self.tmp.name, "output", "live.log")

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def _read(path):
        with open(path, encoding="utf-8") as fh:
            return fh.read().splitlines()

    def test_writes_header_and_row(self):
        writer = output.LiveMetricsWriter(self.path, min_interval_s=0.0)
        writer.log(config="box_2d/x", step=10, n_steps=100, fps=25.0,
                   physics_ms=3.5, per_step_ms=0.35, render_ms=18.0,
                   component="|E|", angle_deg=15.0)
        writer.close()
        lines = self._read(self.path)
        self.assertEqual(lines[0], output.LiveMetricsWriter.HEADER)
        self.assertEqual(len(lines), 2)
        cols = output.LiveMetricsWriter.COLUMNS
        row = lines[1].split(",")
        self.assertEqual(row[cols.index("config")], "box_2d/x")
        self.assertEqual(row[cols.index("step")], "10")
        self.assertEqual(row[cols.index("component")], "|E|")
        self.assertEqual(row[cols.index("angle_deg")], "15.0000")
        self.assertEqual(row[cols.index("physics_ms")], "3.5000")

    def test_throttles_by_interval(self):
        writer = output.LiveMetricsWriter(self.path, min_interval_s=100.0)
        writer.log(step=1)
        writer.log(step=2)
        writer.close()
        self.assertEqual(len(self._read(self.path)), 2)  # шапка + 1 строка

    def test_rotation_by_size(self):
        writer = output.LiveMetricsWriter(self.path, max_bytes=120,
                                          backup_count=2, min_interval_s=0.0)
        for i in range(10):
            writer.log(step=i, config="c")
        writer.close()
        header = output.LiveMetricsWriter.HEADER
        for suffix in ("", ".1", ".2"):
            path = self.path + suffix
            self.assertTrue(os.path.isfile(path), path)
            self.assertEqual(self._read(path)[0], header)
        self.assertFalse(os.path.exists(self.path + ".3"))

    def test_rotation_without_backups(self):
        writer = output.LiveMetricsWriter(self.path, max_bytes=120,
                                          backup_count=0, min_interval_s=0.0)
        for i in range(10):
            writer.log(step=i)
        writer.close()
        self.assertFalse(os.path.exists(self.path + ".1"))
        self.assertEqual(self._read(self.path)[0],
                         output.LiveMetricsWriter.HEADER)

    def test_appends_across_sessions(self):
        output.LiveMetricsWriter(self.path, min_interval_s=0.0).close()
        writer = output.LiveMetricsWriter(self.path, min_interval_s=0.0)
        writer.log(step=1)
        writer.close()
        lines = self._read(self.path)
        self.assertEqual(sum(l == output.LiveMetricsWriter.HEADER
                             for l in lines), 1)
        self.assertEqual(len(lines), 2)

    def test_open_error_is_swallowed(self):
        # Путь указывает на папку — открыть файл нельзя, но это не падает
        writer = output.LiveMetricsWriter(self.tmp.name, min_interval_s=0.0)
        self.assertIsNotNone(writer.error)
        writer.log(step=1)
        writer.close()


if __name__ == "__main__":
    unittest.main()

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


if __name__ == "__main__":
    unittest.main()

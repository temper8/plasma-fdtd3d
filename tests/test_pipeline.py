"""End-to-end smoke-тест расчёта на конфиге ``nano`` (требует CUDA)."""

import os
import tempfile
import unittest

import numpy as np

from plasma_fdtd3d import config, output
from plasma_fdtd3d.plasma import prepare

try:
    from numba_cuda_mlir import cuda
    CUDA_AVAILABLE = cuda.is_available()
except Exception:  # pragma: no cover - зависит от окружения
    CUDA_AVAILABLE = False


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA-устройство недоступно")
class TestPipeline(unittest.TestCase):
    def test_end_to_end_nano(self):
        from plasma_fdtd3d.simulation import run

        cfg = config.load_config("nano")
        params = prepare(cfg)
        result = run(params, cfg)

        shape = (params.Nx, params.Ny, params.Nz)
        expected = {"Ex", "Ey", "Ez", "Bx", "By", "Bz", "Jx", "Jy", "Jz"}
        self.assertEqual(set(result.fields), expected)
        for name, arr in result.fields.items():
            self.assertEqual(arr.shape, shape, name)
            self.assertTrue(np.isfinite(arr).all(), name)

        self.assertIsNotNone(result.frames)
        self.assertEqual(result.frames.shape[1:], (params.Nx, params.Ny))
        self.assertTrue(np.isfinite(result.frames).all())
        self.assertGreater(result.elapsed, 0.0)
        self.assertGreater(result.mcells_per_sec, 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            path = output.save_fields(tmp, result.fields, result.frames,
                                      {"Nx": params.Nx}, ["Ey"])
            self.assertTrue(os.path.isfile(path))

    def test_gpu_name_logged(self):
        from plasma_fdtd3d.simulation import run

        cfg = config.load_config("nano")
        params = prepare(cfg)
        with self.assertLogs("plasma_fdtd3d.simulation", level="INFO") as logs:
            run(params, cfg)
        self.assertTrue(any("GPU:" in message for message in logs.output),
                        logs.output)

    def test_bad_gpu_index_raises(self):
        from plasma_fdtd3d.simulation import _select_device

        with self.assertRaises(ValueError):
            _select_device({"compute": {"device": 10 ** 6}})


if __name__ == "__main__":
    unittest.main()

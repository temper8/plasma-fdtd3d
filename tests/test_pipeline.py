"""End-to-end smoke-тест расчёта на конфиге ``nano`` (требует CUDA)."""

import math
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
        self.assertEqual(set(result.frames), {"Ey"})
        frame = result.frames["Ey"]
        self.assertEqual(frame.shape[1:], (params.Nx, params.Ny))
        self.assertTrue(np.isfinite(frame).all())
        self.assertGreater(result.elapsed, 0.0)
        self.assertGreater(result.mcells_per_sec, 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            path = output.save_fields(tmp, result.fields, result.frames,
                                      {"Nx": params.Nx}, ["Ey"])
            self.assertTrue(os.path.isfile(path))

    def test_beam_angle_zero_matches_baseline(self):
        """Нулевые углы дают битово тот же результат, что и конфиг без ключей."""
        from plasma_fdtd3d.simulation import run

        base = config.load_config("nano")
        src = {k: v for k, v in base["source"].items()
               if k not in ("poloidal_angle_deg", "toroidal_angle_deg")}
        baseline = run(prepare({**base, "source": src}), base)
        tilted = run(prepare(base), base)
        for name in baseline.fields:
            self.assertTrue(np.array_equal(baseline.fields[name], tilted.fields[name]),
                            name)

    def test_plot_component_selects_field(self):
        """[output].plot_components задаёт компоненты кадров (для O-моды — Ez)."""
        from plasma_fdtd3d.simulation import run

        base = config.load_config("nano")
        cfg = {**base, "output": {**base["output"], "plot_components": ["Ez"]}}
        result = run(prepare(cfg), cfg)
        self.assertEqual(result.plot_components, ("Ez",))
        self.assertEqual(result.frames["Ez"].shape[1:],
                         (result.params.Nx, result.params.Ny))

    def test_beam_poloidal_angle_changes_field(self):
        """Ненулевой полоидальный угол наклоняет фронт и меняет поле."""
        from plasma_fdtd3d.simulation import run

        base = config.load_config("nano")
        straight = run(prepare(base), base)
        cfg = {**base, "source": {**base["source"], "poloidal_angle_deg": 20.0}}
        tilted = run(prepare(cfg), cfg)
        for name, arr in tilted.fields.items():
            self.assertTrue(np.isfinite(arr).all(), name)
        self.assertFalse(np.allclose(tilted.fields["Ey"], straight.fields["Ey"]))

    def test_gpu_name_logged(self):
        from plasma_fdtd3d.simulation import run

        cfg = config.load_config("nano")
        params = prepare(cfg)
        with self.assertLogs("plasma_fdtd3d.simulation", level="INFO") as logs:
            run(params, cfg)
        self.assertTrue(any("GPU:" in message for message in logs.output),
                        logs.output)

    def test_simulation_step_frame_and_angle(self):
        """Класс Simulation: пошаговое продвижение, срез и смена угла на ходу."""
        from plasma_fdtd3d.simulation import Simulation

        cfg = config.load_config("nano")
        sim = Simulation(prepare(cfg), cfg)
        self.assertEqual(sim.step_index, 0)

        sim.step(5)
        self.assertEqual(sim.step_index, 5)
        frame = sim.frame("Ey")
        self.assertEqual(frame.shape, (sim.Nx, sim.Ny))
        self.assertTrue(np.isfinite(frame).all())

        before = float(sim.src_cos.sum())
        sim.set_source_angle(poloidal_deg=10.0)
        after = float(sim.src_cos.sum())
        self.assertNotAlmostEqual(before, after)
        self.assertAlmostEqual(sim.params.theta_p, math.radians(10.0))

        sim.sync()
        fields = sim.fields()
        self.assertEqual(set(fields), {"Ex", "Ey", "Ez", "Bx", "By", "Bz",
                                        "Jx", "Jy", "Jz"})

    def test_bad_gpu_index_raises(self):
        from plasma_fdtd3d.simulation import _select_device

        with self.assertRaises(ValueError):
            _select_device({"compute": {"device": 10 ** 6}})


if __name__ == "__main__":
    unittest.main()

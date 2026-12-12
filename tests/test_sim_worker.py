"""Тесты рабочего потока вьювера (:mod:`plasma_fdtd3d.sim_worker`).

Поток не зависит от Tkinter/CUDA, поэтому тесты используют «фейковый» sim без
атрибута ``device_index`` (привязка устройства пропускается, CuPy не
импортируется) и не требуют дисплея.
"""

import time
import unittest

import numpy as np

from plasma_fdtd3d.sim_worker import Frame, SimWorker


class FakeSim:
    """Минимальный двойник Simulation для тестов без GPU."""

    def __init__(self, nx=6, ny=4, n_steps=100):
        self.Nx, self.Ny, self.Nz = nx, ny, 1
        self.n_steps = n_steps
        self.step_index = 0
        self.angle = None
        self.step_calls = []

    def step(self, n):
        self.step_calls.append(n)
        self.step_index += n

    def sync(self):
        pass

    def frame(self, component):
        return np.full((self.Nx, self.Ny), float(self.step_index), np.float32)

    def frame_magnitude(self):
        return np.full((self.Nx, self.Ny), 1.0, np.float32)

    def set_source_angle(self, poloidal_deg=None, toroidal_deg=None):
        self.angle = poloidal_deg


class BoomSim(FakeSim):
    """Sim, падающий на шаге."""

    def step(self, n):
        raise RuntimeError("boom")


def wait_until(predicate, timeout=2.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.003)
    return predicate()


def poll_until(worker, predicate, timeout=2.0):
    """Крутит ``worker.poll()``, пока кадр не удовлетворит ``predicate``.

    Возвращает последний полученный кадр (даже если условие не выполнено).
    """
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        frame = worker.poll()
        if frame is not None:
            last = frame
            if predicate(frame):
                return frame
        time.sleep(0.002)
    return last


class WorkerTestCase(unittest.TestCase):
    def make_worker(self, sim=None, **kwargs):
        worker = SimWorker(sim, **kwargs)
        self.addCleanup(worker.stop)
        return worker


class TestLifecycle(WorkerTestCase):
    def test_start_stop_joins(self):
        worker = self.make_worker(FakeSim())
        worker.start()
        self.assertTrue(worker.is_alive())
        worker.stop()
        self.assertFalse(worker.is_alive())

    def test_start_is_idempotent(self):
        worker = self.make_worker(FakeSim())
        worker.start()
        thread = worker._thread
        worker.start()
        self.assertIs(worker._thread, thread)

    def test_stop_without_start(self):
        worker = self.make_worker()
        worker.stop()          # не должен падать
        self.assertFalse(worker.is_alive())


class TestStepping(WorkerTestCase):
    def test_single_step_publishes_frame(self):
        sim = FakeSim()
        worker = self.make_worker(sim)
        worker.start()
        worker.request_step()
        frame = poll_until(worker, lambda f: f.step_index > 0)
        self.assertIsNotNone(frame)
        self.assertGreater(frame.step_index, 0)
        self.assertEqual(frame.component, "|E|")
        self.assertEqual(frame.n_steps, sim.n_steps)
        self.assertIsNotNone(frame.data)
        self.assertIsNone(frame.error)

    def test_runs_until_n_steps_then_pauses(self):
        sim = FakeSim(n_steps=7)
        worker = self.make_worker(sim)
        worker.start()
        worker.set_speed(1000)
        worker.set_running(True)
        frame = poll_until(worker, lambda f: f.step_index >= 7)
        self.assertEqual(frame.step_index, 7)
        self.assertTrue(wait_until(lambda: not worker.running))
        self.assertLessEqual(sim.step_index, 7)

    def test_pause_stops_stepping(self):
        sim = FakeSim()
        worker = self.make_worker(sim)
        worker.start()
        worker.set_speed(1)
        worker.set_running(True)
        poll_until(worker, lambda f: f.step_index > 0)
        worker.set_running(False)
        self.assertTrue(wait_until(lambda: not worker.running))
        time.sleep(0.05)
        frozen = sim.step_index
        time.sleep(0.05)
        self.assertEqual(sim.step_index, frozen)

    def test_unlimited_ignores_n_steps(self):
        sim = FakeSim(n_steps=3)
        worker = self.make_worker(sim)
        worker.start()
        worker.set_speed(1000)
        worker.set_unlimited(True)
        worker.set_running(True)
        poll_until(worker, lambda f: f.step_index >= 20)
        self.assertGreaterEqual(sim.step_index, 20)
        self.assertTrue(worker.running)


class TestCommands(WorkerTestCase):
    def test_angle_applied_in_worker(self):
        sim = FakeSim()
        worker = self.make_worker(sim)
        worker.start()
        worker.set_angle(12.5)
        self.assertTrue(wait_until(lambda: sim.angle == 12.5))

    def test_component_switch_republishes_when_paused(self):
        sim = FakeSim()
        worker = self.make_worker(sim)
        worker.start()
        worker.set_component("Ey")
        frame = poll_until(worker, lambda f: f.component == "Ey")
        self.assertEqual(frame.component, "Ey")
        self.assertEqual(frame.step_index, 0)

    def test_set_sim_resets_metrics(self):
        worker = self.make_worker(FakeSim())
        worker.start()
        worker.set_speed(1000)
        worker.set_running(True)
        poll_until(worker, lambda f: f.step_index > 0)
        new_sim = FakeSim(n_steps=50)
        worker.set_sim(new_sim)
        self.assertTrue(wait_until(lambda: worker.sim is new_sim))
        self.assertTrue(wait_until(lambda: worker.per_step_ms == 0.0))


class TestFrames(WorkerTestCase):
    def test_drop_oldest_keeps_latest(self):
        worker = self.make_worker()
        for i in range(5):
            worker._publish(Frame(data=np.array([i]), component="Ey",
                                  step_index=i, n_steps=0, physics_ms=0.0,
                                  per_step_ms=0.0))
        frame = worker.poll()
        self.assertEqual(frame.step_index, 4)
        self.assertIsNone(worker.poll())

    def test_poll_empty_returns_none(self):
        worker = self.make_worker()
        self.assertIsNone(worker.poll())


class TestErrors(WorkerTestCase):
    def test_error_is_reported_and_pauses(self):
        worker = self.make_worker(BoomSim())
        worker.start()
        worker.set_running(True)
        with self.assertLogs("plasma_fdtd3d", level="ERROR"):
            frame = poll_until(worker, lambda f: f.error is not None)
        self.assertIsNotNone(frame)
        self.assertIn("boom", frame.error)
        self.assertIsNone(frame.data)
        self.assertTrue(wait_until(lambda: not worker.running))


class TestBudget(WorkerTestCase):
    def test_steps_for_tick_respects_budget_and_cap(self):
        worker = self.make_worker(step_budget_ms=40.0, speed_cap=10)
        worker._per_step_ms = 0.0
        self.assertEqual(worker.steps_for_tick(), 1)
        worker._per_step_ms = 5.0            # 40 / 5 = 8, потолок 10
        self.assertEqual(worker.steps_for_tick(), 8)
        worker._per_step_ms = 1.0            # 40 / 1 = 40 → потолок 10
        self.assertEqual(worker.steps_for_tick(), 10)

    def test_speed_command_sets_cap(self):
        worker = self.make_worker(FakeSim())
        worker.start()
        worker._per_step_ms = 1.0
        worker.set_speed(3)
        self.assertTrue(wait_until(lambda: worker.steps_for_tick() == 3))


if __name__ == "__main__":
    unittest.main()

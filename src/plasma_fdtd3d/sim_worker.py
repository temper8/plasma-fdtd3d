"""Рабочий поток вьювера: продвижение :class:`Simulation` и публикация кадров.

Модуль намеренно **не зависит** от Tkinter и matplotlib: общается с главным
потоком только через очереди. Главный поток (Tk) кладёт команды в ``cmd_q``
(методы ``set_running``/``request_step``/… ) и забирает готовые кадры методом
:meth:`SimWorker.poll`. Очередь кадров имеет размер 1 — если главный поток не
успевает, старый кадр вытесняется новым, поэтому задержка не накапливается.

Поток владеет ``Simulation``: он единственный, кто вызывает ``step``/``sync``
и ``frame``/``frame_magnitude``. CUDA-устройство привязывается к рабочему
потоку лениво (:func:`_bind_device`) — CuPy/numba хранят текущее устройство в
потоке. Для тестов без GPU достаточно «фейкового» sim без атрибута
``device_index``: тогда привязка пропускается, а CuPy не импортируется.
"""

import logging
import queue
import threading
import time
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger("plasma_fdtd3d")

# Бюджет физики на один батч (кадр): столько миллисекунд шагаем за раз, чтобы
# публиковать кадры чаще, чем «один кадр на все шаги».
STEP_BUDGET_MS = 40.0
# Значение по умолчанию для потолка «шагов на кадр» (слайдер скорости)
DEFAULT_SPEED_CAP = 5
# Пауза в простое: поток просыпается, чтобы принять команду, но не жжёт CPU
IDLE_WAIT_S = 0.005


@dataclass
class Frame:
    """Готовый кадр для главного потока.

    :param data: центральный срез ``(Nx, Ny)`` float32 на CPU, либо ``None``
        при ошибке (тогда заполнен :attr:`error`).
    :param component: отображаемая величина (``|E|``/``Ey``/``Ez``/``Ex``).
    :param step_index: текущий шаг расчёта.
    :param n_steps: полное число шагов конфига.
    :param physics_ms: время батча шагов, мс.
    :param per_step_ms: время одного шага (сглаженное), мс.
    :param error: текст ошибки рабочего потока или ``None``.
    """

    data: np.ndarray | None
    component: str
    step_index: int
    n_steps: int
    physics_ms: float
    per_step_ms: float
    error: str | None = None


def _bind_device(index):
    """Привязывает CUDA-устройство к текущему (рабочему) потоку."""
    import cupy as cp
    from numba_cuda_mlir import cuda

    cp.cuda.Device(int(index)).use()
    cuda.select_device(int(index))


class SimWorker:
    """Поток-производитель: шагает ``Simulation`` и публикует кадры.

    Публичный интерфейс — только команды (методы ``set_*``/``request_step``),
    :meth:`start`/:meth:`stop` и :meth:`poll`. Поля-метрики (``per_step_ms``,
    ``running``, ``sim``, ``component``) доступны только для чтения.
    """

    def __init__(self, sim=None, *, step_budget_ms=STEP_BUDGET_MS,
                 speed_cap=DEFAULT_SPEED_CAP, idle_wait_s=IDLE_WAIT_S):
        self._sim = sim
        self._cmd_q = queue.Queue()
        self._frame_q = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread = None
        self._running = False
        self._unlimited = False
        self._component = "|E|"
        self._speed_cap = max(1, int(speed_cap))
        self._pending_step = 0
        self._per_step_ms = 0.0
        self._dirty = False
        self._bound_index = None
        self.step_budget_ms = float(step_budget_ms)
        self.idle_wait_s = float(idle_wait_s)

    # --- жизненный цикл ----------------------------------------------------
    def start(self):
        """Запускает рабочий поток (идемпотентно)."""
        if self.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="pfdtd-live-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout=2.0):
        """Останавливает поток и дожидается его завершения."""
        self._running = False
        self._stop.set()
        self._cmd_q.put(("stop",))
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        self._thread = None

    def is_alive(self):
        return self._thread is not None and self._thread.is_alive()

    # --- команды из главного потока ---------------------------------------
    def set_sim(self, sim):
        """Подменяет расчёт (после смены конфига); метрики сбрасываются."""
        self._cmd_q.put(("sim", sim))

    def set_running(self, running):
        self._cmd_q.put(("run", bool(running)))

    def request_step(self):
        """Просит выполнить один батч шагов (на паузе)."""
        self._cmd_q.put(("step",))

    def set_speed(self, steps):
        """Потолок «шагов на кадр» (значение слайдера скорости)."""
        self._cmd_q.put(("speed", int(steps)))

    def set_component(self, name):
        self._cmd_q.put(("component", name))

    def set_unlimited(self, unlimited):
        self._cmd_q.put(("unlimited", bool(unlimited)))

    def set_angle(self, poloidal_deg):
        """Пересчитывает фазу пучка — обязательно в рабочем потоке."""
        self._cmd_q.put(("angle", float(poloidal_deg)))

    def poll(self):
        """Неблокирующе забирает последний готовый кадр (или ``None``)."""
        try:
            return self._frame_q.get_nowait()
        except queue.Empty:
            return None

    # --- метрики (только чтение) -------------------------------------------
    @property
    def sim(self):
        return self._sim

    @property
    def running(self):
        return self._running

    @property
    def component(self):
        return self._component

    @property
    def per_step_ms(self):
        return self._per_step_ms

    def steps_for_tick(self):
        """Шагов за батч: потолок слайдера, ограниченный бюджетом времени."""
        if self._per_step_ms <= 0.0:
            return 1          # первый батч — только замер времени шага
        budget = max(1, int(self.step_budget_ms / self._per_step_ms))
        return max(1, min(self._speed_cap, budget))

    # --- рабочий поток -----------------------------------------------------
    def _loop(self):
        while not self._stop.is_set():
            self._drain_commands()
            if self._stop.is_set():
                break
            if self._sim is None:
                self._idle()
                continue
            n = self._next_batch()
            if n <= 0 and not self._dirty:
                self._idle()
                continue
            try:
                frame = self._compute(n)
            except Exception as exc:  # noqa: BLE001 - не роняем поток
                self._fail(exc)
                continue
            self._publish(frame)

    def _drain_commands(self):
        while True:
            try:
                cmd = self._cmd_q.get_nowait()
            except queue.Empty:
                return
            kind = cmd[0]
            if kind == "run":
                self._running = bool(cmd[1])
                if not self._running:
                    self._pending_step = 0
            elif kind == "step":
                self._pending_step += 1
            elif kind == "speed":
                self._speed_cap = max(1, int(cmd[1]))
            elif kind == "component":
                self._component = cmd[1]
                self._dirty = True
            elif kind == "unlimited":
                self._unlimited = bool(cmd[1])
            elif kind == "angle":
                if self._sim is not None:
                    self._sim.set_source_angle(poloidal_deg=float(cmd[1]))
                self._dirty = True
            elif kind == "sim":
                self._sim = cmd[1]
                self._bound_index = None
                self._per_step_ms = 0.0
                self._pending_step = 0
                self._dirty = True
            elif kind == "stop":
                self._stop.set()
            else:  # pragma: no cover - защита от опечаток
                logger.warning("Неизвестная команда воркера: %r", cmd)

    def _next_batch(self):
        """Сколько шагов сделать сейчас (0 — нечего)."""
        if self._pending_step:
            self._pending_step = 0
            return self._bounded(self.steps_for_tick())
        if not self._running:
            return 0
        if not self._unlimited and self._sim.step_index >= self._sim.n_steps:
            self._running = False
            return 0
        return self._bounded(self.steps_for_tick())

    def _bounded(self, n):
        if self._unlimited:
            return n
        remaining = self._sim.n_steps - self._sim.step_index
        return min(n, max(0, remaining))

    def _compute(self, n):
        sim = self._sim
        self._dirty = False
        self._ensure_device()
        t0 = time.perf_counter()
        if n > 0:
            sim.step(n)
            sim.sync()
        physics_ms = (time.perf_counter() - t0) * 1000.0
        if n > 0:
            self._per_step_ms = physics_ms / n
        return Frame(
            data=self._slice(),
            component=self._component,
            step_index=sim.step_index,
            n_steps=sim.n_steps,
            physics_ms=physics_ms,
            per_step_ms=self._per_step_ms,
        )

    def _slice(self):
        if self._component == "|E|":
            return self._sim.frame_magnitude()
        return self._sim.frame(self._component)

    def _ensure_device(self):
        index = getattr(self._sim, "device_index", None)
        if index is None or index == self._bound_index:
            return
        _bind_device(index)
        self._bound_index = int(index)

    def _publish(self, frame):
        try:
            self._frame_q.put_nowait(frame)
        except queue.Full:
            try:
                self._frame_q.get_nowait()
            except queue.Empty:  # pragma: no cover - гонка маловероятна
                pass
            self._frame_q.put_nowait(frame)

    def _fail(self, exc):
        logger.exception("Ошибка в рабочем потоке вьювера")
        self._running = False
        self._pending_step = 0
        sim = self._sim
        self._publish(Frame(
            data=None,
            component=self._component,
            step_index=getattr(sim, "step_index", 0),
            n_steps=getattr(sim, "n_steps", 0),
            physics_ms=0.0,
            per_step_ms=self._per_step_ms,
            error=str(exc),
        ))

    def _idle(self):
        self._stop.wait(self.idle_wait_s)


__all__ = ["Frame", "SimWorker", "STEP_BUDGET_MS"]

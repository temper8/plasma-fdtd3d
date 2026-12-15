"""Пропускная способность SimWorker: главный поток против рабочего (ft2_2d).

Регрессивная проверка живой обвязки (v0.3.0, docs/history/live-threading): рабочий
поток не должен быть заметно медленнее прямого шага ``Simulation.step``.

Два замера воркера:
* опрос очереди с паузой (~60 fps, как ``after(10мс)`` в live.py) — норма;
* busy-poll (главный поток долбит пустую очередь без сна) — антипаттерн:
  из-за GIL рабочий поток недобирает процесс, per_step_ms вырастает на
  порядок. Скрипт это и демонстрирует числом.

Smoke: кадр с ``fr.error`` или ноль кадров за окно — скрипт падает с FAIL.

Запуск из корня репозитория:
.venv/Scripts/python.exe plasma_scratch/ft2_step_bench.py
"""
import logging
import statistics
import time

logging.basicConfig(level=logging.WARNING)

from plasma_fdtd3d import config
from plasma_fdtd3d.plasma import prepare
from plasma_fdtd3d.sim_worker import SimWorker
from plasma_fdtd3d.simulation import Simulation

ADDR = "ft2_2d/x_mode_2d_1024x1024x1"
N_DIRECT = 300
WINDOW_S = 5.0

cfg = config.load_config(ADDR)
cfg["time"]["n_steps"] = 10**9  # чтобы замеры не уперлись в конец прогона

# --- эталон: прямой шаг из главного потока ------------------------------
sim = Simulation(prepare(cfg), cfg)
for _ in range(30):
    sim.step()
sim.sync()
t0 = time.perf_counter()
for _ in range(N_DIRECT):
    sim.step()
sim.sync()
main_ms = (time.perf_counter() - t0) / N_DIRECT * 1e3
print(f"главный поток (step напрямую): {main_ms:.2f} мс/шаг")


def run_worker(poll_sleep_s: float) -> float:
    """Прогон ``WINDOW_S`` секунд; возвращает per_step_ms воркера (медиана).

    :param poll_sleep_s: пауза опроса очереди в главном потоке
        (0 — busy-poll, ~0.016 — как в live.py).
    """
    w = SimWorker(Simulation(prepare(cfg), cfg), speed_cap=10**9)
    w.start()
    w.set_running(True)
    per_steps: list[float] = []
    frames = 0
    deadline = time.perf_counter() + WINDOW_S
    while time.perf_counter() < deadline:
        fr = w.poll()
        if fr is not None:
            if fr.error:
                w.stop()
                raise SystemExit(f"FAIL: ошибка рабочего потока: {fr.error}")
            frames += 1
            per_steps.append(fr.per_step_ms)
        time.sleep(poll_sleep_s)
    w.set_running(False)
    w.stop()
    if not frames:
        raise SystemExit("FAIL: за окно не пришло ни одного кадра")
    return statistics.median(per_steps)


w60 = run_worker(0.016)
busy = run_worker(0.0)
print(f"SimWorker, опрос ~60 fps : {w60:.2f} мс/шаг ({w60 / main_ms:.2f} к эталону)")
print(f"SimWorker, busy-poll     : {busy:.2f} мс/шаг ({busy / main_ms:.2f}) — антипаттерн")

# Регрессия: при нормальном опросе воркер не медленнее эталона в 1.5 раза.
if w60 > 1.5 * main_ms:
    raise SystemExit(f"FAIL: воркер деградирует: {w60:.2f} > 1.5 x {main_ms:.2f} мс/шаг")
print("OK: деградации рабочего потока нет")

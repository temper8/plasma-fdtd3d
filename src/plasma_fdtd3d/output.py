"""Сохранение результатов расчёта: папка запуска, копия конфига, поля/кадры,
а также метрики вьювера ``pfdtd-live`` (``live.log``).
"""

import os
import shutil
import time
from datetime import datetime

import numpy as np

# Ротация ``live.log`` по размеру: не больше столько байт на файл…
LIVE_LOG_MAX_BYTES = 5 * 1024 * 1024
# …и не больше столько архивных копий (``live.log.1``, ``live.log.2``, …)
LIVE_LOG_BACKUP_COUNT = 3
# Прореживание строк: не чаще одной записи в столько секунд (кадры идут ~30–60/с)
LIVE_LOG_MIN_INTERVAL_S = 0.2


def make_run_dir(output_root):
    """Создаёт папку с таймштампом ``<output_root>/<YYYY-MM-DD_HH-MM-SS>``."""
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    run_dir = os.path.join(output_root, timestamp)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def copy_config(config_path, run_dir):
    """Копирует использованный конфиг в папку результатов (воспроизводимость)."""
    dst = os.path.join(run_dir, "config.toml")
    shutil.copyfile(config_path, dst)
    return dst


def save_fields(run_dir, fields, frames, meta, components):
    """Сохраняет выбранные компоненты полей, кадры и метаданные в ``fields.npz``.

    :param components: список имён компонент (например, ``["Ey", "Bz"]``).
                       Пустой список — поля не сохраняются.
    :param frames: словарь ``{компонента: массив (n, Nx, Ny)}`` или ``None``.
                   Каждая компонента пишется под ключом ``frames_<имя>``, а
                   порядок перечислен в мете ``frame_components``.
    :param meta: словарь скалярных метаданных (``Nx``, ``dx``, ...).
    """
    unknown = [c for c in components if c not in fields]
    if unknown:
        raise ValueError(f"Неизвестные компоненты для сохранения: {unknown}")

    payload = {name: fields[name] for name in components}
    payload.update(meta)
    if frames is not None:
        saved = {name: arr for name, arr in frames.items() if arr is not None}
        for name, arr in saved.items():
            payload[f"frames_{name}"] = arr
        payload["frame_components"] = list(saved)

    path = os.path.join(run_dir, "fields.npz")
    np.savez_compressed(path, **payload)
    return path


class LiveMetricsWriter:
    """Пишет метрики вьювера в CSV-файл (``live.log``) с ротацией по размеру.

    Одна строка на кадр (с прореживанием по времени). Файл — обычный CSV с
    шапкой; при переполнении сдвигается в ``<path>.1``, ``<path>.2``, … (не
    больше :data:`LIVE_LOG_BACKUP_COUNT` копий). Ошибки ввода-вывода не
    поднимаются наружу: они оседают в :attr:`error`, а вьювер продолжает
    работать без метрик.

    :param path: путь к файлу метрик (например, ``output/live.log``).
    :param max_bytes: порог ротации, байт.
    :param backup_count: сколько архивных копий хранить (0 — без копий).
    :param min_interval_s: минимальный интервал между строками, с (0 — писать
        каждый кадр).
    """

    COLUMNS = ("time", "config", "step", "n_steps", "fps", "physics_ms",
               "per_step_ms", "render_ms", "component", "angle_deg")
    HEADER = ",".join(COLUMNS)

    def __init__(self, path, *, max_bytes=LIVE_LOG_MAX_BYTES,
                 backup_count=LIVE_LOG_BACKUP_COUNT,
                 min_interval_s=LIVE_LOG_MIN_INTERVAL_S):
        self.path = path
        self.max_bytes = int(max_bytes)
        self.backup_count = max(0, int(backup_count))
        self.min_interval_s = float(min_interval_s)
        self.error = None
        self._fh = None
        self._size = 0
        self._last = None
        self._open()

    # --- запись ------------------------------------------------------------
    def log(self, *, config="", step=0, n_steps=0, fps=0.0, physics_ms=0.0,
            per_step_ms=0.0, render_ms=0.0, component="", angle_deg=0.0,
            time_str=None):
        """Добавляет строку метрик (не чаще ``min_interval_s``)."""
        if self._fh is None:
            return
        now = time.monotonic()
        if self._last is not None and now - self._last < self.min_interval_s:
            return
        self._last = now
        values = {
            "time": time_str if time_str is not None
            else datetime.now().isoformat(timespec="seconds"),
            "config": config, "step": step, "n_steps": n_steps, "fps": fps,
            "physics_ms": physics_ms, "per_step_ms": per_step_ms,
            "render_ms": render_ms, "component": component,
            "angle_deg": angle_deg,
        }
        row = ",".join(self._fmt(values[name]) for name in self.COLUMNS)
        try:
            self._write_line(row)
        except OSError as exc:  # диск/права — метрики просто отключаем
            self.error = exc
            self._fh = None

    def close(self):
        """Закрывает файл (идемпотентно)."""
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    # --- внутреннее --------------------------------------------------------
    @staticmethod
    def _fmt(value):
        return f"{value:.4f}" if isinstance(value, float) else str(value)

    def _open(self):
        try:
            directory = os.path.dirname(self.path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            self._fh = open(self.path, "a", encoding="utf-8")
            self._size = os.path.getsize(self.path)
            if self._size == 0:
                self._write_line(self.HEADER)
        except OSError as exc:
            self.error = exc
            self._fh = None

    def _write_line(self, line):
        data = line + "\n"
        nbytes = len(data.encode("utf-8"))
        if self._size > 0 and self._size + nbytes > self.max_bytes:
            self._rotate()
        self._fh.write(data)
        self._fh.flush()
        self._size += nbytes

    def _rotate(self):
        self._fh.close()
        self._fh = None
        if self.backup_count == 0:
            self._fh = open(self.path, "w", encoding="utf-8")
            self._size = 0
            self._write_line(self.HEADER)
            return
        # Сдвигаем live.log.(n) → live.log.(n+1), самый старый затирается
        for i in range(self.backup_count - 1, 0, -1):
            src, dst = f"{self.path}.{i}", f"{self.path}.{i + 1}"
            if os.path.exists(src):
                os.replace(src, dst)
        if os.path.exists(self.path):
            os.replace(self.path, f"{self.path}.1")
        self._open()

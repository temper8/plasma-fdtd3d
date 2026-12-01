"""Сохранение результатов расчёта: папка запуска, копия конфига, поля/кадры."""

import os
import shutil
from datetime import datetime

import numpy as np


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
    :param frames: массив кадров ``(n, Nx, Ny)`` или ``None``.
    :param meta: словарь скалярных метаданных (``Nx``, ``dx``, ...).
    """
    unknown = [c for c in components if c not in fields]
    if unknown:
        raise ValueError(f"Неизвестные компоненты для сохранения: {unknown}")

    payload = {name: fields[name] for name in components}
    payload.update(meta)
    if frames is not None:
        payload["frames"] = frames

    path = os.path.join(run_dir, "fields.npz")
    np.savez_compressed(path, **payload)
    return path

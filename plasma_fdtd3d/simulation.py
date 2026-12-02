"""Запуск 3D FDTD на GPU: аллокация полей и временной цикл.

Модуль не занимается визуализацией — он возвращает поля и кадры вызывающей
стороне (см. ``__main__``).
"""

import logging
import math
import time
from dataclasses import dataclass

import cupy as cp
import numpy as np

from .kernels import get_kernels
from .plasma import SimParams

logger = logging.getLogger(__name__)


def _select_device(cfg):
    """Делает текущим CUDA-устройство из ``[compute].device``.

    Ключ необязателен (по умолчанию 0) и нужен только для программного запуска:
    в CLI устройство задаётся флагом ``--gpu``, который этот ключ перекрывает.
    Возвращает индекс устройства; при выходе за диапазон доступных — ``ValueError``.
    """
    index = int(cfg.get("compute", {}).get("device", 0))
    n_devices = cp.cuda.runtime.getDeviceCount()
    if not 0 <= index < n_devices:
        raise ValueError(
            f"CUDA-устройство {index} недоступно: найдено устройств — {n_devices}")
    cp.cuda.Device(index).use()
    return index


def _gpu_name(index):
    """Имя CUDA-устройства, на котором идёт расчёт."""
    return cp.cuda.runtime.getDeviceProperties(index)["name"].decode()


@dataclass
class SimResult:
    """Результат расчёта: финальные поля, кадры и метрики производительности."""

    params: SimParams
    fields: dict        # имя компоненты -> numpy-массив (Nx, Ny, Nz)
    frames: np.ndarray  # (n_frames, Nx, Ny) — центральные срезы Ey, либо None
    elapsed: float
    mcells_per_sec: float


def run(params, cfg):
    """Выполняет расчёт на GPU и возвращает :class:`SimResult`.

    :param params: подготовленные параметры (:func:`plasma.prepare`).
    :param cfg: словарь конфигурации (нужны секции ``source`` и ``output``).
    """
    Nx, Ny, Nz = params.Nx, params.Ny, params.Nz
    n_steps = params.n_steps
    S = params.S
    threads_per_block = params.threads_per_block
    frame_every = cfg["output"]["frame_every"]
    source = cfg["source"]

    device_index = _select_device(cfg)
    kernels = get_kernels(device_index)

    logger.info("GPU: %s (устройство %d)", _gpu_name(device_index), device_index)

    # Быстрые потоки идут вдоль непрерывной оси Z, поэтому размеры блока CUDA
    # переставляются: (bx, by, bz) = (Nz, Ny, Nx) ячеек, а сетка — наоборот.
    block = (threads_per_block[2], threads_per_block[1], threads_per_block[0])
    blocks_per_grid = (
        math.ceil(Nz / block[0]),
        math.ceil(Ny / block[1]),
        math.ceil(Nx / block[2]),
    )

    def zeros():
        return cp.zeros((Nx, Ny, Nz), dtype=cp.float32)

    # --- Загрузка всех массивов в VRAM GPU в FP32 ---
    Ex, Ey, Ez = zeros(), zeros(), zeros()
    Bx, By, Bz = zeros(), zeros(), zeros()
    Jx, Jy, Jz = zeros(), zeros(), zeros()

    wp2_eff = cp.asarray(params.wp2_eff, dtype=cp.float32)
    Ox, Oy = zeros(), zeros()
    Oz = cp.asarray(params.Oz, dtype=cp.float32)
    alpha = cp.asarray(params.alpha, dtype=cp.float32)
    inv_1_O2 = cp.asarray(params.inv_1_O2, dtype=cp.float32)
    damping_mask = cp.asarray(params.damping_mask, dtype=cp.float32)
    src_profile = cp.asarray(params.src_profile, dtype=cp.float32)

    # Прогрев: компиляция модуля ядер (NVRTC) и первый запуск
    logger.debug("Прогрев компиляции ядер")
    px, py, pz = params.periodic
    kernels.update_B(blocks_per_grid, block,
                     Ex, Ey, Ez, Bx, By, Bz, S, Nx, Ny, Nz, px, py, pz)
    cp.cuda.Stream.null.synchronize()

    # --- Основной цикл по времени ---
    frames = []  # центральные срезы Ey для анимации
    logger.debug("Старт временного цикла: %d шагов", n_steps)
    t0 = time.perf_counter()
    for step in range(n_steps):
        # Плавное включение источника (ramp-up)
        ramp = min(1.0, step / source["ramp_steps"])
        amp = np.float32(source["amplitude"] * ramp * math.sin(params.omega0 * step * params.dt))

        kernels.update_B(blocks_per_grid, block,
                         Ex, Ey, Ez, Bx, By, Bz, S, Nx, Ny, Nz, px, py, pz)
        kernels.update_EJ(blocks_per_grid, block,
                          Ex, Ey, Ez, Bx, By, Bz, Jx, Jy, Jz,
                          wp2_eff, Ox, Oy, Oz, alpha, inv_1_O2,
                          S, Nx, Ny, Nz, px, py, pz)
        kernels.apply_damping_and_source(
            blocks_per_grid, block,
            Ex, Ey, Ez, Bx, By, Bz,
            damping_mask, src_profile, params.src_x, amp,
            Nx, Ny, Nz)

        # Сохраняем центральный срез для анимации
        if step % frame_every == 0:
            frames.append(cp.asnumpy(Ey[:, :, Nz // 2]))

    cp.cuda.Stream.null.synchronize()
    logger.debug("Временной цикл завершён")
    elapsed = time.perf_counter() - t0
    mcells_per_sec = (Nx * Ny * Nz * n_steps) / elapsed / 1e6

    fields = {
        "Ex": cp.asnumpy(Ex),
        "Ey": cp.asnumpy(Ey),
        "Ez": cp.asnumpy(Ez),
        "Bx": cp.asnumpy(Bx),
        "By": cp.asnumpy(By),
        "Bz": cp.asnumpy(Bz),
        "Jx": cp.asnumpy(Jx),
        "Jy": cp.asnumpy(Jy),
        "Jz": cp.asnumpy(Jz),
    }
    frames_arr = np.stack(frames) if frames else None

    return SimResult(
        params=params,
        fields=fields,
        frames=frames_arr,
        elapsed=elapsed,
        mcells_per_sec=mcells_per_sec,
    )

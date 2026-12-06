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
from numba_cuda_mlir import cuda

from .config import plot_components
from .kernels import (
    apply_damping_and_source_kernel,
    update_B_kernel,
    update_EJ_kernel,
)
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
    cp.cuda.Device(index).use()   # аллокации cupy
    cuda.select_device(index)     # ядра numba-cuda-mlir
    return index


def _gpu_name(index):
    """Имя CUDA-устройства, на котором идёт расчёт."""
    return cp.cuda.runtime.getDeviceProperties(index)["name"].decode()


@dataclass
class SimResult:
    """Результат расчёта: финальные поля, кадры и метрики производительности."""

    params: SimParams
    fields: dict        # имя компоненты -> numpy-массив (Nx, Ny, Nz)
    frames: dict        # имя компоненты -> (n_frames, Nx, Ny), либо None
    elapsed: float
    mcells_per_sec: float
    plot_components: tuple = ("Ey",)  # компоненты кадров и финальных графиков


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
    plot_comps = plot_components(cfg)
    source = cfg["source"]

    device_index = _select_device(cfg)
    logger.info("GPU: %s (устройство %d)", _gpu_name(device_index), device_index)

    # Оси переставляются так, чтобы быстрый поток (x) шёл вдоль непрерывной Z
    blocks_per_grid = (
        math.ceil(Nz / threads_per_block[0]),
        math.ceil(Ny / threads_per_block[1]),
        math.ceil(Nx / threads_per_block[2]),
    )

    def zeros():
        return cp.zeros((Nx, Ny, Nz), dtype=cp.float32)

    # --- Загрузка всех массивов в VRAM GPU в FP32 ---
    Ex, Ey, Ez = zeros(), zeros(), zeros()
    Bx, By, Bz = zeros(), zeros(), zeros()
    Jx, Jy, Jz = zeros(), zeros(), zeros()

    # Кадры и финальные графики берутся с выбранных компонент: для X-моды
    # это Ey, для O-моды — Ez (иначе срезы остались бы нулевыми). Список
    # компонент валидирован в config.plot_components — здесь только ссылки.
    device_fields = {"Ex": Ex, "Ey": Ey, "Ez": Ez, "Bx": Bx, "By": By,
                     "Bz": Bz, "Jx": Jx, "Jy": Jy, "Jz": Jz}
    frame_fields = {name: device_fields[name] for name in plot_comps}

    wp2_eff = cp.asarray(params.wp2_eff, dtype=cp.float32)
    Ox, Oy = zeros(), zeros()
    Oz = cp.asarray(params.Oz, dtype=cp.float32)
    alpha = cp.asarray(params.alpha, dtype=cp.float32)
    inv_1_O2 = cp.asarray(params.inv_1_O2, dtype=cp.float32)
    damping_mask = cp.asarray(params.damping_mask, dtype=cp.float32)
    src_cos = cp.asarray(params.src_cos, dtype=cp.float32)
    src_sin = cp.asarray(params.src_sin, dtype=cp.float32)

    # Прогрев JIT-компиляции
    logger.debug("Прогрев JIT-компиляции")
    px, py, pz = params.periodic
    update_B_kernel[blocks_per_grid, threads_per_block](
        Ex, Ey, Ez, Bx, By, Bz, np.float32(S), Nx, Ny, Nz, px, py, pz
    )
    cuda.synchronize()

    # --- Основной цикл по времени ---
    frames = {name: [] for name in plot_comps}  # центральные срезы для анимации
    logger.debug("Старт временного цикла: %d шагов", n_steps)
    t0 = time.perf_counter()
    for step in range(n_steps):
        # Плавное включение источника (ramp-up). Временная и поперечная фазы
        # пучка идут в ядро раздельно: sin(ωt + φ) = sin(ωt)·cos φ + cos(ωt)·sin φ.
        ramp = min(1.0, step / source["ramp_steps"])
        phase = params.omega0 * step * params.dt
        # Амплитуды компонент: A_ey — X-мода (Ey), A_ez — O-мода (Ez).
        # Разность фаз ψz = phase_ez_deg между Ez и Ey задаёт поляризацию:
        # при ψz = ±90° и A_ey = A_ez источник круговой.
        a_ey = source["amplitude_ey"]
        a_ez = source.get("amplitude_ez", 0.0)
        psi_z = math.radians(source.get("phase_ez_deg", 0.0))
        amp_s_y = np.float32(a_ey * ramp * math.sin(phase))
        amp_c_y = np.float32(a_ey * ramp * math.cos(phase))
        amp_s_z = np.float32(a_ez * ramp * math.sin(phase + psi_z))
        amp_c_z = np.float32(a_ez * ramp * math.cos(phase + psi_z))

        update_B_kernel[blocks_per_grid, threads_per_block](
            Ex, Ey, Ez, Bx, By, Bz, np.float32(S), Nx, Ny, Nz, px, py, pz
        )
        update_EJ_kernel[blocks_per_grid, threads_per_block](
            Ex, Ey, Ez, Bx, By, Bz, Jx, Jy, Jz,
            wp2_eff, Ox, Oy, Oz, alpha, inv_1_O2,
            np.float32(S), Nx, Ny, Nz, px, py, pz
        )
        apply_damping_and_source_kernel[blocks_per_grid, threads_per_block](
            Ex, Ey, Ez, Bx, By, Bz,
            damping_mask, src_cos, src_sin, params.src_x,
            amp_s_y, amp_c_y, amp_s_z, amp_c_z,
            Nx, Ny, Nz
        )

        # Сохраняем центральный срез каждой выбранной компоненты для анимации
        if step % frame_every == 0:
            for name, field in frame_fields.items():
                frames[name].append(cp.asnumpy(field[:, :, Nz // 2]))

    cuda.synchronize()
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
    frames_arr = {name: (np.stack(chunks) if chunks else None)
                  for name, chunks in frames.items()}

    return SimResult(
        params=params,
        fields=fields,
        frames=frames_arr,
        elapsed=elapsed,
        mcells_per_sec=mcells_per_sec,
        plot_components=tuple(plot_comps),
    )

"""Измерительная обвязка поверх решателя plasma_fdtd3d (без правок в репозитории).

Использует те же ядра и те же коэффициенты, что и ``simulation.run``, но:
  * даёт свой огибающий множитель источника (CW с ramp или короткий импульс);
  * пишет временной ряд выбранной компоненты по заданной линии (для Гёрцеля);
  * не пишет ни файлов, ни кадров.

Запуск из корня репозитория: ``uv run python plasma_scratch/bench.py`` (или
любого `e*.py`) внутри venv проекта. Результаты (`.json`, `.npz`) пишутся рядом
со скриптом и в git не попадают.
"""

import copy
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import cupy as cp
import numpy as np
from numba_cuda_mlir import cuda

from plasma_fdtd3d.config import load_config
from plasma_fdtd3d.kernels import (
    apply_damping_and_source_kernel,
    update_B_kernel,
    update_EJ_kernel,
)
from plasma_fdtd3d.plasma import C, prepare


def cfg_of(base="x_mode_2d_900x1600x1", **sections):
    """Копия конфига с точечной правкой секций: cfg_of(grid=dict(Nx=400))."""
    cfg = copy.deepcopy(load_config(base))
    for name, patch in sections.items():
        cfg.setdefault(name, {}).update(patch)
    return cfg


def damping_mask(params, pw_x, damp, shape="quad", damp_y=None, pw_y=None,
                 Ny=None):
    """Своя маска затухания (тот же принцип, другой профиль).

    shape: quad (нынешний), lin, cubic, quartic, geo (равноотстоящие множители),
    exp (экспоненциальный рост проводимости).
    """
    Nx, Ny_, Nz = params.Nx, params.Ny, params.Nz
    Ny = Ny or Ny_
    pw_y = pw_x if pw_y is None else pw_y
    damp_y = damp if damp_y is None else damp_y

    def layer(N, pw, d):
        if pw <= 0:
            return np.ones(N)
        dist = np.minimum(np.arange(N), N - 1 - np.arange(N))
        u = np.where(dist < pw, (pw - dist) / pw, 0.0)  # 0 на входе, 1 на стенке
        if shape == "quad":
            f = u ** 2
        elif shape == "lin":
            f = u
        elif shape == "cubic":
            f = u ** 3
        elif shape == "quartic":
            f = u ** 4
        elif shape == "exp":
            f = np.where(u > 0, (np.exp(6 * u) - 1) / (np.exp(6) - 1), 0.0)
        else:
            raise ValueError(shape)
        return 1.0 - d * f

    mask = np.ones((Nx, Ny, Nz))
    mask *= layer(Nx, pw_x, damp).reshape(Nx, 1, 1)
    mask *= layer(Ny, pw_y, damp_y).reshape(1, Ny, 1)
    return mask


def mask_1d(params, pwL, dL, pwR, dR, shape="quad"):
    """Асимметричная маска по x: слева слой pwL с dL, справа pwR с dR, y — без слоёв.

    Нужен, чтобы при замере отражения от правого слоя левый был «идеальным»
    и его эхо не попало в окно датчика.
    """
    Nx, Ny, Nz = params.Nx, params.Ny, params.Nz

    def side(pw, d, which):
        dist = np.minimum(np.arange(Nx), Nx - 1 - np.arange(Nx))
        u = np.where(dist < pw, (pw - dist) / pw, 0.0)
        if shape == "quad":
            f = u ** 2
        elif shape == "lin":
            f = u
        elif shape == "cubic":
            f = u ** 3
        elif shape == "quartic":
            f = u ** 4
        elif shape == "exp":
            f = np.where(u > 0, (np.exp(6 * u) - 1) / (np.exp(6) - 1), 0.0)
        else:
            raise ValueError(shape)
        sel = (np.arange(Nx) < pw) if which == "L" else (np.arange(Nx) >= Nx - pw)
        return 1.0 - d * np.where(sel, f, 0.0)

    m = side(pwL, dL, "L") * side(pwR, dR, "R")
    return m.reshape(Nx, 1, 1) * np.ones((1, Ny, Nz))


def run_loop(params, cfg, *, n_steps=None, mode="cw", pulse_cycles=6.0,
             probe_line=("Ey", None), block=(1, 64, 4), amp_scale=1.0):
    """Временной цикл, повторяющий ``simulation.run``.

    ``mode="cw"`` — штатный источник с ``ramp_steps``;
    ``mode="pulse"`` — окно Ханна длительностью ``pulse_cycles`` периодов, дальше
    источник выключен.

    ``probe_line = (компонента, j)``, ``probe_line[1] is None`` — середина по y.
    Возвращает (series[n_steps, Nx], params).
    """
    Nx, Ny, Nz = params.Nx, params.Ny, params.Nz
    n_steps = params.n_steps if n_steps is None else n_steps
    S, dt, omega0 = params.S, params.dt, params.omega0
    px, py, pz = params.periodic
    source = cfg["source"]

    tpb = tuple(block)
    grid = (math.ceil(Nz / tpb[0]), math.ceil(Ny / tpb[1]), math.ceil(Nx / tpb[2]))

    def zeros():
        return cp.zeros((Nx, Ny, Nz), dtype=cp.float32)

    Ex, Ey, Ez = zeros(), zeros(), zeros()
    Bx, By, Bz = zeros(), zeros(), zeros()
    Jx, Jy, Jz = zeros(), zeros(), zeros()

    wp2_eff = cp.asarray(params.wp2_eff, dtype=cp.float32)
    Ox, Oy = zeros(), zeros()
    Oz = cp.asarray(params.Oz, dtype=cp.float32)
    alpha = cp.asarray(params.alpha, dtype=cp.float32)
    inv_1_O2 = cp.asarray(params.inv_1_O2, dtype=cp.float32)
    damping_mask = cp.asarray(params.damping_mask, dtype=cp.float32)
    src_cos = cp.asarray(params.src_cos, dtype=cp.float32)
    src_sin = cp.asarray(params.src_sin, dtype=cp.float32)

    update_B_kernel[grid, tpb](Ex, Ey, Ez, Bx, By, Bz, np.float32(S),
                               Nx, Ny, Nz, px, py, pz)
    cuda.synchronize()

    comp, jy = probe_line if probe_line else (None, None)
    if jy is None:
        jy = Ny // 2
    series = np.zeros((n_steps, Nx), dtype=np.float64)
    probe = {"Ey": Ey, "Ez": Ez, "Ex": Ex, "Bz": Bz}.get(comp)

    period_steps = 1.0 / (cfg["physics"]["freq"] * dt)
    n_pulse = int(pulse_cycles * period_steps)

    a_ey = source["amplitude_ey"] * amp_scale
    a_ez = source.get("amplitude_ez", 0.0) * amp_scale
    psi_z = math.radians(source.get("phase_ez_deg", 0.0))

    for step in range(n_steps):
        phase = omega0 * step * dt
        if mode == "cw":
            env = min(1.0, step / source["ramp_steps"])
        else:
            env = 0.0 if step >= n_pulse else 0.5 * (1.0 - math.cos(2 * math.pi * step / n_pulse))
        amp_s_y = np.float32(a_ey * env * math.sin(phase))
        amp_c_y = np.float32(a_ey * env * math.cos(phase))
        amp_s_z = np.float32(a_ez * env * math.sin(phase + psi_z))
        amp_c_z = np.float32(a_ez * env * math.cos(phase + psi_z))

        update_B_kernel[grid, tpb](Ex, Ey, Ez, Bx, By, Bz, np.float32(S),
                                   Nx, Ny, Nz, px, py, pz)
        update_EJ_kernel[grid, tpb](Ex, Ey, Ez, Bx, By, Bz, Jx, Jy, Jz,
                                    wp2_eff, Ox, Oy, Oz, alpha, inv_1_O2,
                                    np.float32(S), Nx, Ny, Nz, px, py, pz)
        apply_damping_and_source_kernel[grid, tpb](
            Ex, Ey, Ez, Bx, By, Bz, damping_mask, src_cos, src_sin, params.src_x,
            amp_s_y, amp_c_y, amp_s_z, amp_c_z, Nx, Ny, Nz)

        if probe is not None:
            series[step] = cp.asnumpy(probe[:, jy, 0])

    cuda.synchronize()
    fields = {"Ey": cp.asnumpy(Ey), "Ez": cp.asnumpy(Ez)}
    return series, fields, params


def goerzel(series, dt, freq, t0=0, t1=None):
    """Комплексная амплитуда cos(2*pi*f*t) по временному ряду (метод Гёрцеля).

    series — (n_steps, N) или (n_steps,). Возвращает комплексную амплитуду A
    такую, что сигнал ~ Re[A e^{-i w t}] (модуль — амплитуда).
    """
    s = np.asarray(series, dtype=np.float64)
    t1 = len(s) if t1 is None else t1
    s = s[t0:t1]
    n = s.shape[0]
    t = (np.arange(t0, t1) * dt)
    w = 2 * math.pi * freq
    # cos- и sin-проекции
    c = np.cos(w * t)
    sn = np.sin(w * t)
    ac = 2.0 / n * (s.T @ c)
    as_ = 2.0 / n * (s.T @ sn)
    return ac + 1j * as_


def spectrum(series, dt, freqs, t0=0, t1=None):
    """Модуль амплитуды по Гёрцелю для набора частот (последняя ось — точка)."""
    out = np.empty((len(freqs),) + np.asarray(series)[t0:t1][0].shape)
    for m, f in enumerate(freqs):
        out[m] = np.abs(goerzel(series, dt, f, t0, t1))
    return out

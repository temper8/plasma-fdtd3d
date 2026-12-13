"""Проверка прогонов связки ft2_2d: NaN, положение отсечки, проход X-моды.

Для каждого прогона связки ищет самую свежую папку в ``output/`` (совпадение
``[meta].name`` у копии конфига прогона), затем разбирает конечный кадр поля:

* все компоненты конечны (нет NaN/Inf);
* O-35: срез ``fpe(x) = f`` вдоль оси пучка — ожидаем x ~ 4 см (rho ~ 0.5);
* X-60: срез ``fce(x) = f`` (ЭЦ-резонанс) — ожидаем x ~ 6.5 см (внешний бокс);
* амплитуды до/за точкой поворота (отношение RMS по полосе +/-2 ячейки вокруг y=0).

Запуск из корня репозитория: .venv/Scripts/python.exe plasma_scratch/ft2_check.py
"""
import glob
import os
import tomllib

import numpy as np

from plasma_fdtd3d import config
from plasma_fdtd3d.plasma import prepare

E0, M, Q = 8.8541878128e-12, 9.1093837015e-31, 1.602176634e-19

RUNS = {
    "x_mode_60": "ft2_2d/x_mode_2d_1024x1024x1",
    "o_mode_60": "ft2_2d/o_mode_2d_1024x1024x1",
    "o_mode_35": "ft2_2d/o_mode_35ghz_2d_1024x1024x1",
    "x_mode_60_in": "ft2_2d/x_mode_2d_1024x1024x1_inboard",
}
COMPONENT = {"x_mode_60": "Ey", "o_mode_60": "Ez",
             "o_mode_35": "Ez", "x_mode_60_in": "Ey"}


def fpe_hz(ne):
    return np.sqrt(ne * Q**2 / (E0 * M)) / (2 * np.pi)


def fce_hz(B):
    return Q * B / (2 * np.pi * M)


def find_run_dir(addr):
    """Самая свежая папка прогона в output/ с тем же [meta].name, что у addr."""
    want = config.load_config(addr)["meta"]["name"]
    best, best_time = None, -1.0
    for cfg_path in glob.glob("output/*/config.toml"):
        try:
            with open(cfg_path, "rb") as fh:
                name = tomllib.load(fh).get("meta", {}).get("name")
        except (OSError, tomllib.TOMLDecodeError):
            continue
        if name != want:
            continue
        d = os.path.dirname(cfg_path)
        t = os.path.getmtime(d)
        if t > best_time:
            best, best_time = d, t
    return best


for label, addr in RUNS.items():
    d = find_run_dir(addr)
    if d is None:
        print(f"=== {label}: прогон {addr} в output/ не найден — пропуск")
        continue
    cfg = config.load_config(addr)
    physics = config.resolve_physics(cfg)
    params = prepare(cfg)
    z = np.load(os.path.join(d, "fields.npz"))
    key = COMPONENT[label]
    E = z[key]
    print(f"\n=== {label}: {d}")
    print(f"  {key}: finite={np.isfinite(E).all()}, max|E|={np.abs(E).max():.4g}")
    for comp in ("Ex", "Ey", "Ez", "Bx", "By", "Bz"):
        if not np.isfinite(z[comp]).all():
            print(f"  !!! NaN/Inf в {comp}")
    Ny, Nx = params.Ny, params.Nx
    ne = params.ne[:, Ny // 2, params.Nz // 2]
    x_cm = np.arange(Nx) * params.dx * 1e2
    B0x = physics["b0"] / (1.0 + physics["b0_grad"] * np.arange(Nx) * params.dx)
    f = params.freq
    fp, fc = fpe_hz(ne), fce_hz(B0x)
    for name, arr in (("O-cutoff (fpe=f)", fp), ("fce=f", fc)):
        idx = np.where(np.diff(np.sign(arr - f)) != 0)[0]
        if len(idx):
            i = int(idx[0])
            print(f"  {name} по оси пучка: x ~ {x_cm[i]:.2f} см")
        else:
            print(f"  {name} по оси пучка: нет")
    band = np.abs(E[:, Ny // 2 - 2: Ny // 2 + 3])
    q = Nx // 4
    print(f"  RMS |{key}|: x<25% {band[:q].mean():.3g}, "
          f"x>75% {band[3 * q:].mean():.3g}")

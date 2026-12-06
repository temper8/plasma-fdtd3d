"""E4: барьер X-моды — WKB и точное 1D-решение (матрица передач).

Скалярное уравнение d2Ey/dx2 + k0^2 n_X^2(x) Ey = 0 на тех же профилях ne(x),
B0(x), что и в решателе, со столкновительной мнимой частью (omega -> omega +
i*nu/2). Эталон для сравнения с FDTD: амплитудное прохождение |t| на f0 и K =
k0*int sqrt(-n^2) dx (в конвенции TODO амплитуда ~ e^-K).
"""

import sys
import numpy as np

import os

HERE = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, os.path.dirname(HERE))
from plasma_fdtd3d.config import load_config
from plasma_fdtd3d.plasma import C, E_CHARGE, EPS0, M_E


def cold_x(f, x, cfg, nu=None):
    """n_X^2(x), S, L, R с феноменологическими столкновениями."""
    ph = cfg["physics"]
    nu = ph["nu"] if nu is None else nu
    w = 2 * np.pi * (f + 1j * nu / 2.0)
    ne = np.maximum(0.0, (x - ph["density_x_start"]) * ph["density_gradient"])
    wp2 = ne * E_CHARGE**2 / (EPS0 * M_E)
    wce = ph["b0"] / (1.0 + ph["b0_grad"] * x) * E_CHARGE / M_E
    den = w**2 - wce**2
    S = 1 - wp2 / den
    D = wce * wp2 / (w * den)
    R, L = S + D, S - D
    return R * L / S, S, L, R, ne, wce


def box(cfg):
    ph = cfg["physics"]
    lam = C / ph["freq"]
    dx = lam / ph["cells_per_wavelength"]
    return cfg["grid"]["Nx"] * dx, dx


def wkb(cfg, f, npts=2000001):
    Lx, _ = box(cfg)
    x = np.linspace(0, Lx, npts)
    n2, S, L, R, ne, wce = cold_x(f, x, cfg)
    k0 = 2 * np.pi * f / C
    forb = np.real(n2) < 0
    total, zones, i = 0.0, [], 0
    while i < len(x):
        if forb[i]:
            j = i
            while j + 1 < len(x) and forb[j + 1]:
                j += 1
            seg = slice(i, j + 1)
            kz = np.trapezoid(k0 * np.sqrt(np.maximum(0.0, -np.real(n2[seg]))), x[seg])
            zones.append((x[i], x[j], kz))
            total += kz
            i = j + 1
        else:
            i += 1
    return total, zones


def transfer(cfg, f, nu=None, npts=200001):
    """Точная (по шагу сетки) матрица передач слоистой среды.

    Вектор (a, b) — амплитуды бегущих волн a*e^{+ikx} + b*e^{-ikx}.
    Слева вакуум (a=1, b=0), справа только прошедшая волна.
    """
    Lx, _ = box(cfg)
    x = np.linspace(0, Lx, npts)
    d = x[1] - x[0]
    n2, _, _, _, _, _ = cold_x(f, x, cfg, nu=nu)
    k = (2 * np.pi * f / C) * np.sqrt(n2 + 0j)
    n = k / (2 * np.pi * f / C)

    m00 = m01 = m10 = m11 = 1.0 + 0j
    for i in range(len(x) - 1):
        di = k[i] * d
        ep, em = np.exp(1j * di), np.exp(-1j * di)
        # Propagation через слой i
        a00, a01, a10, a11 = m00 * ep, m01 * em, m10 * ep, m11 * em
        # согласование на границе i -> i+1
        s = 0.5 * (1.0 + n[i] / n[i + 1])
        u = 0.5 * (1.0 - n[i] / n[i + 1])
        m00, m01, m10, m11 = (s * a00 + u * a01, s * a01 + u * a00,
                              s * a10 + u * a11, s * a11 + u * a10)
    t, r = m00, m10
    return dict(t=t, r=r, amp=float(abs(t)), refl=float(abs(r)),
                Tpow=float(abs(t)**2 * float(np.real(n[-1]))))


if __name__ == "__main__":
    for label, grad in [("текущий (0.5e21)", 0.5e21), ("прежний (0.2e21)", 0.2e21)]:
        cfg = load_config("x_mode_2d_900x1600x1")
        cfg = {**cfg, "physics": {**cfg["physics"], "density_gradient": grad}}
        f0 = cfg["physics"]["freq"]
        K, zones = wkb(cfg, f0)
        print(f"\n=== {label}, f0 = {f0/1e9:.0f} ГГц ===")
        for (a, b, kz) in zones:
            print(f"  зона {a*100:.2f}…{b*100:.2f} см: K={kz:.2f}, e^-K={np.exp(-kz):.2e}")
        print(f"  суммарно K={K:.2f} -> e^-K={np.exp(-K):.2e}")
        for nu in (cfg["physics"]["nu"], 1e6, 1e7, 3e7, 1e8):
            tr = transfer(cfg, f0, nu=nu)
            print(f"  точное 1D (nu={nu:.0e}): |t|={tr['amp']:.3e} |r|={tr['refl']:.6f} "
                  f"T={tr['Tpow']:.3e}")
        print("  по частотам (nu из конфига):")
        for ff in [40e9, 50e9, 55e9, 58e9, 60e9, 62e9, 70e9, 80e9, 100e9]:
            tr = transfer(cfg, ff)
            print(f"    {ff/1e9:4.0f} ГГц: |t|={tr['amp']:.3e} |r|={tr['refl']:.5f}")

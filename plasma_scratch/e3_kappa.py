"""E3: холодноплазменный барьер в текущих и прежних 2D-конфигурациях (без GPU).

Считает n_X^2(x) по формулам docs/physics.md (S, D, R=S+D, L=S-D, n^2=RL/S),
положения отсечек/ВГР, интеграл подбарьерного затухания K = int sqrt(-n^2) dx
(в конвенции TODO: амплитуда ~ e^{-K}) и карту прозрачности n^2(f, x).
"""

import sys
import numpy as np

import os

HERE = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, os.path.dirname(HERE))
from plasma_fdtd3d.config import load_config
from plasma_fdtd3d.plasma import C, E_CHARGE, EPS0, M_E


def profiles(cfg, Nx=None, dx=None):
    ph = cfg["physics"]
    Nx = Nx or cfg["grid"]["Nx"]
    lam = C / ph["freq"]
    dx = dx or lam / ph["cells_per_wavelength"]
    x = np.arange(Nx) * dx
    ne = np.maximum(0.0, (x - ph["density_x_start"]) * ph["density_gradient"])
    b0 = ph["b0"] / (1.0 + ph["b0_grad"] * x)
    return x, ne, b0


def n2_x(f, x, ne, b0):
    w = 2 * np.pi * f
    wp2 = ne * E_CHARGE**2 / (EPS0 * M_E)
    wce = b0 * E_CHARGE / M_E
    den = w**2 - wce**2
    S = 1 - wp2 / den
    D = wce * wp2 / (w * den)
    return (S + D) * (S - D) / S, S, S - D, S + D


def analyse(cfg, label, f=None):
    f = f or cfg["physics"]["freq"]
    x, ne, b0 = profiles(cfg)
    n2, S, L, R = n2_x(f, x, ne, b0)
    print(f"\n=== {label} (gradient={cfg['physics']['density_gradient']:.1e}) ===")
    print(f"  ne_max = {ne.max():.3e} м^-3 на x = {x[-1]*100:.1f} см")

    def zeros(y):
        out = []
        for i in range(len(y) - 1):
            if y[i] == 0:
                out.append(x[i])
            elif y[i] * y[i + 1] < 0:
                out.append(x[i] + (x[i + 1] - x[i]) * y[i] / (y[i] - y[i + 1]))
        return out

    # где запрещённая зона: n^2 < 0
    forb = n2 < 0
    segs = []
    i = 0
    while i < len(x):
        if forb[i]:
            j = i
            while j + 1 < len(x) and forb[j + 1]:
                j += 1
            segs.append((x[i], x[j]))
            i = j + 1
        else:
            i += 1
    for (a, b) in segs:
        kappa = np.sqrt(np.maximum(0.0, -n2))
        K = np.trapezoid(kappa[(x >= a) & (x <= b)], x[(x >= a) & (x <= b)])
        print(f"  запрещённая зона {a*100:.2f}…{b*100:.2f} см "
              f"(ширина {(b-a)*100:.2f} см), K = int|n|dx = {K:.2f}, "
              f"e^-K = {np.exp(-K):.2e}, e^-2K = {np.exp(-2*K):.2e}")
    print(f"  нули n^2 (отсечки): {[round(v*100,2) for v in zeros(n2)]} см")
    print(f"  нули S (ВГР):        {[round(v*100,2) for v in zeros(S)]} см")
    print(f"  нули L:              {[round(v*100,2) for v in zeros(L)]} см")
    print(f"  нули R:              {[round(v*100,2) for v in zeros(R)]} см")
    # плотности на границах запрещённой зоны
    for (a, b) in segs:
        ia, ib = int(a / (x[1] - x[0])), int(b / (x[1] - x[0]))
        print(f"    ne на границах зоны: {ne[ia]:.2e} … {ne[ib]:.2e} м^-3")

    # карта: какие частоты проходят в окне за барьером
    fs = np.arange(30e9, 120e9, 2e9)
    print("  карта n^2>0 (проходит) по частотам в окне x = 7…14 см:")
    for ff in fs[::2]:
        n2f, _, _, _ = n2_x(ff, x, ne, b0)
        win = (x > 0.07) & (x < 0.14)
        path = (x > 0.03) & (x < 0.16)
        print(f"    {ff/1e9:5.0f} ГГц: в окне 7-14 см n^2>0 у {np.sum(n2f[win]>0)*100/(len(x)):.1f}% "
              f"сетки; сплошной путь 3-16 см: {'ДА' if np.all(n2f[path] > 0) else 'нет'}")
    return dict(x=x, ne=ne, n2=n2, segs=segs)


if __name__ == "__main__":
    base = load_config("x_mode_2d_900x1600x1")
    analyse(base, "текущий x_mode_2d_900x1600x1")

    old = {**base, "physics": {**base["physics"], "density_gradient": 0.2e21}}
    analyse(old, "прежний конфиг (до 2ad8307, gradient 0.2e21)")

    big = load_config("x_mode_2d_1200x3200x1")
    analyse(big, "текущий x_mode_2d_1200x3200x1")

    small = load_config("x_mode_2d_600x800x1")
    analyse(small, "текущий x_mode_2d_600x800x1")

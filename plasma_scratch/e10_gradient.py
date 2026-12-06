"""E10: разделение «физика vs ошибка округления float32».

Поднимаем density_gradient 0.5e21 -> 1.5e21: барьеры шире, WKB K растёт
(приблизительно x3), физический уровень за барьерами должен упасть на
e^{-ΔK} ~ 1e-10...1e-20. Если измеренный уровень в хвосте не меняется
(~1e-10) — это ошибка округления single precision, а не туннелирование.
"""

import sys

import numpy as np

import os

HERE = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import bench
from plasma_fdtd3d.plasma import C, E_CHARGE, EPS0, M_E

BASE_DIR = HERE
BASE = "x_mode_2d_900x1600x1"


def wkbK(cfg, f):
    ph = cfg["physics"]
    w = 2 * np.pi * f
    dx = 1e-5
    x = np.arange(0, cfg["grid"]["Nx"] * 2.5e-4, dx)
    ne = np.maximum(0.0, (x - ph["density_x_start"]) * ph["density_gradient"])
    b0 = ph["b0"] / (1.0 + ph["b0_grad"] * x)
    wp2 = ne * E_CHARGE**2 / (EPS0 * M_E)
    wce = b0 * E_CHARGE / M_E
    den = w**2 - wce**2
    S = 1 - wp2 / den
    D = wce * wp2 / (w * den)
    n2 = (S + D) * (S - D) / S
    k0 = 2 * np.pi * f / C
    kap = np.sqrt(np.maximum(0.0, -n2)) * k0
    tot = np.sum(kap) * dx
    # по участкам
    zones = []
    i = 0
    while i < len(x):
        if kap[i] > 0:
            j = i
            while j < len(x) and kap[j] > 0:
                j += 1
            zones.append((x[i], x[j - 1], np.sum(kap[i:j]) * dx))
            i = j
        else:
            i += 1
    return tot, zones


def run(grad, n_steps=12000, damping=0.3, pw=20, ramp=600, name=None):
    cfg = bench.cfg_of(
        BASE,
        physics=dict(density_gradient=grad),
        source=dict(ramp_steps=ramp),
        absorber=dict(pml_width=[pw, pw, 0], damping=damping),
        time=dict(n_steps=n_steps),
    )
    params = bench.prepare(cfg)
    ser, fields, params = bench.run_loop(
        params, cfg, n_steps=n_steps, mode="cw",
        probe_line=("Ey", params.Ny // 2), block=(1, 64, 4))
    dx, dt, f0 = params.dx, params.dt, cfg["physics"]["freq"]
    x = np.arange(params.Nx) * dx
    x_src = params.src_x * dx
    k0 = 2 * np.pi * f0 / C
    tot, zones = wkbK(cfg, f0)
    print(f"\n--- {name or grad} ---")
    print(f"  WKB: суммарный K={tot:.1f} (e^-K={np.exp(-min(tot,700)):.1e})")
    for (a, b, K) in zones:
        print(f"    запрещённая зона {a*100:.2f}-{b*100:.2f} см: K={K:.1f}, "
              f"e^-K={np.exp(-min(K,700)):.1e}")
    inc = (x > x_src + 3e-3) & (x < 2.5e-2)
    # канал/хвост берём по фактическим зонам: после первой зоны и после второй
    z1 = zones[0] if zones else (0, 0, 0)
    z2 = zones[1] if len(zones) > 1 else (0.1835, 0.2246, 0)
    chan = (x > z1[1] + 2e-4) & (x < z2[0] - 2e-4)
    # хвост = 2 см ВНУТРИ второй запрещённой зоны, не затрагивая поглотитель
    tail = (x > z2[1] - 0.028) & (x < z2[1] - 0.008)
    print(f"  окно канала {(chan.nonzero()[0][0])*dx*100:.2f}-{chan.nonzero()[0][-1]*dx*100:.2f} см,"
          f" хвоста {tail.nonzero()[0][0]*dx*100:.2f}-{tail.nonzero()[0][-1]*dx*100:.2f} см")
    for t0 in range(0, n_steps, 4000):
        t1 = min(t0 + 4000, n_steps)
        if t1 - t0 < 2000:
            continue
        A = np.abs(bench.goerzel(ser[t0:t1], dt, f0))
        print(f"    {t0:6d}: канал {A[chan].max():.3e} "
              f"({A[chan].max()/A[inc].max():.2e} от падающей), "
              f"хвост {A[tail].max():.3e}")
    np.savez(f"{BASE_DIR}/e10_{name or grad}.npz", x=x,
             A=np.abs(bench.goerzel(ser[n_steps - n_steps // 4:], dt, f0)))


if __name__ == "__main__":
    run(0.5e21, name="grad_0.5e21")
    run(1.5e21, name="grad_1.5e21")

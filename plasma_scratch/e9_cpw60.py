"""E9: сходимость FDTD по сетке на установившемся режиме (5 нс),
cpw=20/40/60, поглотитель одинаковой физической толщины (5 мм) и одинаковой
интегральной силы (damping*N_cells = 6).

Даёт отношение |A(f0)| в канале к амплитуде падающей волны и профиль |A(x)|
для сравнения с 1D-эталоном.
"""

import json
import sys

import numpy as np

import os

HERE = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import bench
from plasma_fdtd3d.plasma import C

BASE_DIR = HERE
BASE = "x_mode_2d_900x1600x1"


def run(cpw, n_steps, damping, pw, ramp, name):
    cfg = bench.cfg_of(
        BASE,
        grid=dict(Nx=int(900 * cpw / 20), Ny=int(1600 * cpw / 20)),
        physics=dict(cells_per_wavelength=cpw),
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
    inc = (x > x_src + 3e-3) & (x < 2.5e-2)
    chan = (x > 3.7e-2) & (x < 17.0e-2)
    tail = (x > 18.6e-2) & (x < 22.0e-2)

    print(f"\n--- {name}: cpw={cpw:.0f} n={n_steps} d={damping} pw={pw} "
          f"ramp={ramp} dx={dx*1e3:.3f} мм T={n_steps*dt*1e9:.2f} нс ---", flush=True)
    rows = []
    for t0 in range(0, n_steps, 4000):
        t1 = min(t0 + 4000, n_steps)
        if t1 - t0 < 2000:
            continue
        A = np.abs(bench.goerzel(ser[t0:t1], dt, f0))
        xs = x[inc]
        M = np.column_stack([np.exp(1j * k0 * xs), np.exp(-1j * k0 * xs)])
        coef, *_ = np.linalg.lstsq(M, bench.goerzel(ser[t0:t1], dt, f0)[inc],
                                   rcond=None)
        rec = dict(t0=t0, chan=float(A[chan].max()), inc=float(A[inc].max()),
                   ratio=float(A[chan].max() / A[inc].max()),
                   tail=float(A[tail].max()),
                   R=float(abs(coef[1] / coef[0]) ** 2))
        rows.append(rec)
        print(f"    {t0:6d}: канал {rec['chan']:.3e} "
              f"({rec['ratio']:.2e} от падающей), хвост {rec['tail']:.2e}, "
              f"R={rec['R']:.3f}")
    A = np.abs(bench.goerzel(ser[n_steps - n_steps // 4:], dt, f0))
    np.savez(f"{BASE_DIR}/e9_{name}.npz", x=x, A=A)
    with open(f"{BASE_DIR}/e9_{name}.json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)
    return rows


if __name__ == "__main__":
    run(cpw=60.0, n_steps=36000, damping=0.1, pw=60, ramp=600, name="cpw60")

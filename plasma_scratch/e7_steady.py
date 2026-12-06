"""E7: выход на установившийся режим и роль фронта включения источника.

Отличие от E6:
  * ramp_steps правится в [source] (в [physics] его нет — прошлая правка молчала);
  * окно разложения стоячей волны начинается за источником (x > x_src + 3 мм);
  * амплитуда на f0 (Гёрцель) считается в скользящих окнах по 2000 шагов ->
    видно, установился ли режим;
  * сетка cpw=40 при физической длительности 5 нс (24000 шагов).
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


def run_case(name, cpw=20.0, n_steps=12000, damping=0.3, pw=None, ramp=60,
             block=(1, 64, 4)):
    pw = pw if pw is not None else int(20 * cpw / 20)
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
        probe_line=("Ey", params.Ny // 2), block=block)
    dx, dt, f0 = params.dx, params.dt, cfg["physics"]["freq"]
    x = np.arange(params.Nx) * dx
    x_src = params.src_x * dx
    k0 = 2 * np.pi * f0 / C

    inc = (x > x_src + 3e-3) & (x < 2.5e-2)
    chan = (x > 3.7e-2) & (x < 17.0e-2)
    tail = (x > 18.6e-2) & (x < 22.0e-2)

    print(f"\n--- {name}: cpw={cpw:.0f} n={n_steps} d={damping} pw={pw} "
          f"ramp={ramp} (dx={dx*1e3:.3f} мм, dt={dt*1e12:.2f} пс, "
          f"T={n_steps*dt*1e9:.2f} нс) ---", flush=True)
    print(f"  источник на x={x_src*1e3:.2f} мм; окно падающей волны "
          f"{(x_src+3e-3)*1e3:.1f}-{25:.1f} мм")

    # скользящие окна по 2000 шагов: амплитуда на f0 и фон
    rows = []
    for t0 in range(0, n_steps, 2000):
        t1 = min(t0 + 2000, n_steps)
        if t1 - t0 < 1000:
            continue
        A = bench.goerzel(ser[t0:t1], dt, f0)
        Ax = np.abs(A)
        xs = x[inc]
        M = np.column_stack([np.exp(1j * k0 * xs), np.exp(-1j * k0 * xs)])
        coef, *_ = np.linalg.lstsq(M, A[inc], rcond=None)
        G = np.abs(np.fft.rfft(ser[t0:t1][:, (x > 7e-2) & (x < 14e-2)], axis=0)) \
            * 2.0 / (t1 - t0)
        fr = np.fft.rfftfreq(t1 - t0, dt)
        b0 = int(np.argmin(np.abs(fr - f0)))
        line = float(G[max(b0 - 2, 0):b0 + 3].max())
        off = (fr > 5e9) & (np.abs(fr - f0) > 3e9)
        bg = float(G[off].max())
        rows.append(dict(t0=t0, t1=t1, f0_chan=float(Ax[chan].max()),
                         f0_tail=float(Ax[tail].max()),
                         inc_A=float(np.max(Ax[inc])),
                         ratio=float(Ax[chan].max() / np.max(Ax[inc])),
                         Rstand=float(abs(coef[1] / coef[0]) ** 2),
                         max_chan=float(np.max(np.abs(ser[t0:t1][:, chan]))),
                         line=line, bg=bg))
        print(f"    {t0:6d}-{t1:6d}: f0 канал {rows[-1]['f0_chan']:.3e} "
              f"({rows[-1]['ratio']:.2e} от падающей), хвост {rows[-1]['f0_tail']:.2e}, "
              f"max|Ey| канал {rows[-1]['max_chan']:.3e}, фон/линия {bg/max(line,1e-300):.1f}, "
              f"R={rows[-1]['Rstand']:.3f}")

    np.savez(f"{BASE_DIR}/e7_{name}.npz", x=x,
             A_last=np.abs(bench.goerzel(ser[n_steps - n_steps // 4:], dt, f0)),
             rows=np.array([[r['t0'], r['t1'], r['f0_chan'], r['f0_tail'],
                             r['inc_A'], r['ratio'], r['Rstand'], r['max_chan'],
                             r['line'], r['bg']] for r in rows]))
    return dict(name=name, cpw=cpw, n_steps=n_steps, damping=damping, pw=pw,
                ramp=ramp, rows=rows)


if __name__ == "__main__":
    out = [run_case(name="ramp1200_cpw20", cpw=20.0, n_steps=12000, ramp=1200),
           run_case(name="steady_cpw40", cpw=40.0, n_steps=24000, ramp=120)]
    with open(f"{BASE_DIR}/e7.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print("\nготово: e7.json")

"""E6: сходимость по сетке, длинный прогон (установившийся режим) и влияние
длительности включения источника на «фон» в x_mode_2d_900x1600x1.

Для каждого прогона (Ey пишется по всей оси x на каждом шаге, линия y=cy):
  * комплексная амплитуда Гёрцеля на f0 (последняя треть шагов) -> стоячая
    волна в вакууме: R = |B/A|^2; профиль амплитуды по x;
  * спектр по всем шагам в окне 7-14 см: линия f0 и фон вне f0;
  * эволюция max|Ey| по каналам за блоки в 1000 шагов.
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


def run_case(name, cpw=20.0, n_steps=3000, damping=0.015, pw=20, ramp=60):
    cfg = bench.cfg_of(
        BASE,
        grid=dict(Nx=int(900 * cpw / 20), Ny=int(1600 * cpw / 20)),
        physics=dict(cells_per_wavelength=cpw, ramp_steps=ramp),
        absorber=dict(pml_width=[pw, pw, 0], damping=damping),
        time=dict(n_steps=n_steps),
    )
    params = bench.prepare(cfg)
    ser, fields, params = bench.run_loop(
        params, cfg, n_steps=n_steps, mode="cw",
        probe_line=("Ey", params.Ny // 2), block=(1, 64, 4))
    dx, dt, f0 = params.dx, params.dt, cfg["physics"]["freq"]
    x = np.arange(params.Nx) * dx
    k0 = 2 * np.pi * f0 / C

    # --- окна ---
    inc = (x > 0.2e-2) & (x < 2.4e-2)        # падающая волна (до отсечки)
    chan = (x > 3.7e-2) & (x < 17.0e-2)      # канал между барьерами
    tail = (x > 18.6e-2) & (x < 22.0e-2)     # хвост за R-отсечкой
    spec_win = (x > 7e-2) & (x < 14e-2)

    t0 = n_steps - n_steps // 3
    A = bench.goerzel(ser, dt, f0, t0=t0)
    Ax = np.abs(A)
    xs = x[inc]
    M = np.column_stack([np.exp(1j * k0 * xs), np.exp(-1j * k0 * xs)])
    coef, *_ = np.linalg.lstsq(M, A[inc], rcond=None)
    Rstand = float(abs(coef[1] / coef[0]) ** 2)
    inc_A = float(np.max(Ax[inc]))

    # --- спектр по всем шагам в окне 7-14 см ---
    G = np.abs(np.fft.rfft(ser[:, spec_win], axis=0)) * 2.0 / n_steps
    fr = np.fft.rfftfreq(n_steps, dt)
    b0 = int(np.argmin(np.abs(fr - f0)))
    line = float(G[max(b0 - 1, 0):b0 + 2].max())
    off = (fr > 5e9) & (np.abs(fr - f0) > 2e9)
    bg = float(G[off].max())
    bg_f = float(fr[off][np.unravel_index(np.argmax(G[off]), G[off].shape)[0]])
    peak_all = float(G.max())
    peak_all_f = float(fr[np.unravel_index(np.argmax(G), G.shape)[0]])

    # --- эволюция по времени, блоки по 1000 шагов ---
    evo = []
    for i in range(0, n_steps, 1000):
        b = ser[i:i + 1000]
        evo.append([float(np.max(np.abs(b[:, chan]))),
                    float(np.max(np.abs(b[:, tail]))),
                    float(np.max(np.abs(b[:, inc])))])

    rec = dict(name=name, cpw=cpw, n_steps=n_steps, damping=damping, pw=pw,
               ramp=ramp, dx=dx, dt=dt, Rstand=Rstand,
               f0_chan=float(Ax[chan].max()), f0_tail=float(Ax[tail].max()),
               f0_chan_over_inc=float(Ax[chan].max() / inc_A),
               f0_tail_over_inc=float(Ax[tail].max() / inc_A),
               line_f0=line, bg_amp=bg, bg_f=bg_f, bg_over_line=bg / line,
               peak_all=peak_all, peak_all_f=peak_all_f, evo=evo)
    np.savez(f"{BASE_DIR}/e6_{name}.npz", x=x, Ax=Ax,
             evo=np.array(evo), freqs=fr, spec=G.max(axis=1))
    print(f"\n--- {name}: cpw={cpw:.0f} n={n_steps} d={damping} pw={pw} "
          f"ramp={ramp} (dx={dx*1e3:.3f} мм, dt={dt*1e12:.2f} пс) ---", flush=True)
    print(f"  стоячая волна в вакууме 0.2-2.4 см: R = |B/A|^2 = {Rstand:.4f}")
    print(f"  Гёрцель f0: канал {rec['f0_chan']:.3e} ({rec['f0_chan_over_inc']:.2e} "
          f"от падающей), хвост {rec['f0_tail']:.3e} ({rec['f0_tail_over_inc']:.2e})")
    print(f"  спектр 7-14 см: линия f0 {line:.3e}, фон {bg:.3e} на "
          f"{bg_f/1e9:.1f} ГГц (фон/линия {bg/line:.2f}); общий пик "
          f"{peak_all:.3e} на {peak_all_f/1e9:.1f} ГГц")
    print("  max|Ey| [канал | хвост | падающая] по 1000 шагов:")
    for i, e in enumerate(evo):
        print(f"    {i*1000:5d}: {e[0]:.3e}  {e[1]:.3e}  {e[2]:.3e}")
    return rec


if __name__ == "__main__":
    cases = [dict(name="base_3000"),
             dict(name="base_12000", n_steps=12000),
             dict(name="absorb_3000", damping=0.3),
             dict(name="absorb_12000", damping=0.3, n_steps=12000),
             dict(name="absorb_ramp600", damping=0.3, ramp=600, n_steps=12000),
             dict(name="fine40_base", cpw=40.0, n_steps=6000, pw=40, ramp=120),
             dict(name="fine40_absorb", cpw=40.0, n_steps=6000, pw=40, ramp=120,
                  damping=0.3)]
    out = [run_case(**kw) for kw in cases]
    with open(f"{BASE_DIR}/e6.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print("\nготово: e6.json")

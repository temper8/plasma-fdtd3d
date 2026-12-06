"""E2: пол за верхнегибридным резонансом (ВГР) в зависимости от поглотителя.

Конфиг x_mode_2d_900x1600x1 (X-мода, честное 2D, 900x1600x1), меняется только
[absorber]. Ey пишется по всей оси x на каждом шаге (линия y=0) -> можно:
  * максимум |Ey| (методика docs/history/leak-floor-mechanism.md, но по временному ряду);
  * амплитуду на рабочей частоте f0 методом Гёрцеля (отдельно от фона);
  * настоящий спектр фона (без ограничения Найквиста по кадрам);
  * сравнение окон по времени (гипотеза о переходном процессе).
"""

import json
import sys

import os

HERE = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, HERE)
import bench
import numpy as np
from plasma_fdtd3d.plasma import C, E_CHARGE, EPS0, M_E

BASE = "x_mode_2d_900x1600x1"
OUT = os.path.join(HERE, "e2.json")

CASES = [
    ("base  d=0.015 pw=20", dict(pml_width=[20, 20, 0], damping=0.015)),
    ("d=0.05  pw=20",       dict(pml_width=[20, 20, 0], damping=0.05)),
    ("d=0.3   pw=20",       dict(pml_width=[20, 20, 0], damping=0.3)),
    ("d=0.2   pw=40",       dict(pml_width=[40, 40, 0], damping=0.2)),
    ("d=0.015 pw=80",       dict(pml_width=[80, 80, 0], damping=0.015)),
    ("d=0.3   pw=80",       dict(pml_width=[80, 80, 0], damping=0.3)),
    ("d=0.3   pw=20, y-per", dict(pml_width=[20, 0, 0], damping=0.3)),
]


def barrier(cfg, params):
    """Положения R-отсечки (R=0) и ВГР (S=0) по фактическим профилям ne(x), B0(x)."""
    ph = cfg["physics"]
    f = ph["freq"]
    w = 2 * np.pi * f
    dx = params.dx
    x = np.arange(params.Nx) * dx
    ne = np.maximum(0.0, (x - ph["density_x_start"]) * ph["density_gradient"])
    b0 = ph["b0"] / (1.0 + ph["b0_grad"] * x)
    wp2 = ne * E_CHARGE**2 / (EPS0 * M_E)
    wce = b0 * E_CHARGE / M_E
    den = w**2 - wce**2
    S = 1 - wp2 / den
    D = wce * wp2 / (w * den)
    R = S + D
    L = S - D

    def first_zero(y):
        for i in range(len(y) - 1):
            if y[i] > 0 >= y[i + 1]:
                t = y[i] / (y[i] - y[i + 1])
                return x[i] + t * dx
        return float("nan")

    return dict(x_R=first_zero(R), x_S=first_zero(S), x_L=first_zero(L),
                x=x, ne=ne, S=S, R=R, L=L)


def run_case(name, absorber, n_steps=3000):
    cfg = bench.cfg_of(BASE, absorber=absorber, time=dict(n_steps=n_steps))
    params = bench.prepare(cfg)
    ser, fields, params = bench.run_loop(
        params, cfg, n_steps=n_steps, mode="cw",
        probe_line=("Ey", params.Ny // 2), block=(1, 64, 4))
    b = barrier(cfg, params)
    dx, dt = params.dx, params.dt
    f0 = cfg["physics"]["freq"]
    x = np.arange(params.Nx) * dx

    x_src = params.src_x * dx
    win_inc = (x > x_src + 2 * dx) & (x < b["x_R"] - 2 * dx)
    win_vhr = (x > b["x_S"] + 2 * dx) & (x < b["x_S"] + 0.06)
    win_far = (x > 0.14) & (x < 0.22)

    A_f0 = np.abs(bench.goerzel(ser, dt, f0, t0=n_steps - 1000))
    final = ser[-1]
    peak_final = np.max(np.abs(final[win_inc]))
    peak_f0 = np.max(A_f0[win_inc])

    # спектр фона за барьером (окно 7..14 см), шаг 2 ГГц
    freqs = np.arange(40e9, 200e9, 2e9)
    spec = bench.spectrum(ser, dt, freqs, t0=n_steps - 1000)
    x_spec = (x > 0.07) & (x < 0.14)
    peak_spec = spec[:, x_spec].max(axis=1)
    f_peak = freqs[int(np.argmax(peak_spec))]
    # сумма энергии фона по всем частотам кроме f0 (оценка вклада)
    f0_amp_x = A_f0[x_spec].max()
    floor_x = np.max(np.abs(ser[-1000:][:, x_spec]), axis=0).max()

    tag = name.replace(" ", "_").replace("=", "").replace(",", "")
    np.savez(os.path.join(HERE, f"e2_{tag}.npz"),
             x=x, A_f0=A_f0, final=final, spec_f=freqs, spec=peak_spec)

    res = dict(
        name=name, **{k: absorber[k] for k in absorber},
        n_steps=n_steps, x_R=b["x_R"], x_S=b["x_S"], x_L=b["x_L"],
        peak_final_inc=float(peak_final), peak_f0_inc=float(peak_f0),
        floor_vhr_final=float(np.max(np.abs(final[win_vhr])) / peak_final),
        floor_far_final=float(np.max(np.abs(final[win_far])) / peak_final),
        floor_vhr_series=float(np.max(np.abs(ser[-1000:][:, win_vhr])) / peak_final),
        f0_vhr=float(np.max(A_f0[win_vhr]) / peak_f0),
        f0_far=float(np.max(A_f0[win_far]) / peak_f0),
        f_spec_peak=float(f_peak), f_spec_peak_amp=float(peak_spec.max()),
        f0_spec_x7_14=float(f0_amp_x),
        floor_series_x7_14=float(floor_x),
        # временна́я структура пола: максимум |Ey| в окнах начала и конца прогона
        early_200_400=float(np.max(np.abs(ser[200:400][:, win_vhr])) / peak_final),
        late_2400_3000=float(np.max(np.abs(ser[2400:3000][:, win_vhr])) / peak_final),
    )
    print(f"\n--- {name} ---")
    print(f"  R-отсечка {b['x_R']*100:.2f} см, ВГР {b['x_S']*100:.2f} см")
    print(f"  пол (финальные поля, как в TODO): за ВГР {res['floor_vhr_final']:.2e}, "
          f"14-22 см {res['floor_far_final']:.2e}")
    print(f"  пол по максимуму за последние 1000 шагов: за ВГР "
          f"{res['floor_vhr_series']:.2e}")
    print(f"  на f0 (Гёрцель, последние 1000 шагов): за ВГР {res['f0_vhr']:.2e}, "
          f"14-22 см {res['f0_far']:.2e}")
    print(f"  пик фона в окне 7-14 см: {f_peak/1e9:.0f} ГГц, амплитуда "
          f"{peak_spec.max():.2e} (на f0 там {f0_amp_x:.2e})")
    print(f"  окна по времени: t=200-400 {res['early_200_400']:.2e}, "
          f"t=2400-3000 {res['late_2400_3000']:.2e}")
    return res


if __name__ == "__main__":
    out = []
    for name, ab in CASES:
        out.append(run_case(name, ab))
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("\nготово: e2.json")

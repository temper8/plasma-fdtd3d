"""E1: качество текущего поглотителя (вакуум, плоская волна, короткий импульс).

Бокс длинный (Nx=500), импульс короткий (3 периода), датчик Ey посередине между
источником и поглощающим слоем справа. Левый слой делается «почти идеальным»
(pw=40, d=1.0), чтобы эхо слева не попало в окно датчика.

R_амп = пик отражённого импульса / пик падающего на том же датчике.
"""

import itertools
import json
import sys

import os

HERE = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, HERE)
import bench
import numpy as np

NX = 500
NY = 65
PW_LEFT = 40
D_LEFT = 1.0
CYCLES = 3.0


def measure(pw, damp, shape="quad", nx=NX, angle=0.0, cycles=CYCLES,
            block=(1, 64, 4), verbose=True):
    cfg = bench.cfg_of(
        "x_mode_2d_900x1600x1",
        grid=dict(Nx=nx, Ny=NY, Nz=1),
        physics=dict(density_gradient=0.0, nu=0.0),
        source=dict(waist_lambda=1e6, offset_from_pml=5, poloidal_angle_deg=angle),
        absorber=dict(pml_width=[PW_LEFT, 0, 0], damping=D_LEFT),
    )
    params = bench.prepare(cfg)
    params.damping_mask = bench.mask_1d(params, PW_LEFT, D_LEFT, pw, damp, shape)

    src_x = params.src_x
    entrance = nx - pw
    x_probe = (src_x + entrance) // 2
    period_steps = 1.0 / (cfg["physics"]["freq"] * params.dt)
    n_pulse = cycles * period_steps

    t_in = (x_probe - src_x) / params.S
    t_ref = t_in + 2 * (nx - 1 - x_probe) / params.S
    n_steps = int(t_ref + 2.2 * n_pulse + 60)

    series, fields, params = bench.run_loop(
        params, cfg, n_steps=n_steps, mode="pulse", pulse_cycles=cycles,
        probe_line=("Ey", NY // 2), block=block)

    def peak(center, lo=-1.0, hi=1.4):
        a = int(max(0, center + lo * n_pulse))
        b = int(min(n_steps, center + hi * n_pulse))
        return float(np.max(np.abs(series[a:b, x_probe])))

    p_in = peak(t_in + 0.5 * n_pulse)
    p_ref = peak(t_ref + 0.5 * n_pulse)
    r = p_ref / p_in if p_in > 0 else float("nan")
    a = int(t_in + 0.3 * n_pulse)
    b = int(t_in + 1.6 * n_pulse)
    wall = float(np.max(np.abs(series[a:b, nx - 2])))
    out = dict(pw=pw, damp=damp, shape=shape, nx=nx, angle=angle, r_amp=r,
               r_db=float(20 * np.log10(max(r, 1e-16))), peak_in=p_in,
               peak_ref=p_ref, wall_field=wall, src_x=src_x, x_probe=x_probe,
               n_steps=n_steps)
    if verbose:
        print(f"  pw={pw:3d} d={damp:<5} {shape:<7} R={r:.3e} "
              f"({out['r_db']:+7.1f} дБ) wall={wall:.2e} in={p_in:.3f}")
    return out


if __name__ == "__main__":
    results = []
    print("=== E1a: квадратичный профиль (как в решателе), свип damping x толщина ===")
    for pw, damp in itertools.product([10, 20, 40, 80],
                                      [0.015, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]):
        results.append(measure(pw, damp))

    print("\n=== E1b: форма профиля затухания ===")
    for shape in ["lin", "quad", "cubic", "quartic", "exp"]:
        for pw, damp in [(20, 0.3), (20, 0.6), (20, 1.0), (40, 0.3), (40, 0.6)]:
            results.append(measure(pw, damp, shape=shape))

    print("\n=== E1c: наклон падения (плоская волна под углом, бокс с y-слоями) ===")
    # в 1D-постановке угол незадачен; см. e3 на полноценном 2D-боксе
    with open(os.path.join(HERE, "e1.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    print("готово: e1.json")

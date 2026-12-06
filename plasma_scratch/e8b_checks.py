import sys
import numpy as np

import os

HERE = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import e8_ref1d_stable as e8
from plasma_fdtd3d.config import load_config
from plasma_fdtd3d.plasma import C

# 1. нерождённая диэлектрическая плита (толщина не кратна лямбда/2)
lam0 = 5e-3
f = C / lam0
k0 = 2 * np.pi / lam0
x = np.arange(0, 0.20, lam0 / 6000)
n = np.where((x > 0.0731) & (x < 0.1131), 1.5 + 0j, 1.0 + 0j)
s = e8.solve(f, n, x, k0)
n2v, Ls = 1.5, 0.04
beta = k0 * n2v * Ls
r12 = (1 - n2v) / (1 + n2v)
r23 = (n2v - 1) / (n2v + 1)
ph = np.exp(2j * beta)
r_airy = (r12 + r23 * ph) / (1 + r12 * r23 * ph)
t_airy = (1 + r12) * (1 + r23) * ph / (1 + r12 * r23 * ph)
print(f"плита 4 см (nerождённая): |r|={abs(s['r']):.6f} (Эйри {abs(r_airy):.6f}), "
      f"|t|={abs(s['t']):.6f} (Эйри {abs(t_airy):.6f})")

# 2. эталон: полный бокс и укороченный (17 см), разная тонкость сетки
cfg0 = load_config("x_mode_2d_900x1600x1")
for Lx_cm, Nx in [(22.5, 900), (17.0, 680)]:
    for div in (4, 8, 16):
        cfg = {**cfg0, "grid": {**cfg0["grid"], "Nx": Nx}}
        ph = cfg["physics"]
        lam = C / ph["freq"]
        dx = lam / ph["cells_per_wavelength"]
        Lx = Nx * dx
        x = np.arange(0, Lx, dx / div)
        n2, S, Lc, Rc, ne, wce = e8.n2_cold(ph["freq"], x, cfg)
        s = e8.solve(ph["freq"], np.sqrt(n2 + 0j), x, 2 * np.pi * ph["freq"] / C)
        Ey = np.abs(s["Ey"])
        inc = np.max(Ey[x < ph["density_x_start"]])
        chan = (x > 0.036) & (x < min(0.183, Lx - 0.005))
        print(f"Lx={Lx_cm} см, сетка эталона dx/{div}: |r|={abs(s['r']):.5f} "
              f"|t|={abs(s['t']):.3e} пик падающей={inc:.4f} "
              f"канал max={Ey[chan].max():.3e} отношение={Ey[chan].max()/inc:.3e}")

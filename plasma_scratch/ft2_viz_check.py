"""Headless-проверка configviz на прогонах ft2_2d (вкладки готовятся без Tk).

* профиль и «Сводка» берут разрез по оси пучка (y=Ny/2, z=Nz/2), а не по нижней
  кромке — пик ne виден (~2e19), а не кромочные сотые (исторический баг);
* профили `[discharge]` (ne/Te/nu_ei по rho) — что рисует вкладка «Разряд».

Запуск из корня репозитория:
.venv/Scripts/python.exe plasma_scratch/ft2_viz_check.py
"""
import matplotlib
matplotlib.use("Agg")

import numpy as np

from plasma_fdtd3d import config, configviz
from plasma_fdtd3d.plasma import ne_profile, nu_ei, te_profile

ADDR = "ft2_2d/o_mode_35ghz_2d_1024x1024x1"

cfg = config.load_config(ADDR)
ph = config.resolve_physics(cfg)

rho = np.linspace(0, 1.3, 14)
ne = ne_profile(ph, rho)
te = te_profile(ph, rho)
nu = nu_ei(ne, te, ph.get("Zeff", 1.0), ph.get("lnLambda", 15.0))
for r, n, t, v in zip(rho, ne, te, nu):
    print(f"rho={r:.2f}  ne={n:.3e}  Te={t:7.1f} eV  nu_ei={v:.3e}")
print(f"nu в solver (переопределение из конфига): {ph['nu']:.3g}")

params = configviz.prepare(cfg)
d = configviz._field_data(cfg, params=params)
if d.ne.max() < 1.9e19:
    raise SystemExit(f"FAIL: профиль не по оси пучка: ne.max={d.ne.max():.3g}")
print(f"ne по оси пучка (max): {d.ne.max():.4g}")
print(f"Сводка: {len(configviz._summary_text(cfg, params, ADDR).splitlines())} строк, ok")

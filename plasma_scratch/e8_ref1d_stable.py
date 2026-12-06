"""E8: точное 1D-решение барьера X-моды устойчивым методом (рекурсия
коэффициента отражения по слоям + прямой перенос амплитуд).

Скалярное уравнение d2Ey/dx2 + k0^2 n_X^2(x) Ey = 0 на фактических профилях
ne(x), B0(x) конфигa, столкновения через omega -> omega + i*nu/2.
Даёт r, t и профиль |Ey(x)| — эталон для сравнения с FDTD.

Самопроверки: вакуум (|r|=0, |t|=1) и диэлектрическая плита (формула Эйри).
"""

import sys
import numpy as np

import os

HERE = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, os.path.dirname(HERE))
from plasma_fdtd3d.config import load_config
from plasma_fdtd3d.plasma import C, E_CHARGE, EPS0, M_E


def n2_cold(f, x, cfg, nu=None):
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


def solve(f, n_of_x, x, k0):
    """r, t и поля по слоям. n_of_x — комплексный профиль на узлах x."""
    n = np.asarray(n_of_x, dtype=complex)
    d = x[1] - x[0]
    k = k0 * n
    N = len(x)

    # --- обратная рекурсия: r_i = b_i/a_i в слое i ---
    r = np.zeros(N, dtype=complex)
    r[N - 1] = 0.0 + 0j
    for i in range(N - 2, -1, -1):
        sg = n[i] / n[i + 1]
        e2 = np.exp(2j * k[i] * d)
        num = (1 - sg) - (1 + sg) * r[i + 1]
        den = (1 - sg) * r[i + 1] - (1 + sg)
        r[i] = e2 * num / den

    # --- прямой перенос амплитуд: a_0 = 1, b_0 = r_0 ---
    a = np.zeros(N, dtype=complex)
    b = np.zeros(N, dtype=complex)
    a[0] = 1.0 + 0j
    b[0] = r[0]
    Ey = np.empty(N, dtype=complex)
    Ey[0] = a[0] + b[0]
    for i in range(N - 1):
        sg = n[i] / n[i + 1]
        th = k[i] * d
        A = a[i] * np.exp(1j * th)
        B = b[i] * np.exp(-1j * th)
        a[i + 1] = 0.5 * ((1 + sg) * A + (1 - sg) * B)
        b[i + 1] = 0.5 * ((1 - sg) * A + (1 + sg) * B)
        Ey[i + 1] = a[i + 1] + b[i + 1]
    return dict(r=r[0], t=a[-1], Ey=Ey, a=a, b=b)


def slab_check():
    """Плита n=1.5 толщиной 5 см в вакууме: формула Эйри."""
    lam0 = 5e-3
    f = C / lam0
    k0 = 2 * np.pi / lam0
    x = np.arange(0, 0.20, lam0 / 4000)
    n = np.where((x > 0.075) & (x < 0.125), 1.5 + 0j, 1.0 + 0j)
    s = solve(f, n, x, k0)
    # Эйри: слои 0.075..0.125 -> beta = k2*L
    n2v, Ls = 1.5, 0.05
    beta = k0 * n2v * Ls
    r12 = (1 - n2v) / (1 + n2v)
    r23 = (n2v - 1) / (n2v + 1)
    r_airy = (r12 + r23 * np.exp(2j * beta)) / (1 + r12 * r23 * np.exp(2j * beta))
    t_airy = (1 + r12) * (1 + r23) * np.exp(1j * beta) / (1 + r12 * r23 * np.exp(2j * beta))
    return (abs(s["r"]), abs(r_airy), abs(s["t"]), abs(t_airy))


def vac_check():
    lam0 = 5e-3
    f = C / lam0
    k0 = 2 * np.pi / lam0
    x = np.arange(0, 0.20, lam0 / 4000)
    n = np.ones_like(x, dtype=complex)
    s = solve(f, n, x, k0)
    dev = np.max(np.abs(np.abs(s["Ey"]) - 1.0))
    return abs(s["r"]), abs(s["t"]), dev


if __name__ == "__main__":
    print("самопроверки:")
    print("  вакуум:  |r|=%.3e  |t|=%.6f  max||Ey|-1|=%.3e" % vac_check())
    print("  плита:   |r|=%.6f (Эйри %.6f)  |t|=%.6f (Эйри %.6f)" % slab_check())

    for label, grad, nu in [("текущий 0.5e21", 0.5e21, None),
                            ("текущий 0.5e21, nu=1e6", 0.5e21, 1e6),
                            ("прежний 0.2e21", 0.2e21, None)]:
        cfg = load_config("x_mode_2d_900x1600x1")
        cfg = {**cfg, "physics": {**cfg["physics"], "density_gradient": grad}}
        ph = cfg["physics"]
        lam = C / ph["freq"]
        dx = lam / ph["cells_per_wavelength"]
        Lx = cfg["grid"]["Nx"] * dx
        # сверхтонкая сетка эталона: dx/8
        x = np.arange(0, Lx, dx / 8)
        k0 = 2 * np.pi * ph["freq"] / C
        n2, S, Lc, Rc, ne, wce = n2_cold(ph["freq"], x, cfg, nu=nu)
        n = np.sqrt(n2 + 0j)
        s = solve(ph["freq"], n, x, k0)
        Ey = np.abs(s["Ey"])
        inc = np.max(Ey[x < ph["density_x_start"]])
        print(f"\n=== 1D-эталон {label} (f0={ph['freq']/1e9:.0f} ГГц) ===")
        print(f"  |r| = {abs(s['r']):.5f}   |t| (на правом крае) = {abs(s['t']):.3e}")
        for lo, hi, tag in [(0.020, 0.0275, "перед барьером"),
                            (0.0275, 0.0351, "барьер"),
                            (0.036, 0.09, "канал 3.6-9 см"),
                            (0.09, 0.183, "канал 9-18.3 см"),
                            (0.184, 0.21, "хвост 18.4-21 см"),
                            (0.21, 0.2248, "хвост 21-22.5 см")]:
            m = (x >= lo) & (x <= hi)
            if m.sum():
                print(f"  |Ey| {tag}: max {Ey[m].max():.3e}  в конце окна {Ey[m][-1]:.3e}")
        print(f"  пик падающей стоячей волны = {inc:.4f}; "
              f"отношение канал/пападающая = {np.max(Ey[(x>0.036)&(x<0.183)])/inc:.3e}")
        np.savez(os.path.join(HERE, f"e8_{label.replace(' ','_').replace(',','')}.npz"),
                 x=x, Ey=Ey, n2=np.real(n2), ne=ne)

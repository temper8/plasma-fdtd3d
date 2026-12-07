"""Визуализатор параметров конфигурации (отдельный режим на Tkinter).

Запуск::

    pfdtd-viz [config]

Строит дашборд: схему расчётного бокса, профиль плотности с отсечками O- и
X-мод, профиль ``B0(x)``, профиль пучка, поглотитель (штриховка либо тепловая
карта — по чекбоксу) и текстовую сводку параметров. Рисуется по разрешённой
физике (с учётом ``[machine]`` / ``[geometry]`` / ``[tokamak]``), т.е.
совпадает с тем, что реально пойдёт в расчёт. Конфиг выбирается двумя
списками: сначала связка, затем прогон внутри неё. Дашборд — вкладка
«Параметры», полоидальное сечение установки — вкладка «Геометрия».
"""

import argparse
import math
import sys

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .config import (available_configs, contour_levels, grouped_configs,
                     load_config, meta, resolve_config_path, resolve_physics,
                     select_address)
from .plasma import E_CHARGE, EPS0, M_E, prepare

C = 2.99792458e8

# Относительный допуск сопоставления уровня контуров с плотностью отсечки
CUTOFF_MATCH_RTOL = 0.01

# Варианты панели «Геометрия»: первый реализован, остальные — заглушки
GEOMETRY_VARIANTS = ("Плазма", "Плазма + сосуд", "Плазма + лимитер")


def o_mode_cutoff_density(freq):
    """Плотность O-модной отсечки ``ne = ε₀·mₑ·ω² / e²``, м⁻³."""
    omega = 2.0 * math.pi * freq
    return EPS0 * M_E * omega**2 / E_CHARGE**2


def x_mode_cutoff_densities(freq, B0):
    """Плотности R- и L-отсечек X-моды для локального поля ``B0``, м⁻³.

    ``ne_R = ε₀mₑω(ω-ω_ce)/e²`` (действует при ``ω > ω_ce``, иначе отрицательна),
    ``ne_L = ε₀mₑω(ω+ω_ce)/e²``.
    """
    omega = 2.0 * math.pi * freq
    omega_ce = E_CHARGE * np.asarray(B0, dtype=np.float64) / M_E
    coef = EPS0 * M_E / E_CHARGE**2
    return coef * omega * (omega - omega_ce), coef * omega * (omega + omega_ce)


def _cutoff_style(levels, value, color, label):
    """Цвет и подпись кривой отсечки: из совпавшего уровня контуров, иначе прежние.

    Уровень считается той же отсечкой, если его ``value`` совпадает с плотностью
    отсечки ``value`` с относительной точностью ``CUTOFF_MATCH_RTOL``: тогда
    кривая берёт из конфига цвет (пустой — прежний) и подпись вида
    ``label (значение)``. Иначе остаются ``color`` и ``label`` по умолчанию.
    """
    spec = None
    for level in levels:
        if abs(level["value"] - value) <= CUTOFF_MATCH_RTOL * abs(value):
            spec = level
            break
    if spec is None or not spec["label"]:
        return (spec["color"] or color) if spec else color, label
    return (spec["color"] or color,
            f"{spec['label']} ({spec['value'] / 1e19:.2f}e19)")


def _pml_width(cfg):
    """Толщина PML по осям (x, y, z) в ячейках."""
    pml = cfg["absorber"]["pml_width"]
    if isinstance(pml, (int, float)):
        pml = [pml, pml, pml]
    return list(pml)


def _crossings(x, curve, level):
    """Точки пересечения ``curve(x)`` с ``level`` (по смене знака, с интерполяцией)."""
    d = curve - level
    points = []
    for i in range(len(x) - 1):
        if not (np.isfinite(d[i]) and np.isfinite(d[i + 1])):
            continue
        if d[i] == 0.0 or d[i] * d[i + 1] < 0.0:
            x0 = x[i] - d[i] * (x[i + 1] - x[i]) / (d[i + 1] - d[i])
            points.append(x0)
    return points


def _beam_axis(sx, angle_deg, x_max, half_z):
    """Конец стрелки оси пучка из точки ``(sx, 0)`` под углом к оси ``x``.

    Луч обрезается по границам панели ``x <= x_max`` и ``|z| <= half_z``,
    чтобы стрелка не выходила за пределы осей при больших углах.
    """
    theta = math.radians(angle_deg)
    nx, nz = math.cos(theta), math.sin(theta)
    t = (x_max - sx) / nx if nx > 1e-9 else float("inf")
    if abs(nz) > 1e-9:
        t = min(t, half_z / abs(nz))
    return sx + t * nx, t * nz


def _draw_beam_axis(ax, sx, angle_deg, x_max, half_z):
    """Рисует стрелку оси пучка (направление распространения) на панели."""
    ex, ez = _beam_axis(sx, angle_deg, x_max, half_z)
    ax.annotate("", xy=(ex, ez), xytext=(sx, 0.0),
                arrowprops=dict(arrowstyle="-|>", color="tab:red", lw=1.4),
                zorder=3)


def _mask_clim(mask_2d):
    """Диапазон значений для тепловой карты маски (с защитой от вырождения)."""
    vmax = 1.0
    vmin = float(np.min(mask_2d))
    if vmax - vmin < 1e-6:      # поглощение отключено (все pml_width = 0)
        vmin = vmax - 1e-3
    return vmin, vmax


def _draw_mask_heatmap(fig, ax, mask_2d, extent):
    """Рисует маску поглотителя тепловой картой с колорбаром (плоскость ``extent``)."""
    vmin, vmax = _mask_clim(mask_2d)
    im = ax.imshow(mask_2d.T, origin="lower", aspect="auto", extent=extent,
                   cmap="magma", vmin=vmin, vmax=vmax, zorder=1)
    cb = fig.colorbar(im, ax=ax, fraction=0.046)
    cb.set_label("множитель поглотителя", fontsize=8)
    return im


def _machine_label(cfg):
    """Подпись установки для сводки: параметры ``[machine]`` или имя ``[tokamak]``.

    У секции ``[machine]`` (вариант B) нет собственного имени — вариант живёт в
    ``[include]``, — поэтому в подпись идут ключевые параметры ``R0`` и ``B0``.
    """
    machine = cfg.get("machine")
    if machine:
        parts = []
        if "R0" in machine:
            parts.append(f"R0={machine['R0']:g} м")
        if "B0" in machine:
            parts.append(f"B0={machine['B0']:g} Тл")
        return ", ".join(parts) if parts else "—"
    name = cfg.get("tokamak", {}).get("machine")
    return name or "—"


def _geometry_label(cfg):
    """Подпись привязки бокса из ``[geometry]`` или ``None``, если секции нет."""
    geometry = cfg.get("geometry")
    if not geometry:
        return None
    parts = []
    if "R_start" in geometry:
        parts.append(f"R_start = {geometry['R_start']:g} м")
    if "Z_start" in geometry:
        parts.append(f"Z_start = {geometry['Z_start']:g} м")
    return ", ".join(parts) or None


def _summary_text(cfg, params, config_label):
    """Текстовая сводка параметров расчёта."""
    physics = resolve_physics(cfg)
    machine = _machine_label(cfg)
    geometry = _geometry_label(cfg)
    dx, Nx, Ny, Nz = params.dx, params.Nx, params.Ny, params.Nz
    n_cells = Nx * Ny * Nz
    lam0 = C / params.freq
    pml = _pml_width(cfg)
    px, py, pz = pml
    ne = params.ne[:, 0, 0]
    x = np.arange(Nx) * dx
    B0x = physics["b0"] / (1.0 + physics["b0_grad"] * x)
    neR0, neL0 = x_mode_cutoff_densities(params.freq, B0x[0])
    run_meta = meta(cfg)
    lines = [
        f"Конфигурация : {config_label}",
    ]
    if run_meta["name"]:  # имя и описание из [meta] — только если заданы
        lines.append(f"{'Имя':<12} : {run_meta['name']}")
    if run_meta["title"]:
        lines.append(f"{'Описание':<12} : {run_meta['title']}")
    if run_meta["derived_from"]:
        lines.append(f"{'Производный':<12} : {run_meta['derived_from']}")
    if run_meta["tags"]:
        lines.append(f"{'Метки':<12} : {', '.join(run_meta['tags'])}")
    lines += [
        f"Установка    : {machine}",
    ]
    if geometry:
        lines.append(f"Геометрия    : {geometry}")
    lines += [
        f"Сетка        : {Nx} x {Ny} x {Nz} = {n_cells / 1e6:.2f} млн ячеек",
        f"Домен        : {Nx * dx * 1e2:.2f} x {Ny * dx * 1e2:.2f} x {Nz * dx * 1e2:.2f} см",
        f"dx           : {dx * 1e3:.3f} мм   (λ0 = {lam0 * 1e3:.3f} мм)",
        f"dt           : {params.dt * 1e15:.3f} фс   S = {params.S}",
        f"Шагов        : {params.n_steps}   t = {params.n_steps * params.dt * 1e9:.2f} нс",
        f"Частота      : {params.freq / 1e9:.1f} ГГц",
        f"b0 / b0_grad : {physics['b0']:.3f} Тл / {physics['b0_grad']:.4f} 1/м",
        f"Max ne       : {ne.max() / 1e19:.2f} e19 м^-3",
        f"Отсечки O/X  : {o_mode_cutoff_density(params.freq) / 1e19:.2f} / "
        f"{neR0 / 1e19:.2f} (R), {neL0 / 1e19:.2f} (L) e19",
        f"PML          : {px}/{py}/{pz} ячеек ({px * dx * 1e3:.2f}/{py * dx * 1e3:.2f}/"
        f"{pz * dx * 1e3:.2f} мм)",
        f"Источник     : x = {params.src_x} яч. ({params.src_x * dx * 1e2:.2f} см)",
        f"Угол пучка   : полоид. {cfg['source'].get('poloidal_angle_deg', 0.0):+.1f}°, "
        f"тороид. {cfg['source'].get('toroidal_angle_deg', 0.0):+.1f}°",
        f"Оценка VRAM  : ~{n_cells * 64 / 1e6:.0f} МБ",
        f"Оценка счёта : ~{n_cells * params.n_steps / 105e6:.1f} с при 105 млн яч./с",
    ]
    return "\n".join(lines)


def miller_boundary(machine, n=361):
    """Граница плазмы в приближении Миллера: массивы ``R(θ)``, ``Z(θ)`` (м).

    ``R = R0 + a·cos(θ + asin(δ)·sin θ)``, ``Z = κ·a·sin θ``; параметры берутся
    из секции ``[machine]`` (``R0``, ``a``, ``kappa``, ``delta``).
    """
    theta = np.linspace(0.0, 2.0 * np.pi, n)
    R = machine["R0"] + machine["a"] * np.cos(
        theta + np.arcsin(machine["delta"]) * np.sin(theta))
    Z = machine["kappa"] * machine["a"] * np.sin(theta)
    return R, Z


def _draw_geometry_stub(ax, note):
    """Заглушка на панели геометрии: сообщение вместо картинки."""
    ax.set_axis_off()
    ax.text(0.5, 0.5, note, ha="center", va="center", transform=ax.transAxes,
            fontsize=11, color="0.35")


def _draw_plasma_geometry(ax, cfg):
    """Полоидальное сечение (R–Z, м): граница плазмы, ось, рамка бокса."""
    machine = cfg["machine"]
    R_b, Z_b = miller_boundary(machine)
    ax.plot(R_b, Z_b, color="tab:blue", lw=1.5, label="граница плазмы")
    ax.plot([machine["R0"]], [0.0], marker="+", color="tab:red", markersize=12,
            markeredgewidth=1.6, label="магнитная ось")

    physics = resolve_physics(cfg)
    dx = (C / physics["freq"]) / physics["cells_per_wavelength"]
    Lx, Ly = cfg["grid"]["Nx"] * dx, cfg["grid"]["Ny"] * dx
    geometry = cfg.get("geometry") or {}
    r_start = geometry.get("R_start", machine["R0"])
    z_start = geometry.get("Z_start", 0.0)
    ax.add_patch(Rectangle((r_start, z_start - Ly / 2.0), Lx, Ly,
                           fill=False, ec="k", lw=1.6, label="бокс"))
    ax.annotate(f"бокс {Lx * 1e2:.1f}×{Ly * 1e2:.1f} см",
                xy=(r_start + Lx, z_start), xytext=(10, 12),
                textcoords="offset points", fontsize=8,
                arrowprops=dict(arrowstyle="-", color="0.5", lw=0.8))

    ax.set_xlabel("R, м")
    ax.set_ylabel("Z, м")
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="upper right")


def draw_geometry(fig, cfg, variant=GEOMETRY_VARIANTS[0], config_label=""):
    """Рисует полоидальное сечение установки в существующую ``fig`` (очищая её).

    Реализован вариант ``GEOMETRY_VARIANTS[0]`` («Плазма»): граница плазмы
    (Миллер), магнитная ось и рамка бокса по ``[geometry]`` + ``[grid]``.
    Остальные варианты — заглушки; конфиг без ``[machine]`` тоже даёт заглушку.
    """
    fig.clear()
    tail = meta(cfg)["title"] or config_label
    head = f"Геометрия: {variant}"
    fig.suptitle(f"{head} — {tail}" if tail else head, fontsize=13)
    ax = fig.add_subplot(111)
    if variant != GEOMETRY_VARIANTS[0]:
        _draw_geometry_stub(
            ax, f"«{variant}» — заглушка: что рисовать, решим позже")
    elif "machine" not in cfg:
        _draw_geometry_stub(
            ax, "Нет установки: в конфиге нет секции [machine]")
    else:
        _draw_plasma_geometry(ax, cfg)
    return fig


def draw_config(fig, cfg, config_label="", show_absorber_heatmap=False):
    """Рисует все панели в существующую ``fig`` (очищая её).

    При ``show_absorber_heatmap`` поглотитель на обеих схемах бокса (X–Z и X–Y)
    рисуется тепловой картой маски; иначе — схематичной штриховкой.
    """
    params = prepare(cfg)
    physics = resolve_physics(cfg)

    dx, Nx, Ny, Nz = params.dx, params.Nx, params.Ny, params.Nz
    x = np.arange(Nx) * dx
    y = (np.arange(Ny) - Ny / 2.0) * dx
    z = (np.arange(Nz) - Nz / 2.0) * dx

    ne = params.ne[:, 0, 0]
    B0x = physics["b0"] / (1.0 + physics["b0_grad"] * x)
    neO = o_mode_cutoff_density(params.freq)
    neR, neL = x_mode_cutoff_densities(params.freq, B0x)
    neR = np.where(np.asarray(B0x) * E_CHARGE / M_E < 2.0 * math.pi * params.freq, neR, np.nan)

    fig.clear()
    # Заголовок дашборда: описание расчёта из [meta].title (если задано)
    title = meta(cfg)["title"]
    fig.suptitle(f"{title} — {config_label}" if title
                 else f"Параметры расчёта: {config_label}", fontsize=13)
    gs = fig.add_gridspec(2, 3)

    # 1. Схема бокса (X–Z)
    ax = fig.add_subplot(gs[0, 0])
    Lx, Lz = Nx * dx, Nz * dx
    Lx_cm, Lz_cm = Lx * 1e2, Lz * 1e2
    px, py, pz = _pml_width(cfg)
    pwx, pwz = px * dx * 1e2, pz * dx * 1e2
    ax.add_patch(Rectangle((0, -Lz_cm / 2), Lx_cm, Lz_cm, fill=False, ec="k", lw=1.5,
                           zorder=2))
    if show_absorber_heatmap:
        _draw_mask_heatmap(fig, ax, params.damping_mask[:, Ny // 2, :],
                           [0, Lx_cm, -Lz_cm / 2, Lz_cm / 2])
    else:
        bands = []
        if pwx > 0:
            bands += [(0, -Lz_cm / 2, pwx, Lz_cm), (Lx_cm - pwx, -Lz_cm / 2, pwx, Lz_cm)]
        if pwz > 0:
            bands += [(0, -Lz_cm / 2, Lx_cm, pwz), (0, Lz_cm / 2 - pwz, Lx_cm, pwz)]
        for rx, ry, rw, rh in bands:
            ax.add_patch(Rectangle((rx, ry), rw, rh, facecolor="0.88", edgecolor="0.5",
                                   hatch="///", lw=0.4, zorder=1))
    ax.axvline(params.src_x * dx * 1e2, color="tab:red", ls="--", lw=1.5,
               label="источник", zorder=2)
    ax.annotate("", xy=(Lx_cm * 0.9, -Lz_cm * 0.28), xytext=(Lx_cm * 0.9, Lz_cm * 0.28),
                arrowprops=dict(arrowstyle="->", color="tab:blue"))
    ax.text(Lx_cm * 0.82, 0, "B0 ∥ Z", color="tab:blue", rotation=90,
            va="center", ha="center", fontsize=9)
    # Ось пучка: в плоскости X–Z видно только тороидальный наклон
    _draw_beam_axis(ax, params.src_x * dx * 1e2,
                    cfg["source"].get("toroidal_angle_deg", 0.0),
                    Lx_cm * 0.92, Lz_cm * 0.45)
    ax.set_title("Схема бокса (X–Z)")
    ax.set_xlabel("x, см")
    ax.set_ylabel("z, см")
    ax.set_xlim(-Lx_cm * 0.05, Lx_cm * 1.05)
    ax.set_ylim(-Lz_cm * 0.6, Lz_cm * 0.6)
    ax.legend(fontsize=8, loc="upper right")

    # 2. Профиль плотности и отсечки: цвета и подписи кривых берутся из уровней
    # контуров, если те совпали с плотностью отсечки (см. _cutoff_style)
    ax = fig.add_subplot(gs[0, 1])
    levels = contour_levels(cfg)
    neR0, neL0 = float(neR[0]), float(neL[0])  # отсечки на внутреннем крае (x = 0)
    colorO, labelO = _cutoff_style(levels, neO, "tab:orange", "O-мода")
    colorR, labelR = _cutoff_style(levels, neR0, "tab:green", "X-мода R")
    colorL, labelL = _cutoff_style(levels, neL0, "tab:purple", "X-мода L")
    ax.plot(x * 1e2, ne / 1e19, "k", lw=1.5, label="ne(x)")
    ax.axhline(neO / 1e19, color=colorO, ls=":", label=labelO)
    ax.plot(x * 1e2, neR / 1e19, color=colorR, ls="--", label=labelR)
    ax.plot(x * 1e2, neL / 1e19, color=colorL, ls="--", label=labelL)
    for curve, level, color in ((ne, neO, colorO),
                                (ne, neR, colorR),
                                (ne, neL, colorL)):
        for xc in _crossings(x, curve, level):
            ax.plot(xc * 1e2, np.interp(xc, x, ne) / 1e19, "o", color=color, ms=5)
    ax.set_title("Плотность и отсечки")
    ax.set_xlabel("x, см")
    ax.set_ylabel("ne, 1e19 м⁻³")
    ax.legend(fontsize=8)

    # 3. Профиль B0(x)
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(x * 1e2, B0x, color="tab:blue")
    ax.set_title("Магнитное поле B0_z(x)")
    ax.set_xlabel("x, см")
    ax.set_ylabel("B0, Тл")

    # 4. Профиль пучка источника
    ax = fig.add_subplot(gs[1, 1])
    # Однослойная ось (Nz = 1 в честном 2D) даёт совпадающие границы extent —
    # imshow на это ругается, поэтому расширяем такую ось на полшага.
    y0, y1 = y[0] * 1e2, y[-1] * 1e2
    z0, z1 = z[0] * 1e2, z[-1] * 1e2
    half_cell = 0.5 * dx * 1e2
    if y0 == y1:
        y0, y1 = y0 - half_cell, y1 + half_cell
    if z0 == z1:
        z0, z1 = z0 - half_cell, z1 + half_cell
    im = ax.imshow(params.src_profile, origin="lower", aspect="auto",
                   extent=[y0, y1, z0, z1], cmap="viridis")
    ax.set_title("Пучок источника src_profile(y,z)")
    ax.set_xlabel("y, см")
    ax.set_ylabel("z, см")
    fig.colorbar(im, ax=ax, fraction=0.046)

    # 5. Схема бокса (X–Y)
    ax = fig.add_subplot(gs[1, 0])
    Ly_cm = Ny * dx * 1e2
    pwx, pwy = px * dx * 1e2, py * dx * 1e2
    ax.add_patch(Rectangle((0, -Ly_cm / 2), Lx_cm, Ly_cm, fill=False, ec="k", lw=1.5,
                           zorder=2))
    if show_absorber_heatmap:
        _draw_mask_heatmap(fig, ax, params.damping_mask[:, :, Nz // 2],
                           [0, Lx_cm, -Ly_cm / 2, Ly_cm / 2])
    else:
        bands = []
        if pwx > 0:
            bands += [(0, -Ly_cm / 2, pwx, Ly_cm), (Lx_cm - pwx, -Ly_cm / 2, pwx, Ly_cm)]
        if pwy > 0:
            bands += [(0, -Ly_cm / 2, Lx_cm, pwy), (0, Ly_cm / 2 - pwy, Lx_cm, pwy)]
        for rx, ry, rw, rh in bands:
            ax.add_patch(Rectangle((rx, ry), rw, rh, facecolor="0.88", edgecolor="0.5",
                                   hatch="///", lw=0.4, zorder=1))
    ax.axvline(params.src_x * dx * 1e2, color="tab:red", ls="--", lw=1.5,
               label="источник", zorder=2)
    ax.text(Lx_cm * 0.85, 0, "B0 ∥ Z (⊙)", color="tab:blue", rotation=90,
            va="center", ha="center", fontsize=9)
    # Ось пучка: в плоскости X–Y видно только полоидальный наклон
    angle_p = cfg["source"].get("poloidal_angle_deg", 0.0)
    sx_cm = params.src_x * dx * 1e2
    _draw_beam_axis(ax, sx_cm, angle_p, Lx_cm * 0.92, Ly_cm * 0.45)
    if abs(angle_p) > 1e-9:
        # Подпись у начала стрелки (в вершине угла), в секторе между осью x и
        # лучом — как принято обозначать угол.
        th = math.radians(angle_p)
        r = 0.20 * Ly_cm
        ax.text(sx_cm + r * math.cos(th / 2.0), r * math.sin(th / 2.0),
                f"θ_p = {angle_p:+.1f}°", color="tab:red", fontsize=9,
                ha="left", va="center", clip_on=True,
                bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85))
    ax.set_title("Схема бокса (X–Y)")
    ax.set_xlabel("x, см")
    ax.set_ylabel("y, см")
    ax.set_xlim(-Lx_cm * 0.05, Lx_cm * 1.05)
    ax.set_ylim(-Ly_cm * 0.6, Ly_cm * 0.6)
    ax.legend(fontsize=8, loc="upper right")

    # 6. Текстовая сводка
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    ax.text(0.0, 1.0, _summary_text(cfg, params, config_label), va="top", ha="left",
            family="monospace", fontsize=9, transform=ax.transAxes)

    return fig


def build_figure(cfg, config_label="", show_absorber_heatmap=False):
    """Создаёт новую фигуру по конфигурации (без GUI — для тестов/сохранения)."""
    fig = Figure(figsize=(15, 9), constrained_layout=True)
    draw_config(fig, cfg, config_label, show_absorber_heatmap=show_absorber_heatmap)
    return fig


def build_geometry_figure(cfg, variant=GEOMETRY_VARIANTS[0], config_label=""):
    """Создаёт фигуру геометрии без GUI (для тестов/сохранения)."""
    fig = Figure(figsize=(9, 9), constrained_layout=True)
    draw_geometry(fig, cfg, variant, config_label)
    return fig


def _available_configs():
    """Идентификаторы доступных прогонов (``<setup>/<имя>``)."""
    return available_configs()


class ConfigViewer:
    """Приложение Tkinter: выбор конфига, дашборд параметров и геометрия."""

    def __init__(self, config_name):
        import tkinter as tk
        from tkinter import messagebox, ttk

        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

        self._tk = tk
        self._messagebox = messagebox
        self._fig = Figure(figsize=(15, 9), constrained_layout=True)
        self._geom_fig = Figure(figsize=(9, 9), constrained_layout=True)

        self.root = tk.Tk()
        self.root.title("plasma_fdtd3d — параметры расчёта")

        top = tk.Frame(self.root)
        top.pack(side=tk.TOP, fill=tk.X)
        self._groups = grouped_configs()
        setup0, run0 = select_address(config_name)
        tk.Label(top, text="Модель:").pack(side=tk.LEFT, padx=(6, 2))
        self._setup_var = tk.StringVar(value=setup0)
        setup_combo = ttk.Combobox(top, textvariable=self._setup_var, state="readonly",
                                   width=14, values=[s for s, _ in self._groups])
        setup_combo.pack(side=tk.LEFT)
        setup_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_setup())
        tk.Label(top, text="Прогон:").pack(side=tk.LEFT, padx=(6, 2))
        self._run_var = tk.StringVar(value=run0)
        self._run_combo = ttk.Combobox(top, textvariable=self._run_var,
                                       state="readonly", width=28,
                                       values=self._runs_of(setup0))
        self._run_combo.pack(side=tk.LEFT)
        self._run_combo.bind("<<ComboboxSelected>>", lambda _e: self.load())
        tk.Button(top, text="Обновить", command=self.load).pack(side=tk.LEFT, padx=6)
        self._heatmap_var = tk.BooleanVar(value=False)
        tk.Checkbutton(top, text="Поглотитель тепловой картой",
                       variable=self._heatmap_var, command=self.load).pack(side=tk.LEFT, padx=6)
        self._status = tk.Label(top, text="", anchor="w")
        self._status.pack(side=tk.LEFT, padx=8)

        notebook = ttk.Notebook(self.root)
        notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Вкладка «Параметры» — прежний дашборд
        params_tab = tk.Frame(notebook)
        notebook.add(params_tab, text="Параметры")
        self._canvas = FigureCanvasTkAgg(self._fig, master=params_tab)
        self._canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(self._canvas, params_tab)
        toolbar.update()

        # Вкладка «Геометрия» — полоидальное сечение установки (R–Z)
        geom_tab = tk.Frame(notebook)
        notebook.add(geom_tab, text="Геометрия")
        geom_bar = tk.Frame(geom_tab)
        geom_bar.pack(side=tk.TOP, fill=tk.X)
        tk.Label(geom_bar, text="Вариант:").pack(side=tk.LEFT, padx=(6, 2))
        self._geom_var = tk.StringVar(value=GEOMETRY_VARIANTS[0])
        geom_combo = ttk.Combobox(geom_bar, textvariable=self._geom_var,
                                  state="readonly", width=24,
                                  values=list(GEOMETRY_VARIANTS))
        geom_combo.pack(side=tk.LEFT, padx=4)
        geom_combo.bind("<<ComboboxSelected>>", lambda _e: self.load())
        self._geom_canvas = FigureCanvasTkAgg(self._geom_fig, master=geom_tab)
        self._geom_canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        geom_toolbar = NavigationToolbar2Tk(self._geom_canvas, geom_tab)
        geom_toolbar.update()

        self.load()

    def _runs_of(self, setup):
        for name, runs in self._groups:
            if name == setup:
                return runs
        return []

    def _on_setup(self):
        runs = self._runs_of(self._setup_var.get())
        self._run_combo.configure(values=runs)
        self._run_var.set(runs[0] if runs else "")
        self.load()

    def load(self):
        name = f"{self._setup_var.get()}/{self._run_var.get()}"
        try:
            cfg = load_config(name)
        except FileNotFoundError as exc:
            self._messagebox.showerror("Ошибка", str(exc))
            return
        draw_config(self._fig, cfg, name,
                    show_absorber_heatmap=self._heatmap_var.get())
        self._canvas.draw()
        draw_geometry(self._geom_fig, cfg, self._geom_var.get(), name)
        self._geom_canvas.draw()
        self._status.config(text=f"загружено: {resolve_config_path(name)}")

    def run(self):
        self.root.mainloop()


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="pfdtd-viz",
        description="Просмотр параметров конфигурации (Tkinter)",
    )
    parser.add_argument("config",
                        help="имя конфига в configs/ (обязательно; .toml можно опускать)")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    try:
        import tkinter  # noqa: F401
    except Exception as exc:  # pragma: no cover - зависит от окружения
        print(f"Tkinter недоступен: {exc}", file=sys.stderr)
        raise SystemExit(1)
    ConfigViewer(args.config).run()


if __name__ == "__main__":
    main()

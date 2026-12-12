"""Визуализатор параметров конфигурации (отдельный режим на Tkinter).

Запуск::

    pfdtd-viz [config]

Окно — вкладки по физике: «Профили» (``ne(x)`` с отсечками O- и X-мод,
``B0_z(x)``), «Источник» (профиль пучка), «Схемы» (бокс X–Z и X–Y,
поглотитель — штриховка либо тепловая карта по чекбоксу), «Сводка»
(текстовые параметры), «Геометрия» (полоидальное сечение установки),
«Разряд» (профили ``ne(ρ)``/``Te(ρ)``/``nu_ei(ρ)`` из ``[discharge]``) и
«Конфиг» (собранный после ``[include]`` TOML). Рисуется по разрешённой физике (с учётом ``[machine]`` / ``[geometry]``),
т.е. совпадает с тем, что реально пойдёт в расчёт. Конфиг
выбирается двумя списками: сначала связка, затем прогон внутри неё.

Без аргумента открывается первая связка и её первый прогон (как у
``pfdtd-live``). Кнопка «Открыть live» запускает ``pfdtd-live`` с текущим
конфигом отдельным процессом, без консольного окна.
"""

import argparse
import math
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .config import (available_configs, contour_levels, grouped_configs,
                     load_config, meta, resolve_config_path, resolve_physics,
                     resolve_source, select_address)
from .plasma import (E_CHARGE, EPS0, M_E, ne_profile, nu_ei, prepare,
                     te_profile)

C = 2.99792458e8

# Относительный допуск сопоставления уровня контуров с плотностью отсечки
CUTOFF_MATCH_RTOL = 0.01

# Варианты панели «Геометрия»: первый реализован, остальные — заглушки
GEOMETRY_VARIANTS = ("Плазма", "Плазма + сосуд", "Плазма + лимитер")

# Порядок панелей в прежнем общем дашборде (2×3) и ключи вкладок
PANEL_ORDER = ("box_xz", "ne", "b0", "source", "box_xy", "summary")

# Базовый заголовок окна; к нему дописывается путь открытого конфига
WINDOW_TITLE = "plasma_fdtd3d — параметры расчёта"

# Модуль-точка входа живого просмотра, запускаемого кнопкой из визарда
LIVE_MODULE = "plasma_fdtd3d.live"


def window_title(config_path=None):
    """Заголовок окна: базовый или с путём открытого конфига, если он есть."""
    return f"{WINDOW_TITLE} — {config_path}" if config_path else WINDOW_TITLE


def pythonw_executable():
    """Интерпретатор без консольного окна: ``pythonw`` рядом с текущим, если есть.

    На Windows рядом с ``python.exe`` (в том числе venv-овским) обычно лежит
    ``pythonw.exe``; запуск через него не создаёт консоль. Если его нет или
    система не Windows — возвращается ``sys.executable``.
    """
    executable = Path(sys.executable)
    if os.name == "nt":
        windowed = executable.with_name("pythonw.exe")
        if windowed.is_file():
            return str(windowed)
    return sys.executable


def live_command(config_name):
    """Команда запуска ``pfdtd-live`` с указанным конфигом отдельным процессом."""
    return [pythonw_executable(), "-m", LIVE_MODULE, str(config_name)]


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
    """Подпись установки для сводки: параметры ``[machine]``.

    У секции ``[machine]`` нет собственного имени — вариант живёт в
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
    return "—"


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
    # Профиль вдоль оси пучка (y = 0, z = 0), а не по кромке бокса.
    ne = params.ne[:, params.Ny // 2, params.Nz // 2]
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
    """Полоидальное сечение (R–Z, м): граница плазмы, ось, рамка бокса, источник."""
    machine = cfg["machine"]
    R_b, Z_b = miller_boundary(machine)
    ax.plot(R_b, Z_b, color="tab:blue", lw=1.5, label="граница плазмы")
    ax.plot([machine["R0"]], [0.0], marker="+", color="tab:red", markersize=12,
            markeredgewidth=1.6, label="магнитная ось")

    source = resolve_source(cfg)
    dx = (C / source["freq"]) / cfg["grid"]["cells_per_wavelength"]
    Lx, Ly = cfg["grid"]["Nx"] * dx, cfg["grid"]["Ny"] * dx
    geometry = cfg.get("geometry") or {}
    r_start = geometry.get("R_start", machine["R0"])
    z_start = geometry.get("Z_start", 0.0)
    sign = geometry.get("radial_sign", 1)
    r_far = r_start + sign * Lx
    ax.add_patch(Rectangle((min(r_start, r_far), z_start - Ly / 2.0), Lx, Ly,
                           fill=False, ec="k", lw=1.6, label="бокс"))
    ax.annotate(f"бокс {Lx * 1e2:.1f}×{Ly * 1e2:.1f} см",
                xy=(r_far, z_start), xytext=(10, 12),
                textcoords="offset points", fontsize=8,
                arrowprops=dict(arrowstyle="-", color="0.5", lw=0.8))

    src_x = _pml_width(cfg)[0] + cfg["source"]["offset_from_pml"]
    ax.plot([r_start + sign * src_x * dx], [z_start], marker="*", color="gold",
            markeredgecolor="darkgoldenrod", markeredgewidth=0.6, markersize=9,
            linestyle="none", label="источник", zorder=5)

    ax.set_xlabel("R, м")
    ax.set_ylabel("Z, м")
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="upper right")


def draw_geometry(fig, cfg, variant=GEOMETRY_VARIANTS[0], config_label="",
                  with_summary=False, params=None):
    """Рисует полоидальное сечение установки в существующую ``fig`` (очищая её).

    Реализован вариант ``GEOMETRY_VARIANTS[0]`` («Плазма»): граница плазмы
    (Миллер), магнитная ось, рамка бокса по ``[geometry]`` + ``[grid]`` и
    золотистая звёздочка в месте источника.
    Остальные варианты — заглушки; конфиг без ``[machine]`` тоже даёт заглушку.
    При ``with_summary=True`` справа добавляется текстовая сводка (как на прежней
    вкладке «Сводка»); ``params`` — заранее посчитанный ``prepare()``, чтобы не
    считать дважды.
    """
    fig.clear()
    tail = meta(cfg)["title"] or config_label
    head = f"Геометрия: {variant}"
    fig.suptitle(f"{head} — {tail}" if tail else head, fontsize=13)
    if with_summary:
        gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1])
        ax = fig.add_subplot(gs[0, 0])
        ax_sum = fig.add_subplot(gs[0, 1])
    else:
        ax = fig.add_subplot(111)
        ax_sum = None
    if variant != GEOMETRY_VARIANTS[0]:
        _draw_geometry_stub(
            ax, f"«{variant}» — заглушка: что рисовать, решим позже")
    elif "machine" not in cfg:
        _draw_geometry_stub(
            ax, "Нет установки: в конфиге нет секции [machine]")
    else:
        _draw_plasma_geometry(ax, cfg)
    if ax_sum is not None:
        if params is None:
            params = prepare(cfg)
        _panel_summary(ax_sum, cfg, SimpleNamespace(params=params), config_label, False)
    return fig


def _field_data(cfg, params=None):
    """Общие для панелей массивы и скаляры (считаются один раз на фигуру)."""
    if params is None:
        params = prepare(cfg)
    physics = resolve_physics(cfg)
    dx = params.dx
    x = np.arange(params.Nx) * dx
    y = (np.arange(params.Ny) - params.Ny / 2.0) * dx
    z = (np.arange(params.Nz) - params.Nz / 2.0) * dx
    # Профиль вдоль оси пучка (y = 0, z = 0), а не по кромке бокса.
    ne = params.ne[:, params.Ny // 2, params.Nz // 2]
    B0x = physics["b0"] / (1.0 + physics["b0_grad"] * x)
    neO = o_mode_cutoff_density(params.freq)
    neR, neL = x_mode_cutoff_densities(params.freq, B0x)
    neR = np.where(np.asarray(B0x) * E_CHARGE / M_E < 2.0 * math.pi * params.freq,
                   neR, np.nan)
    return SimpleNamespace(params=params, physics=physics, dx=dx, x=x, y=y, z=z,
                           ne=ne, B0x=B0x, neO=neO, neR=neR, neL=neL)


def _panel_box_xz(ax, cfg, d, config_label, show_absorber_heatmap):
    """Панель схемы бокса (X–Z): рамка, поглотитель, источник, ось пучка."""
    params = d.params
    dx, Nx, Ny, Nz = params.dx, params.Nx, params.Ny, params.Nz
    Lx, Lz = Nx * dx, Nz * dx
    Lx_cm, Lz_cm = Lx * 1e2, Lz * 1e2
    px, py, pz = _pml_width(cfg)
    pwx, pwz = px * dx * 1e2, pz * dx * 1e2
    ax.add_patch(Rectangle((0, -Lz_cm / 2), Lx_cm, Lz_cm, fill=False, ec="k", lw=1.5,
                           zorder=2))
    if show_absorber_heatmap:
        _draw_mask_heatmap(ax.figure, ax, params.damping_mask[:, Ny // 2, :],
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


def _panel_ne(ax, cfg, d, config_label, show_absorber_heatmap):
    """Панель профиля плотности с отсечками O- и X-мод."""
    x, ne = d.x, d.ne
    levels = contour_levels(cfg)
    neR0, neL0 = float(d.neR[0]), float(d.neL[0])  # отсечки на внутреннем крае (x = 0)
    colorO, labelO = _cutoff_style(levels, d.neO, "tab:orange", "O-мода")
    colorR, labelR = _cutoff_style(levels, neR0, "tab:green", "X-мода R")
    colorL, labelL = _cutoff_style(levels, neL0, "tab:purple", "X-мода L")
    ax.plot(x * 1e2, ne / 1e19, "k", lw=1.5, label="ne(x)")
    ax.axhline(d.neO / 1e19, color=colorO, ls=":", label=labelO)
    ax.plot(x * 1e2, d.neR / 1e19, color=colorR, ls="--", label=labelR)
    ax.plot(x * 1e2, d.neL / 1e19, color=colorL, ls="--", label=labelL)
    for curve, level, color in ((ne, d.neO, colorO),
                                (ne, d.neR, colorR),
                                (ne, d.neL, colorL)):
        for xc in _crossings(x, curve, level):
            ax.plot(xc * 1e2, np.interp(xc, x, ne) / 1e19, "o", color=color, ms=5)
    ax.set_title("Плотность и отсечки")
    ax.set_xlabel("x, см")
    ax.set_ylabel("ne, 1e19 м⁻³")
    ax.legend(fontsize=8)


def _panel_b0(ax, cfg, d, config_label, show_absorber_heatmap):
    """Панель профиля магнитного поля ``B0_z(x)``."""
    ax.plot(d.x * 1e2, d.B0x, color="tab:blue")
    ax.set_title("Магнитное поле B0_z(x)")
    ax.set_xlabel("x, см")
    ax.set_ylabel("B0, Тл")


def _panel_source(ax, cfg, d, config_label, show_absorber_heatmap):
    """Панель профиля пучка источника ``src_profile(y,z)``."""
    params, dx = d.params, d.dx
    # Однослойная ось (Nz = 1 в честном 2D) даёт совпадающие границы extent —
    # imshow на это ругается, поэтому расширяем такую ось на полшага.
    y0, y1 = d.y[0] * 1e2, d.y[-1] * 1e2
    z0, z1 = d.z[0] * 1e2, d.z[-1] * 1e2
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
    ax.figure.colorbar(im, ax=ax, fraction=0.046)


def _panel_box_xy(ax, cfg, d, config_label, show_absorber_heatmap):
    """Панель схемы бокса (X–Y): рамка, поглотитель, источник, угол пучка."""
    params = d.params
    dx, Nx, Ny, Nz = params.dx, params.Nx, params.Ny, params.Nz
    Lx_cm = Nx * dx * 1e2
    Ly_cm = Ny * dx * 1e2
    px, py, pz = _pml_width(cfg)
    pwx, pwy = px * dx * 1e2, py * dx * 1e2
    ax.add_patch(Rectangle((0, -Ly_cm / 2), Lx_cm, Ly_cm, fill=False, ec="k", lw=1.5,
                           zorder=2))
    if show_absorber_heatmap:
        _draw_mask_heatmap(ax.figure, ax, params.damping_mask[:, :, Nz // 2],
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


def _panel_summary(ax, cfg, d, config_label, show_absorber_heatmap):
    """Панель текстовой сводки параметров."""
    ax.axis("off")
    ax.text(0.0, 1.0, _summary_text(cfg, d.params, config_label), va="top", ha="left",
            family="monospace", fontsize=9, transform=ax.transAxes)


PANEL_DRAW = {
    "box_xz": _panel_box_xz,
    "ne": _panel_ne,
    "b0": _panel_b0,
    "source": _panel_source,
    "box_xy": _panel_box_xy,
    "summary": _panel_summary,
}


def _tab_suptitle(cfg, config_label, prefix):
    """Заголовок вкладки: ``<prefix>: <[meta].title или адрес>``."""
    tail = meta(cfg)["title"] or config_label
    return f"{prefix}: {tail}" if tail else prefix


def draw_config(fig, cfg, config_label="", show_absorber_heatmap=False,
                panels=None, cols=3, suptitle=None, params=None):
    """Рисует выбранные панели в существующую ``fig`` (очищая её).

    ``panels`` — подмножество ``PANEL_ORDER``; по умолчанию все шесть в сетке
    2×3 (прежний общий дашборд). ``cols`` задаёт число колонок, ``suptitle``
    переопределяет заголовок, ``params`` — заранее посчитанный ``prepare()``.
    """
    d = _field_data(cfg, params)
    fig.clear()
    if suptitle is None:
        title = meta(cfg)["title"]
        suptitle = (f"{title} — {config_label}" if title
                    else f"Параметры расчёта: {config_label}")
    fig.suptitle(suptitle, fontsize=13)
    keys = list(panels) if panels is not None else list(PANEL_ORDER)
    rows = max(1, math.ceil(len(keys) / cols))
    gs = fig.add_gridspec(rows, cols)
    for i, key in enumerate(keys):
        ax = fig.add_subplot(gs[i // cols, i % cols])
        PANEL_DRAW[key](ax, cfg, d, config_label, show_absorber_heatmap)
    return fig


def draw_profiles(fig, cfg, config_label="", params=None):
    """Вкладка «Профили»: ``ne(x)`` с отсечками и ``B0_z(x)``."""
    return draw_config(fig, cfg, config_label, panels=("ne", "b0"), cols=2,
                       suptitle=_tab_suptitle(cfg, config_label, "Профили плазмы"),
                       params=params)


def draw_source(fig, cfg, config_label="", params=None):
    """Вкладка «Источник»: профиль пучка ``src_profile(y,z)``."""
    return draw_config(fig, cfg, config_label, panels=("source",), cols=1,
                       suptitle=_tab_suptitle(cfg, config_label, "Источник"),
                       params=params)


def draw_schematics(fig, cfg, config_label="", show_absorber_heatmap=False, params=None):
    """Вкладка «Схемы»: бокс X–Z, X–Y и профиль пучка источника."""
    return draw_config(fig, cfg, config_label,
                       panels=("box_xz", "box_xy", "source"), cols=3,
                       suptitle=_tab_suptitle(cfg, config_label,
                                              "Схемы бокса и источник"),
                       show_absorber_heatmap=show_absorber_heatmap, params=params)


def draw_summary(fig, cfg, config_label="", params=None):
    """Вкладка «Сводка»: текстовые параметры расчёта."""
    return draw_config(fig, cfg, config_label, panels=("summary",), cols=1,
                       suptitle=_tab_suptitle(cfg, config_label, "Сводка"),
                       params=params)


def _discharge_summary(discharge):
    """Текстовые строки сводки разряда для вкладки «Разряд»."""
    if discharge.get("ne_rho") is not None:
        rep = f"ne: таблица ({len(discharge['ne_rho'])} узлов)"
    else:
        rep = "ne: аналитика"
    lines = ["Разряд", "──────"]
    if discharge.get("name"):
        lines.append(f"Имя     : {discharge['name']}")
    if "Ip" in discharge:
        lines.append(f"Ip      : {discharge['Ip']:g} МА")
    if "Zeff" in discharge:
        lines.append(f"Zeff    : {discharge['Zeff']:g}")
    if "lnLambda" in discharge:
        lines.append(f"lnΛ     : {discharge['lnLambda']:g}")
    lines.append(f"Профиль : {rep}")
    if discharge.get("ne0") is not None:
        lines.append(f"ne0     : {discharge['ne0'] / 1e19:.2f} e19 м⁻³")
    if discharge.get("ne_edge") is not None:
        lines.append(f"ne_edge : {discharge['ne_edge'] / 1e19:.2f} e19 м⁻³")
    if "Te0" in discharge:
        lines.append(f"Te0     : {discharge['Te0'] / 1e3:.2f} кэВ")
    if "Te_edge" in discharge:
        lines.append(f"Te_edge : {discharge['Te_edge']:g} эВ")
    return "\n".join(lines)


def draw_discharge(fig, cfg, config_label="", params=None):
    """Вкладка «Разряд»: профили ``ne(ρ)``, ``Te(ρ)`` и ``nu_ei(ρ)`` из ``[discharge]``.

    Нет секции ``[discharge]`` → заглушка. Таблица ne рисуется узлами и линией,
    аналитика — кривой; пунктиром помечены отсечки O- и X-мод для частоты прогона.
    ``params`` — заранее посчитанный ``prepare()`` (для ``freq``); если не
    передан, конфиг проверяется через ``resolve_physics`` (конфликт профиля), а
    частота берётся из ``resolve_source``.
    """
    fig.clear()
    tail = meta(cfg)["title"] or config_label
    head = "Разряд"
    fig.suptitle(f"{head} — {tail}" if tail else head, fontsize=13)
    discharge = cfg.get("discharge")
    if not discharge:
        ax = fig.add_subplot(111)
        ax.set_axis_off()
        ax.text(0.5, 0.5, "Разряд не задан: в конфиге нет секции [discharge]",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=11, color="0.35")
        return fig

    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.2, 1.0])
    ax_ne = fig.add_subplot(gs[0, 0])
    ax_te = fig.add_subplot(gs[0, 1])
    ax_txt = fig.add_subplot(gs[0, 2])
    ax_txt.set_axis_off()

    rho = np.linspace(0.0, 1.0, 200)
    ne = ne_profile(discharge, rho)
    ax_ne.plot(rho, ne / 1e19, color="tab:blue", lw=1.6, label="ne(ρ)")
    if discharge.get("ne_rho") is not None:
        ax_ne.plot(np.asarray(discharge["ne_rho"]),
                   np.asarray(discharge["ne_values"]) / 1e19,
                   "o", ms=3, color="tab:blue", alpha=0.5, label="узлы таблицы")
    if params is not None:
        freq = params.freq
    else:
        resolve_physics(cfg)  # проверка конфига: конфликт [physics] / [discharge]
        freq = resolve_source(cfg)["freq"]
    ax_ne.axhline(o_mode_cutoff_density(freq) / 1e19, ls="--", color="tab:orange",
                  lw=1.0, label=f"O-отсечка {freq / 1e9:.0f} ГГц")
    b0 = cfg.get("machine", {}).get("B0")
    if b0:
        ne_r, ne_l = x_mode_cutoff_densities(freq, b0)
        if math.isfinite(ne_r):
            ax_ne.axhline(ne_r / 1e19, ls=":", color="tab:red", lw=1.0,
                          label="X-отсечка R")
        if math.isfinite(ne_l) and ne_l > 0.0:
            ax_ne.axhline(ne_l / 1e19, ls=":", color="tab:green", lw=1.0,
                          label="X-отсечка L")
    ax_ne.set_title("Плотность ne(ρ)")
    ax_ne.set_xlabel("ρ (метка потока)")
    ax_ne.set_ylabel("ne, 1e19 м⁻³")
    ax_ne.set_xlim(0.0, 1.0)
    ax_ne.legend(fontsize=8, loc="best")

    te = te_profile(discharge, rho)
    if te is not None:
        ax_te.plot(rho, te / 1e3, color="tab:red", lw=1.6)
        ax_te.set_title("Te(ρ) и ν_ei(ρ)")
        ax_te.set_xlabel("ρ (метка потока)")
        ax_te.set_ylabel("Te, кэВ", color="tab:red")
        ax_te.set_xlim(0.0, 1.0)
        ax_nu = ax_te.twinx()
        ax_nu.plot(rho, nu_ei(ne, te, discharge.get("Zeff", 1.0),
                              discharge.get("lnLambda", 15.0)),
                   color="tab:green", lw=1.4)
        ax_nu.set_ylabel("ν_ei, с⁻¹", color="tab:green")
        ax_nu.set_yscale("log")
    else:
        ax_te.set_axis_off()
        ax_te.text(0.5, 0.5, "Te не задан", ha="center", va="center",
                   transform=ax_te.transAxes, fontsize=10, color="0.35")

    ax_txt.text(0.0, 1.0, _discharge_summary(discharge), ha="left", va="top",
                transform=ax_txt.transAxes, fontsize=9, family="monospace")
    return fig


def draw_error(fig, message, config_label=""):
    """Рисует вкладку-заглушку с текстом ошибки (конфиг не сошёлся)."""
    fig.clear()
    head = "Ошибка конфигурации"
    fig.suptitle(f"{head} — {config_label}" if config_label else head,
                 fontsize=13, color="firebrick")
    ax = fig.add_subplot(111)
    ax.set_axis_off()
    # Переносим каждую строку отдельно, чтобы не схлопывать абзацы и список.
    text = "\n".join(textwrap.fill(line, 72) for line in str(message).splitlines())
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes,
            fontsize=11, color="firebrick")
    return fig


def build_figure(cfg, config_label="", show_absorber_heatmap=False):
    """Создаёт общую фигуру 2×3 по конфигурации (без GUI — для тестов/сохранения)."""
    fig = Figure(figsize=(15, 9), constrained_layout=True)
    draw_config(fig, cfg, config_label, show_absorber_heatmap=show_absorber_heatmap)
    return fig


def build_profiles_figure(cfg, config_label=""):
    """Создаёт фигуру вкладки «Профили» без GUI."""
    fig = Figure(figsize=(12, 6), constrained_layout=True)
    draw_profiles(fig, cfg, config_label)
    return fig


def build_source_figure(cfg, config_label=""):
    """Создаёт фигуру вкладки «Источник» без GUI."""
    fig = Figure(figsize=(7, 6), constrained_layout=True)
    draw_source(fig, cfg, config_label)
    return fig


def build_schematics_figure(cfg, config_label="", show_absorber_heatmap=False):
    """Создаёт фигуру вкладки «Схемы» без GUI."""
    fig = Figure(figsize=(16, 6), constrained_layout=True)
    draw_schematics(fig, cfg, config_label, show_absorber_heatmap=show_absorber_heatmap)
    return fig


def build_summary_figure(cfg, config_label=""):
    """Создаёт фигуру вкладки «Сводка» без GUI."""
    fig = Figure(figsize=(8, 7), constrained_layout=True)
    draw_summary(fig, cfg, config_label)
    return fig


def build_discharge_figure(cfg, config_label=""):
    """Создаёт фигуру вкладки «Разряд» без GUI (для тестов/сохранения)."""
    fig = Figure(figsize=(15, 6), constrained_layout=True)
    draw_discharge(fig, cfg, config_label)
    return fig


def build_geometry_figure(cfg, variant=GEOMETRY_VARIANTS[0], config_label="",
                          with_summary=False):
    """Создаёт фигуру геометрии без GUI (для тестов/сохранения)."""
    fig = Figure(figsize=(14, 8) if with_summary else (9, 9),
                 constrained_layout=True)
    draw_geometry(fig, cfg, variant, config_label, with_summary=with_summary)
    return fig


def _toml_value(value):
    """Значение в синтаксисе TOML (скаляры, массивы, инлайн-таблицы)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        escaped = (value.replace("\\", "\\\\").replace('"', '\\"')
                   .replace("\n", "\\n").replace("\r", "\\r")
                   .replace("\t", "\\t"))
        return f'"{escaped}"'
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{k} = {_toml_value(v)}"
                                for k, v in value.items()) + " }"
    return repr(value)


def config_dump(cfg):
    """Собранный конфиг (после ``[include]``) в виде текста TOML."""
    lines = []
    for section, values in cfg.items():
        if not isinstance(values, dict):
            continue
        lines.append(f"[{section}]")
        for key, value in values.items():
            if value is None:  # в TOML нет null — пропускаем
                continue
            lines.append(f"{key} = {_toml_value(value)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _available_configs():
    """Идентификаторы доступных прогонов (``<setup>/<имя>``)."""
    return available_configs()


class ConfigViewer:
    """Приложение Tkinter: выбор конфига и дашборд по вкладкам."""

    def __init__(self, config_name):
        import tkinter as tk
        from tkinter import messagebox, ttk

        from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                                       NavigationToolbar2Tk)

        self._tk = tk
        self._messagebox = messagebox
        self._FigureCanvasTkAgg = FigureCanvasTkAgg
        self._NavigationToolbar2Tk = NavigationToolbar2Tk

        self.root = tk.Tk()
        self.root.title(window_title())
        # Окно компактнее и вытянуто по горизонтали: фигуры масштабируются
        # под размер канвы, поэтому задаём размер окна явно.
        self.root.geometry("1200x700")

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
                                       state="readonly", width=42,
                                       values=self._runs_of(setup0))
        self._run_combo.pack(side=tk.LEFT)
        self._run_combo.bind("<<ComboboxSelected>>", lambda _e: self.load())
        tk.Button(top, text="Обновить", command=self.load).pack(side=tk.LEFT, padx=6)
        tk.Button(top, text="Открыть live",
                  command=self.launch_live).pack(side=tk.LEFT, padx=6)
        self._heatmap_var = tk.BooleanVar(value=False)
        tk.Checkbutton(top, text="Поглотитель тепловой картой",
                       variable=self._heatmap_var, command=self.load).pack(side=tk.LEFT, padx=6)
        notebook = ttk.Notebook(self.root)
        notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Вкладки по физике: профили, схемы (с источником), геометрия (со сводкой)
        self._profiles_fig = Figure(figsize=(14, 8), constrained_layout=True)
        self._profiles_canvas = self._add_figure_tab(notebook, "Профили",
                                                     self._profiles_fig)
        self._schematics_fig = Figure(figsize=(14, 8), constrained_layout=True)
        self._schematics_canvas = self._add_figure_tab(notebook, "Схемы",
                                                       self._schematics_fig)

        # Вкладка «Геометрия» — полоидальное сечение установки (R–Z) со сводкой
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
        self._geom_fig = Figure(figsize=(14, 8), constrained_layout=True)
        self._geom_canvas = self._add_figure_tab(geom_tab, None, self._geom_fig)

        # Вкладка «Разряд» — профили ne/Te/nu_ei из секции [discharge] (этап C)
        self._discharge_fig = Figure(figsize=(14, 8), constrained_layout=True)
        self._discharge_canvas = self._add_figure_tab(notebook, "Разряд",
                                                      self._discharge_fig)

        # Вкладка «Конфиг» — собранный после [include] TOML
        config_tab = tk.Frame(notebook)
        notebook.add(config_tab, text="Конфиг")
        self._config_text = tk.Text(config_tab, wrap="none", font=("Consolas", 9))
        cfg_scroll = tk.Scrollbar(config_tab, command=self._config_text.yview)
        self._config_text.configure(yscrollcommand=cfg_scroll.set, state="disabled")
        cfg_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self._config_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.load()

    def _add_figure_tab(self, parent, title, fig):
        """Добавляет вкладку (или использует ``parent``) с фигурой и панелью навигации."""
        tk = self._tk
        if title is None:
            tab = parent
        else:
            tab = tk.Frame(parent)
            parent.add(tab, text=title)
        canvas = self._FigureCanvasTkAgg(fig, master=tab)
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        toolbar = self._NavigationToolbar2Tk(canvas, tab)
        toolbar.update()
        return canvas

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
        try:
            params = prepare(cfg)  # считается один раз на все вкладки
        except ValueError as exc:
            self._show_error(name, cfg, exc)
            return
        draw_profiles(self._profiles_fig, cfg, name, params=params)
        self._profiles_canvas.draw()
        draw_schematics(self._schematics_fig, cfg, name,
                        show_absorber_heatmap=self._heatmap_var.get(), params=params)
        self._schematics_canvas.draw()
        draw_geometry(self._geom_fig, cfg, self._geom_var.get(), name,
                      with_summary=True, params=params)
        self._geom_canvas.draw()
        draw_discharge(self._discharge_fig, cfg, name, params=params)
        self._discharge_canvas.draw()
        self._config_text.configure(state="normal")
        self._config_text.delete("1.0", "end")
        self._config_text.insert("1.0", config_dump(cfg))
        self._config_text.configure(state="disabled")
        self.root.title(window_title(resolve_config_path(name)))

    def _show_error(self, name, cfg, exc):
        """Показывает ошибку конфига во всех вкладках, не роняя GUI."""
        message = str(exc)
        for fig, canvas in ((self._profiles_fig, self._profiles_canvas),
                            (self._schematics_fig, self._schematics_canvas),
                            (self._geom_fig, self._geom_canvas),
                            (self._discharge_fig, self._discharge_canvas)):
            draw_error(fig, message, name)
            canvas.draw()
        self._config_text.configure(state="normal")
        self._config_text.delete("1.0", "end")
        self._config_text.insert("1.0", config_dump(cfg))
        self._config_text.configure(state="disabled")
        self.root.title(window_title(resolve_config_path(name)))
        self._messagebox.showerror("Ошибка конфигурации", message)

    def launch_live(self):
        """Запускает ``pfdtd-live`` с текущим конфигом отдельным процессом."""
        setup, run = self._setup_var.get(), self._run_var.get()
        if not setup or not run:
            return
        try:
            subprocess.Popen(
                live_command(f"{setup}/{run}"),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            self._messagebox.showerror(
                "Ошибка", f"Не удалось запустить live: {exc}")

    def run(self):
        self.root.mainloop()


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="pfdtd-viz",
        description="Просмотр параметров конфигурации (Tkinter)",
    )
    parser.add_argument("config", nargs="?",
                        help="имя конфига в configs/ (по умолчанию — первый; "
                             ".toml можно опускать)")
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

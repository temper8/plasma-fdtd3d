"""Визуализация: анимация центрального среза Ey и финальный график.

Изолирована от расчёта: принимает готовые массивы и не участвует в вычислениях.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

# Исторический (при отсутствии [meta].title) предмет заголовка графиков
DEFAULT_TITLE_SUBJECT = "3D FDTD в FP32: Отражение X-моды"

# Цвета контуров плотности: по одной точке colormap на уровень, из середины
# шкалы — так линии видны и поверх красной, и поверх синей половины карты
# поля Ey (cmap ``RdBu_r``).
CONTOUR_CMAP = "viridis"
CONTOUR_COLOR_RANGE = (0.45, 0.95)


def _title_text(title, params, suffix=None):
    """Заголовок графика: ``title`` из ``[meta]`` или исторический авто-текст.

    Пустой ``title`` (ключ не задан) даёт прежний заголовок, поэтому старые
    конфиги выводят ровно то же, что и раньше. ``suffix`` (например,
    ``шаг 120``) добавляется через запятую.
    """
    text = f"{title or DEFAULT_TITLE_SUBJECT} ({params.freq / 1e9:.0f} ГГц)"
    return f"{text}, {suffix}" if suffix else text


def _final_title(title, params):
    """Заголовок финального PNG: ``[meta].title`` либо исторический с плазмой."""
    if title:
        return _title_text(title, params)
    return (f"{DEFAULT_TITLE_SUBJECT} ({params.freq / 1e9:.0f} ГГц) "
            f"от замагниченной плазмы")


def _axes(params):
    """Возвращает extent и координаты для контуров плотности (в см)."""
    Nx, Ny, dx = params.Nx, params.Ny, params.dx
    extent = [0, Nx * dx * 100, -Ny * dx * 50, Ny * dx * 50]
    contour_x = np.linspace(0, Nx * dx * 100, Nx)
    contour_y = np.linspace(-Ny * dx * 50, Ny * dx * 50, Ny)
    return extent, contour_x, contour_y


def _resolve_range(vis, *arrays):
    """Возвращает ``(vmin, vmax)`` для шкалы поля.

    Граница диапазона, равная ``0`` в секции ``[visualization]``, считается
    автоматической: она вычисляется симметрично по ``R = max|поле|`` (ноль
    остаётся центром шкалы). Каждая граница — независимо; при ``vmin = vmax = 0``
    (или отсутствии ключей) получается полный авто-диапазон ``[-R, +R]``.

    Для анимации массив ``frames`` передаётся целиком, чтобы шкала была
    одинаковой во всех кадрах и не «дрожала» во времени.
    """
    vmin = vis.get("vmin", 0)
    vmax = vis.get("vmax", 0)
    if vmin == 0 or vmax == 0:
        r = 0.0
        for arr in arrays:
            arr = np.asarray(arr)
            if arr.size:
                r = max(r, float(np.abs(arr).max()))
        if r == 0.0:  # всё поле нулевое — невырожденная шкала по умолчанию
            r = 1.0
        if vmin == 0:
            vmin = -r
        if vmax == 0:
            vmax = r
    return vmin, vmax


def _contour_levels(vis, ne_slice):
    """Уровни контуров плотности, которые реально попадают в диапазон ``ne_slice``.

    Уровень выше максимума ``ne`` (например, O-модная отсечка в боксе, где
    профиль её не достигает) пропускается: линии для него всё равно нет, а
    подпись у пустого контура не рисуется. При ``ne ≡ 0`` (вакуум) список пуст.
    """
    lo, hi = float(np.min(ne_slice)), float(np.max(ne_slice))
    return [float(lv) for lv in vis.get("contour_levels", []) if lo <= lv < hi]


def _contour_colors(levels):
    """Цвета контуров: по одному на уровень, в диапазоне ``CONTOUR_COLOR_RANGE``."""
    cmap = plt.get_cmap(CONTOUR_CMAP)
    lo, hi = CONTOUR_COLOR_RANGE
    if len(levels) == 1:
        return [cmap(0.5 * (lo + hi))]
    step = (hi - lo) / (len(levels) - 1)
    return [cmap(lo + i * step) for i in range(len(levels))]


def _draw_density_contours(ax, contour_x, contour_y, ne_slice, vis):
    """Штриховые контуры плотности с цветами и подписями; возвращает ``contour set``.

    Уровни берутся из ``[visualization].contour_levels``, внедиапазонные
    пропускаются (см. ``_contour_levels``); подпись — значение в ``1e19 м⁻³``.
    """
    levels = _contour_levels(vis, ne_slice)
    if not levels:
        return None
    cs = ax.contour(contour_x, contour_y, ne_slice.T, levels=levels,
                    colors=_contour_colors(levels), linestyles='--', linewidths=1.2)
    ax.clabel(cs, inline=True, fontsize=8, fmt=lambda v: f"{v / 1e19:.2f}e19")
    return cs


def save_animation(run_dir, frames, ne_slice, params, vis, meta, frame_every, fps):
    """Сохраняет анимацию центрального среза Ey в ``ey_animation.mp4``.

    ``vis`` — секция ``[visualization]`` (шкала, контуры), ``meta`` — секция
    ``[meta]`` (заголовок графика).
    """
    extent, contour_x, contour_y = _axes(params)
    title = meta["title"]

    vmin, vmax = _resolve_range(vis, frames)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    im = ax.imshow(frames[0].T, origin='lower', extent=extent, cmap='RdBu_r',
                   vmin=vmin, vmax=vmax, aspect='auto')
    fig.colorbar(im, ax=ax, label='Поле Ey (безразм.)')
    # Контуры плотности статичны — рисуем один раз
    _draw_density_contours(ax, contour_x, contour_y, ne_slice, vis)
    ax.set_xlabel('X (см) — направление вглубь плазмы')
    ax.set_ylabel('Y (см)')

    def frame_title(idx):
        return _title_text(title, params, suffix=f'шаг {idx * frame_every}')

    def update(idx):
        im.set_array(frames[idx].T)
        ax.set_title(frame_title(idx))
        return (im,)

    # Заголовок ставим до tight_layout, иначе он не попадает в расчёт
    # компоновки и уезжает за верхнюю границу фигуры.
    ax.set_title(frame_title(0))
    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000.0 / fps, blit=False)
    fig.tight_layout()
    path = os.path.join(run_dir, 'ey_animation.mp4')
    anim.save(path, fps=fps)
    plt.close(fig)
    return path


def plot_final(ey_slice, ne_slice, params, vis, meta, show=False, save_path=None):
    """Рисует финальный срез Ey; при ``save_path`` сохраняет PNG, при ``show`` — показывает."""
    extent, contour_x, contour_y = _axes(params)
    vmin, vmax = _resolve_range(vis, ey_slice)
    fig = plt.figure(figsize=(10, 4.5))
    plt.imshow(ey_slice.T, origin='lower', extent=extent, cmap='RdBu_r',
               vmin=vmin, vmax=vmax, aspect='auto')
    plt.colorbar(label='Поле Ey (безразм.)')
    # Контуры плотности — те же цветные линии с подписями, что и в анимации
    _draw_density_contours(plt.gca(), contour_x, contour_y, ne_slice, vis)
    plt.xlabel('X (см) — направление вглубь плазмы')
    plt.ylabel('Y (см)')
    plt.title(_final_title(meta["title"], params))
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return save_path

"""Визуализация: анимация центрального среза выбранной компоненты и финальный график.

Изолирована от расчёта: принимает готовые массивы и не участвует в вычислениях.
"""

import math
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D

from .config import AXIS_ASPECT_AUTO, normalize_axis_aspect, normalize_contour_levels

# Исторический (при отсутствии [meta].title) предмет заголовка графиков
DEFAULT_TITLE_SUBJECT = "3D FDTD в FP32: Отражение X-моды"

# Автоматические цвета контуров плотности (когда в конфиге цвет не задан): по
# одной точке colormap на уровень, из середины шкалы — так линии видны и поверх
# красной, и поверх синей половины карты поля Ey (cmap ``RdBu_r``).
CONTOUR_CMAP = "viridis"
CONTOUR_COLOR_RANGE = (0.45, 0.95)
CONTOUR_STYLE = "--"
# Легенда уровней — в углу, с фиксированным ``loc``: положение "best"
# пересчитывалось бы на каждом кадре анимации и «дрожало»
CONTOUR_LEGEND_LOC = "upper right"
CONTOUR_LEGEND_FONTSIZE = 8

# Стрелка направления пучка на графиках поля: та же ось, что на схеме бокса
# (``configviz``), — из плоскости источника вдоль ``(cos θ_p, sin θ_p)``
BEAM_ARROW_COLOR = "tab:red"
BEAM_ARROW_STYLE = "-|>"
BEAM_ARROW_ALPHA = 0.6          # полупрозрачность — чтобы не закрывать карту поля
BEAM_ARROW_SCALE = 2.0 / 3.0    # доля от полного луча (стрелка на треть короче)
BEAM_ARROW_XMAX = 0.92    # доля бокса Lx, до которой дотягивается стрелка
BEAM_ARROW_HALFY = 0.45   # предел |y| стрелки в долях Ly/2

# Геометрия холста: при ``axis_aspect`` поле фиксированной формы, поэтому холст
# подбирается под него — иначе картинка сжимается в середине, а вокруг остаются
# широкие пустые поля.
FIG_WIDTH = 9.0           # ширина холста, дюймы
FIG_HEIGHT = 4.5          # высота для режима «авто» (исторический вид)
FIG_DPI = 200             # dpi финального PNG
FIG_FIELD_WIDTH = 7.0     # ширина самой области поля, дюймы
FIG_COLORBAR = 1.1        # место под цветовую шкалу с подписью, дюймы
FIG_MARGIN_X = 0.9        # место под подпись Y (слева) и запас справа, дюймы
FIG_MARGIN_Y = 1.3        # место под заголовок и подпись X, дюймы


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


def _beam_axis(sx, angle_deg, x_max, half_y):
    """Конец отрезка оси пучка из точки ``(sx, 0)`` под углом к оси ``x`` (см).

    Луч обрезается границами панели ``x <= x_max`` и ``|y| <= half_y``, чтобы
    стрелка не выходила за оси при больших углах. Геометрия та же, что в
    ``configviz._beam_axis``.
    """
    theta = math.radians(angle_deg)
    nx, ny = math.cos(theta), math.sin(theta)
    t = (x_max - sx) / nx if nx > 1e-9 else float("inf")
    if abs(ny) > 1e-9:
        t = min(t, half_y / abs(ny))
    return sx + t * nx, t * ny


def _draw_beam_arrow(ax, params, extent):
    """Стрелка направления пучка от плоскости источника (плоскость X–Y).

    В срезе X–Y виден только полоидальный наклон ``params.theta_p``
    (тороидальный уводит пучок из плоскости). Стрелка полупрозрачная, чтобы не
    закрывать карту поля, и укорочена до ``BEAM_ARROW_SCALE`` полного луча.
    Знак: ``theta_p > 0`` — к ``+y`` (см. ``docs/numerics.md``).
    """
    sx = params.src_x * params.dx * 100.0
    ex, ey = _beam_axis(sx, math.degrees(params.theta_p),
                        extent[1] * BEAM_ARROW_XMAX,
                        extent[3] * BEAM_ARROW_HALFY)
    ax.annotate("", xy=(sx + BEAM_ARROW_SCALE * (ex - sx), BEAM_ARROW_SCALE * ey),
                xytext=(sx, 0.0),
                arrowprops=dict(arrowstyle=BEAM_ARROW_STYLE,
                                color=BEAM_ARROW_COLOR, lw=1.4,
                                alpha=BEAM_ARROW_ALPHA), zorder=4)


def _axis_aspect(vis):
    """Аргумент ``aspect`` для ``imshow`` из ``[visualization].axis_aspect``.

    ``[0, 0]`` (или отсутствие ключа) — ``"auto"``: оси растягиваются под окно
    фигуры, как исторически. Иначе из пары ``[x, y]`` получается отношение
    ``y / x``: ``[1, 1]`` — физически равные масштабы (1 см по X и по Y занимают
    одинаковую длину на экране, углы на графике честные), ``[2, 1]`` — единица X
    вдвое шире единицы Y. Применяется и к анимации, и к финальному PNG.
    """
    x, y = normalize_axis_aspect(vis.get("axis_aspect", AXIS_ASPECT_AUTO))
    if x == 0.0 and y == 0.0:
        return "auto"
    return y / x


def _figure_size(vis, extent):
    """Размер холста под ``axis_aspect``, чтобы поле занимало почти всю фигуру.

    Отношение высоты области поля к её ширине на экране равно
    ``aspect * Ly / Lx``; ширину области задаёт ``FIG_FIELD_WIDTH``, а остальное
    холста — места под цветовую шкалу и подписи. В режиме «авто» поле
    растягивается по холсту, поэтому остаётся исторический размер.
    """
    aspect = _axis_aspect(vis)
    if aspect == "auto":
        return FIG_WIDTH, FIG_HEIGHT
    ratio = aspect * (extent[3] - extent[2]) / (extent[1] - extent[0])
    return (FIG_FIELD_WIDTH + FIG_COLORBAR + FIG_MARGIN_X,
            FIG_FIELD_WIDTH * ratio + FIG_MARGIN_Y)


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
    """Уровни контуров плотности, реально попадающие в диапазон ``ne_slice``.

    Возвращает записи ``{value, color, label}`` из
    ``[visualization].contour_levels`` (см. ``config.normalize_contour_levels``).
    Уровень выше максимума ``ne`` (например, O-модная отсечка в боксе, где
    профиль её не достигает) пропускается: линии для него всё равно нет, а
    подпись у вырожденного контура не рисуется. При ``ne ≡ 0`` (вакуум) или без
    ключа список пуст.

    Записи упорядочены по возрастанию: ``matplotlib`` требует возрастающих
    уровней, и цвета он сопоставляет им по порядку.
    """
    lo, hi = float(np.min(ne_slice)), float(np.max(ne_slice))
    specs = [spec for spec in normalize_contour_levels(vis.get("contour_levels", []))
             if lo <= spec["value"] < hi]
    specs.sort(key=lambda spec: spec["value"])
    return specs


def _contour_colors(specs):
    """Цвета контуров: из записи уровня, а для пустых — из палитры ``CONTOUR_CMAP``."""
    cmap = plt.get_cmap(CONTOUR_CMAP)
    lo, hi = CONTOUR_COLOR_RANGE
    colors = [spec["color"] or None for spec in specs]
    auto = [i for i, color in enumerate(colors) if color is None]
    for k, i in enumerate(auto):
        t = 0.5 * (lo + hi) if len(auto) == 1 else lo + k * (hi - lo) / (len(auto) - 1)
        colors[i] = cmap(t)
    return colors


def _contour_label(spec):
    """Подпись уровня для легенды: ``label (значение)`` или только значение."""
    value = f"{spec['value'] / 1e19:.2f}e19"
    return f"{spec['label']} ({value})" if spec["label"] else value


def _draw_density_contours(ax, contour_x, contour_y, ne_slice, vis):
    """Штриховые контуры плотности с легендой; возвращает ``contour set``.

    Уровни, их цвета и подписи берутся из ``[visualization].contour_levels``,
    внедиапазонные пропускаются (см. ``_contour_levels``). Подписи уровней идут в
    легенду в углу, а не на линии: текст на линии разрывает её и дрожит при
    анимации.
    """
    specs = _contour_levels(vis, ne_slice)
    if not specs:
        return None
    colors = _contour_colors(specs)
    cs = ax.contour(contour_x, contour_y, ne_slice.T,
                    levels=[spec["value"] for spec in specs], colors=colors,
                    linestyles=CONTOUR_STYLE, linewidths=1.2)
    handles = [Line2D([], [], color=color, ls=CONTOUR_STYLE, lw=1.2)
               for color in colors]
    ax.legend(handles, [_contour_label(spec) for spec in specs],
              loc=CONTOUR_LEGEND_LOC, fontsize=CONTOUR_LEGEND_FONTSIZE, framealpha=0.8)
    return cs


def save_animation(run_dir, frames, ne_slice, params, vis, meta, frame_every, fps,
                   component="Ey"):
    """Сохраняет анимацию центрального среза ``component`` в ``<name>_animation.mp4``.

    ``vis`` — секция ``[visualization]`` (шкала, контуры), ``meta`` — секция
    ``[meta]`` (заголовок графика), ``component`` — имя поля (``"Ey"``, ``"Ez"``).
    """
    extent, contour_x, contour_y = _axes(params)
    title = meta["title"]

    vmin, vmax = _resolve_range(vis, frames)
    aspect = _axis_aspect(vis)
    fig, ax = plt.subplots(figsize=_figure_size(vis, extent), dpi=FIG_DPI)
    im = ax.imshow(frames[0].T, origin='lower', extent=extent, cmap='RdBu_r',
                   vmin=vmin, vmax=vmax, aspect=aspect)
    fig.colorbar(im, ax=ax, label=f'Поле {component} (безразм.)')
    # Контуры плотности (и их легенда) статичны — рисуем один раз
    _draw_density_contours(ax, contour_x, contour_y, ne_slice, vis)
    _draw_beam_arrow(ax, params, extent)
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
    path = os.path.join(run_dir, f'{component.lower()}_animation.mp4')
    # То же разрешение, что у финального PNG: размер холста плюс ``FIG_DPI``
    anim.save(path, fps=fps, dpi=FIG_DPI)
    plt.close(fig)
    return path


def plot_final(field_slice, ne_slice, params, vis, meta, show=False, save_path=None,
               component="Ey"):
    """Рисует финальный срез ``component``; ``save_path`` — PNG, ``show`` — окно."""
    extent, contour_x, contour_y = _axes(params)
    vmin, vmax = _resolve_range(vis, field_slice)
    fig = plt.figure(figsize=_figure_size(vis, extent))
    plt.imshow(field_slice.T, origin='lower', extent=extent, cmap='RdBu_r',
               vmin=vmin, vmax=vmax, aspect=_axis_aspect(vis))
    plt.colorbar(label=f'Поле {component} (безразм.)')
    # Контуры плотности — те же цветные линии и легенда, что и в анимации
    _draw_density_contours(plt.gca(), contour_x, contour_y, ne_slice, vis)
    _draw_beam_arrow(plt.gca(), params, extent)
    plt.xlabel('X (см) — направление вглубь плазмы')
    plt.ylabel('Y (см)')
    plt.title(_final_title(meta["title"], params))
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=FIG_DPI)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return save_path

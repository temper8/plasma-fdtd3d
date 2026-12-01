"""Визуализация: анимация центрального среза Ey и финальный график.

Изолирована от расчёта: принимает готовые массивы и не участвует в вычислениях.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation


def _axes(params):
    """Возвращает extent и координаты для контуров плотности (в см)."""
    Nx, Ny, dx = params.Nx, params.Ny, params.dx
    extent = [0, Nx * dx * 100, -Ny * dx * 50, Ny * dx * 50]
    contour_x = np.linspace(0, Nx * dx * 100, Nx)
    contour_y = np.linspace(-Ny * dx * 50, Ny * dx * 50, Ny)
    return extent, contour_x, contour_y


def save_animation(run_dir, frames, ne_slice, params, vis, frame_every, fps):
    """Сохраняет анимацию центрального среза Ey в ``ey_animation.mp4``."""
    extent, contour_x, contour_y = _axes(params)
    freq_ghz = params.freq / 1e9

    fig, ax = plt.subplots(figsize=(10, 4.5))
    im = ax.imshow(frames[0].T, origin='lower', extent=extent, cmap='RdBu_r',
                   vmin=vis["vmin"], vmax=vis["vmax"], aspect='auto')
    fig.colorbar(im, ax=ax, label='Поле Ey (безразм.)')
    # Контуры плотности статичны — рисуем один раз
    ax.contour(contour_x, contour_y, ne_slice.T, levels=vis["contour_levels"],
               colors='black', linestyles='--')
    ax.set_xlabel('X (см) — направление вглубь плазмы')
    ax.set_ylabel('Y (см)')

    def update(idx):
        im.set_array(frames[idx].T)
        ax.set_title(f'3D FDTD в FP32: Отражение X-моды ({freq_ghz:.0f} ГГц), шаг {idx * frame_every}')
        return (im,)

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000.0 / fps, blit=False)
    fig.tight_layout()
    path = os.path.join(run_dir, 'ey_animation.mp4')
    anim.save(path, fps=fps)
    plt.close(fig)
    return path


def plot_final(ey_slice, ne_slice, params, vis, show=False, save_path=None):
    """Рисует финальный срез Ey; при ``save_path`` сохраняет PNG, при ``show`` — показывает."""
    extent, contour_x, contour_y = _axes(params)
    fig = plt.figure(figsize=(10, 4.5))
    plt.imshow(ey_slice.T, origin='lower', extent=extent, cmap='RdBu_r',
               vmin=vis["vmin"], vmax=vis["vmax"], aspect='auto')
    plt.colorbar(label='Поле Ey (безразм.)')
    plt.contour(contour_x, contour_y, ne_slice.T, levels=vis["contour_levels"],
                colors='black', linestyles='--')
    plt.xlabel('X (см) — направление вглубь плазмы')
    plt.ylabel('Y (см)')
    plt.title(f'3D FDTD в FP32: Отражение X-моды ({params.freq/1e9:.0f} ГГц) от замагниченной плазмы')
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return save_path

import argparse
import math
import os
import time
import tomllib
from datetime import datetime
from pathlib import Path
import numpy as np
import cupy as cp
from numba import cuda
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# =====================================================================
# 1. ЯДРА CUDA (NUMBA) — ОБНОВЛЕНИЕ ПОЛЕЙ НА СЕТКЕ ЙИ В FP32
# =====================================================================

@cuda.jit
def update_B_kernel(Ex, Ey, Ez, Bx, By, Bz, S, Nx, Ny, Nz):
    """Шаг 1: Обновление магнитного поля B (закон Фарадея)"""
    i, j, k = cuda.grid(3)
    if i < Nx - 1 and j < Ny - 1 and k < Nz - 1:
        # dB/dt = -rot(E)
        Bx[i, j, k] -= S * ((Ez[i, j + 1, k] - Ez[i, j, k]) - (Ey[i, j, k + 1] - Ey[i, j, k]))
        By[i, j, k] -= S * ((Ex[i, j, k + 1] - Ex[i, j, k]) - (Ez[i + 1, j, k] - Ez[i, j, k]))
        Bz[i, j, k] -= S * ((Ey[i + 1, j, k] - Ey[i, j, k]) - (Ex[i, j + 1, k] - Ex[i, j, k]))


@cuda.jit
def update_EJ_kernel(
    Ex, Ey, Ez, Bx, By, Bz, Jx, Jy, Jz,
    wp2_eff, Ox, Oy, Oz, alpha, inv_1_O2,
    S, Nx, Ny, Nz
):
    """Шаг 2 и 3: Слитое ядро (Kernel Fusion) для обновления тока плазмы J и поля E"""
    i, j, k = cuda.grid(3)
    if 1 <= i < Nx - 1 and 1 <= j < Ny - 1 and 1 <= k < Nz - 1:
        # 1. Вычисляем ротор B
        curlBx = (Bz[i, j, k] - Bz[i, j - 1, k]) - (By[i, j, k] - By[i, j, k - 1])
        curlBy = (Bx[i, j, k] - Bx[i, j, k - 1]) - (Bz[i, j, k] - Bz[i - 1, j, k])
        curlBz = (By[i, j, k] - By[i - 1, j, k]) - (Bx[i, j, k] - Bx[i, j - 1, k])

        ex = Ex[i, j, k]
        ey = Ey[i, j, k]
        ez = Ez[i, j, k]

        # 2. Обновление плотности тока J (аналитическое обращение 3x3 для J x B0)
        wp2 = wp2_eff[i, j, k]
        if wp2 > 0.0:
            jx = Jx[i, j, k]
            jy = Jy[i, j, k]
            jz = Jz[i, j, k]

            ox = Ox[i, j, k]
            oy = Oy[i, j, k]
            oz = Oz[i, j, k]
            a = alpha[i, j, k]
            inv_denom = inv_1_O2[i, j, k]

            # Ускорение полем E и полушаг вращения (J*)
            # Используем E на текущем шаге как предиктор
            j_star_x = a * jx - (jy * oz - jz * oy) + wp2 * ex
            j_star_y = a * jy - (jz * ox - jx * oz) + wp2 * ey
            j_star_z = a * jz - (jx * oy - jy * ox) + wp2 * ez

            # Точный поворот (обращение матрицы гиротропии)
            j_dot_o = j_star_x * ox + j_star_y * oy + j_star_z * oz
            jx_new = (j_star_x - (j_star_y * oz - j_star_z * oy) + j_dot_o * ox) * inv_denom
            jy_new = (j_star_y - (j_star_z * ox - j_star_x * oz) + j_dot_o * oy) * inv_denom
            jz_new = (j_star_z - (j_star_x * oy - j_star_y * ox) + j_dot_o * oz) * inv_denom

            # Средний ток на полушаге n + 1/2
            jx_half = 0.5 * (jx + jx_new)
            jy_half = 0.5 * (jy + jy_new)
            jz_half = 0.5 * (jz + jz_new)

            Jx[i, j, k] = jx_new
            Jy[i, j, k] = jy_new
            Jz[i, j, k] = jz_new
        else:
            jx_half = 0.0
            jy_half = 0.0
            jz_half = 0.0

        # 3. Обновление электрического поля E
        Ex[i, j, k] = ex + S * curlBx - jx_half
        Ey[i, j, k] = ey + S * curlBy - jy_half
        Ez[i, j, k] = ez + S * curlBz - jz_half


@cuda.jit
def apply_damping_and_source_kernel(
    Ex, Ey, Ez, Bx, By, Bz,
    damping_mask, src_profile, src_x, amp,
    Nx, Ny, Nz
):
    """Простой поглощающий слой на границах + мягкий источник гауссова пучка"""
    i, j, k = cuda.grid(3)
    if i < Nx and j < Ny and k < Nz:
        # 1. Мягкий источник (возбуждаем Ey для X-моды при B0 вдоль Z)
        if i == src_x:
            Ey[i, j, k] += amp * src_profile[j, k]

        # 2. Поглощение у границ бокса (адиабатический поглотитель)
        d = damping_mask[i, j, k]
        if d < 1.0:
            Ex[i, j, k] *= d
            Ey[i, j, k] *= d
            Ez[i, j, k] *= d
            Bx[i, j, k] *= d
            By[i, j, k] *= d
            Bz[i, j, k] *= d


# =====================================================================
# 2. ПОДГОТОВКА ПАРАМЕТРОВ ПЛАЗМЫ И ЗАПУСК СИМУЛЯЦИИ
# =====================================================================

# Каталог конфигураций и имя конфига по умолчанию
CONFIG_DIR = Path(__file__).resolve().parent / "configs"
DEFAULT_CONFIG = "default"


def resolve_config_path(name):
    """Преобразует имя конфига в путь внутри configs/ (с расширением .toml)."""
    filename = name if name.endswith(".toml") else f"{name}.toml"
    return CONFIG_DIR / filename


def load_config(name=DEFAULT_CONFIG):
    """Читает TOML-конфигурацию симуляции. Файл обязателен."""
    path = resolve_config_path(name)
    if not path.is_file():
        raise FileNotFoundError(f"Не найден файл конфигурации: {path}")
    with path.open("rb") as f:
        return tomllib.load(f)


def parse_args(argv=None):
    """Разбирает аргументы командной строки."""
    parser = argparse.ArgumentParser(
        description="3D FDTD: распространение и отражение X-моды в замагниченной плазме"
    )
    parser.add_argument(
        "config",
        nargs="?",
        default=DEFAULT_CONFIG,
        help=f"имя файла конфигурации в configs/ (по умолчанию: {DEFAULT_CONFIG})",
    )
    return parser.parse_args(argv)


def run_simulation(config_name=DEFAULT_CONFIG):
    cfg = load_config(config_name)
    grid = cfg["grid"]
    time_cfg = cfg["time"]
    physics = cfg["physics"]
    source = cfg["source"]
    absorber = cfg["absorber"]
    output = cfg["output"]
    vis = cfg["visualization"]
    compute = cfg["compute"]

    # Физические параметры (близкие к диагностике Т-15МД)
    freq = physics["freq"]  # Частота зондирования: 60 ГГц (lambda_0 = 5 мм)
    c = 2.99792458e8
    eps0 = 8.85418781e-12
    e_charge = 1.60217663e-19
    m_e = 9.1093837e-31

    lambda0 = c / freq     # 5 мм
    dx = lambda0 / physics["cells_per_wavelength"]  # 0.25 мм (20 ячеек на длину волны)
    S = time_cfg["courant"]  # Число Куранта
    dt = S * dx / c        # Шаг по времени (~0.417 фс)
    omega0 = 2.0 * math.pi * freq

    # Размеры 3D расчетного бокса (в ячейках): 7.5 x 5.0 x 5.0 см
    # (Для быстрого 2D-теста можно просто поставить Nz = 16)
    Nx, Ny, Nz = grid["Nx"], grid["Ny"], grid["Nz"]
    n_steps = time_cfg["n_steps"]

    # Параметры сохранения анимации
    frame_every = output["frame_every"]
    fps = output["fps"]
    output_root = output["dir"]

    print(f"Сетка: {Nx}x{Ny}x{Nz} = {Nx*Ny*Nz/1e6:.2f} млн ячеек")
    print(f"dx = {dx*1e3:.3f} мм, dt = {dt*1e15:.3f} фс")

    # --- Создание профилей плазмы на CPU в FP64 ---
    x = np.arange(Nx, dtype=np.float64) * dx
    y = (np.arange(Ny, dtype=np.float64) - Ny / 2.0) * dx
    z = (np.arange(Nz, dtype=np.float64) - Nz / 2.0) * dx
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    # Линейно нарастающий профиль электронной плотности ne(x) от x = 1.5 см
    x_start = physics["density_x_start"]
    grad_n = physics["density_gradient"]  # м^-4
    ne = np.maximum(0.0, (X - x_start) * grad_n)

    # Магнитное поле B0 вдоль оси Z (например, 1.8 Тл с градиентом 1/R)
    B0_z = physics["b0"] / (1.0 + physics["b0_grad"] * X)
    nu = np.full_like(ne, physics["nu"])  # Частота столкновений (с^-1)

    # Переход к безразмерным коэффициентам (как в FluidX3D — заранее на CPU в FP64)
    wpe2_dt2 = (ne * e_charge**2 / (eps0 * m_e)) * (dt**2)
    wce_z_dt = (e_charge * B0_z / m_e) * dt
    nu_dt = nu * dt

    gamma = 2.0 / (2.0 + nu_dt)
    alpha_cpu = (2.0 - nu_dt) / (2.0 + nu_dt)
    Oz_cpu = wce_z_dt / (2.0 + nu_dt)
    inv_1_O2_cpu = 1.0 / (1.0 + Oz_cpu**2)
    wp2_eff_cpu = gamma * wpe2_dt2

    # --- Поглощающий слой на границах (CPML-заменитель для прототипа) ---
    pml_width = absorber["pml_width"]
    mask = np.ones((Nx, Ny, Nz), dtype=np.float64)
    for axis, N in enumerate([Nx, Ny, Nz]):
        idx = np.arange(N)
        dist = np.minimum(idx, N - 1 - idx)
        # Плавное квадратичное затухание в приграничных pml_width ячейках
        layer = np.where(dist < pml_width, 1.0 - absorber["damping"] * ((pml_width - dist) / pml_width)**2, 1.0)
        shape = [1, 1, 1]
        shape[axis] = N
        mask *= layer.reshape(shape)

    # --- Профиль гауссова пучка в плоскости источника (x = src_x) ---
    src_x = pml_width + source["offset_from_pml"]
    w0 = source["waist_lambda"] * lambda0  # Перетяжка пучка 10 мм
    Y_2d, Z_2d = np.meshgrid(y, z, indexing='ij')
    src_prof_cpu = np.exp(-(Y_2d**2 + Z_2d**2) / (w0**2))

    # --- Загрузка всех массивов в VRAM GPU в FP32 ---
    Ex = cp.zeros((Nx, Ny, Nz), dtype=cp.float32)
    Ey = cp.zeros((Nx, Ny, Nz), dtype=cp.float32)
    Ez = cp.zeros((Nx, Ny, Nz), dtype=cp.float32)
    Bx = cp.zeros((Nx, Ny, Nz), dtype=cp.float32)
    By = cp.zeros((Nx, Ny, Nz), dtype=cp.float32)
    Bz = cp.zeros((Nx, Ny, Nz), dtype=cp.float32)
    Jx = cp.zeros((Nx, Ny, Nz), dtype=cp.float32)
    Jy = cp.zeros((Nx, Ny, Nz), dtype=cp.float32)
    Jz = cp.zeros((Nx, Ny, Nz), dtype=cp.float32)

    wp2_eff = cp.asarray(wp2_eff_cpu, dtype=cp.float32)
    Ox = cp.zeros((Nx, Ny, Nz), dtype=cp.float32)
    Oy = cp.zeros((Nx, Ny, Nz), dtype=cp.float32)
    Oz = cp.asarray(Oz_cpu, dtype=cp.float32)
    alpha = cp.asarray(alpha_cpu, dtype=cp.float32)
    inv_1_O2 = cp.asarray(inv_1_O2_cpu, dtype=cp.float32)
    damping_mask = cp.asarray(mask, dtype=cp.float32)
    src_profile = cp.asarray(src_prof_cpu, dtype=cp.float32)

    # Настройка сетки потоков CUDA
    threads_per_block = tuple(compute["threads_per_block"])
    blocks_per_grid = (
        math.ceil(Nx / threads_per_block[0]),
        math.ceil(Ny / threads_per_block[1]),
        math.ceil(Nz / threads_per_block[2]),
    )

    # Прогрев JIT-компиляции Numba
    update_B_kernel[blocks_per_grid, threads_per_block](Ex, Ey, Ez, Bx, By, Bz, np.float32(S), Nx, Ny, Nz)
    cuda.synchronize()

    # --- Основной цикл по времени ---
    frames = []  # центральные срезы Ey для анимации
    t0 = time.perf_counter()
    for step in range(n_steps):
        # Плавное включение источника (ramp-up)
        ramp = min(1.0, step / source["ramp_steps"])
        amp = np.float32(source["amplitude"] * ramp * math.sin(omega0 * step * dt))

        update_B_kernel[blocks_per_grid, threads_per_block](
            Ex, Ey, Ez, Bx, By, Bz, np.float32(S), Nx, Ny, Nz
        )
        update_EJ_kernel[blocks_per_grid, threads_per_block](
            Ex, Ey, Ez, Bx, By, Bz, Jx, Jy, Jz,
            wp2_eff, Ox, Oy, Oz, alpha, inv_1_O2,
            np.float32(S), Nx, Ny, Nz
        )
        apply_damping_and_source_kernel[blocks_per_grid, threads_per_block](
            Ex, Ey, Ez, Bx, By, Bz,
            damping_mask, src_profile, src_x, amp,
            Nx, Ny, Nz
        )

        # Сохраняем центральный срез для анимации
        if step % frame_every == 0:
            frames.append(cp.asnumpy(Ey[:, :, Nz // 2]))

    cuda.synchronize()
    elapsed = time.perf_counter() - t0
    mcells_per_sec = (Nx * Ny * Nz * n_steps) / elapsed / 1e6
    print(f"Время расчета: {elapsed:.2f} с | Производительность: {mcells_per_sec:.1f} млн ячеек/с")

    # --- Визуализация центрального экваториального сечения (z = Nz // 2) ---
    Ey_slice = cp.asnumpy(Ey[:, :, Nz // 2])
    ne_slice = ne[:, :, Nz // 2]

    # Папка с таймштампом для результатов
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    out_dir = os.path.join(output_root, timestamp)
    os.makedirs(out_dir, exist_ok=True)
    mp4_path = os.path.join(out_dir, 'ey_animation.mp4')

    extent = [0, Nx * dx * 100, -Ny * dx * 50, Ny * dx * 50]
    contour_x = np.linspace(0, Nx * dx * 100, Nx)
    contour_y = np.linspace(-Ny * dx * 50, Ny * dx * 50, Ny)
    vmin = vis["vmin"]
    vmax = vis["vmax"]
    levels = vis["contour_levels"]

    # --- Анимация поля Ey ---
    fig, ax = plt.subplots(figsize=(10, 4.5))
    im = ax.imshow(frames[0].T, origin='lower', extent=extent, cmap='RdBu_r',
                   vmin=vmin, vmax=vmax, aspect='auto')
    fig.colorbar(im, ax=ax, label='Поле Ey (безразм.)')
    # Контуры плотности статичны — рисуем один раз
    ax.contour(
        contour_x, contour_y, ne_slice.T,
        levels=levels,  # Контуры плотности (включая отсечки)
        colors='black', linestyles='--'
    )
    ax.set_xlabel('X (см) — направление вглубь плазмы')
    ax.set_ylabel('Y (см)')

    def update(idx):
        im.set_array(frames[idx].T)
        ax.set_title(f'3D FDTD в FP32: Отражение X-моды (60 ГГц), шаг {idx * frame_every}')
        return (im,)

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000.0 / fps, blit=False)
    fig.tight_layout()
    anim.save(mp4_path, fps=fps)
    print(f"Анимация сохранена: {mp4_path}")

    # --- Финальный статичный кадр ---
    plt.figure(figsize=(10, 4.5))
    plt.imshow(Ey_slice.T, origin='lower', extent=extent, cmap='RdBu_r', vmin=vmin, vmax=vmax, aspect='auto')
    plt.colorbar(label='Поле Ey (безразм.)')
    plt.contour(
        contour_x, contour_y, ne_slice.T,
        levels=levels,  # Контуры плотности (включая отсечки)
        colors='black', linestyles='--'
    )
    plt.xlabel('X (см) — направление вглубь плазмы')
    plt.ylabel('Y (см)')
    plt.title('3D FDTD в FP32: Отражение X-моды (60 ГГц) от замагниченной плазмы')
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    args = parse_args()
    run_simulation(args.config)

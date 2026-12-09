"""Подготовка сетки и профилей плазмы на CPU в FP64.

Все физические константы сворачиваются в безразмерные коэффициенты порядка
0.01–1.0 заранее (как в FluidX3D), поэтому в VRAM хранятся только float32-массивы.
"""

import math
from dataclasses import dataclass

import numpy as np

from .config import resolve_physics, resolve_source

# Физические константы (СИ)
C = 2.99792458e8        # скорость света, м/с
EPS0 = 8.85418781e-12   # электрическая постоянная, Ф/м
E_CHARGE = 1.60217663e-19  # элементарный заряд, Кл
M_E = 9.1093837e-31     # масса электрона, кг


@dataclass
class SimParams:
    """Параметры расчёта и подготовленные CPU-массивы (FP64)."""

    # Сетка и шаги
    Nx: int
    Ny: int
    Nz: int
    n_steps: int
    dx: float
    dt: float
    S: float
    omega0: float
    freq: float
    src_x: int
    theta_p: float          # полоидальный угол пучка, рад (в срезе X–Y)
    threads_per_block: tuple

    # Безразмерные профили и коэффициенты
    ne: np.ndarray
    wp2_eff: np.ndarray
    Oz: np.ndarray
    alpha: np.ndarray
    inv_1_O2: np.ndarray
    damping_mask: np.ndarray
    src_profile: np.ndarray
    src_cos: np.ndarray
    src_sin: np.ndarray
    periodic: tuple


def flux_label(physics, X, Y):
    """Нормированная метка потока ``rho`` (этап B, CPU/FP64).

    ``rho = sqrt(((R-R0)/a)^2 + ((Z_start+y)/(kappa*a))^2)``, где
    ``R = R_start + radial_sign*x``. Требует ключей из ``[machine]``/
    ``[geometry]``, которые пробрасывает :func:`config.resolve_physics`.
    """
    for key in ("R0", "a", "kappa", "R_start", "radial_sign"):
        if key not in physics:
            raise ValueError(
                f"Профиль ne(rho) требует [machine]/[geometry]: нет {key!r}")
    R = physics["R_start"] + physics["radial_sign"] * X
    Zm = physics.get("Z_start", 0.0) + Y
    a, kappa = physics["a"], physics["kappa"]
    return np.sqrt(((R - physics["R0"]) / a) ** 2 + (Zm / (kappa * a)) ** 2)


def _ne_table(section):
    """Проверяет и возвращает узлы/значения таблицы ``ne_rho``/``ne_values``."""
    nodes = np.asarray(section["ne_rho"], dtype=np.float64)
    vals = np.asarray(section["ne_values"], dtype=np.float64)
    if nodes.ndim != 1 or nodes.shape != vals.shape or nodes.size < 2:
        raise ValueError("ne_rho/ne_values — одномерные массивы равной длины (>=2)")
    if np.any(np.diff(nodes) <= 0.0):
        raise ValueError("ne_rho должен строго возрастать")
    return nodes, vals


def _ne_from_flux(physics, X, Y):
    """Плотность ``ne(rho)`` по метке потока (обёртка над :func:`ne_profile`)."""
    return ne_profile(physics, flux_label(physics, X, Y))


def ne_profile(section, rho):
    """Профиль ``ne(rho)`` по секции ``[discharge]``/``[physics]`` (этап C).

    Поддерживает два представления:

    * таблица ``ne_rho``/``ne_values`` — линейная интерполяция (``np.interp``);
    * аналитика ``ne0``/``ne_edge``/``ne_alpha``/``ne_gamma`` —
      ``ne(rho) = ne_edge + (ne0 - ne_edge)·(1 - rho^alpha)^gamma``.

    За LCFS (``rho > 1``) плотность нулевая (вакуум). Ключ ``ne_edge_width``
    (tanh-край) пока зарезервирован и не применяется. Единый источник формулы
    для :func:`prepare` и визуализации (``configviz``).
    """
    rho = np.asarray(rho, dtype=np.float64)
    if section.get("ne_rho") is not None:
        nodes, vals = _ne_table(section)
        ne = np.interp(rho, nodes, vals)
        # Допуск на округление: точки ровно на LCFS (rho = 1) — ещё плазма.
        return np.where(rho <= 1.0 + 1e-9, ne, 0.0)
    if "ne0" in section:
        ne0 = float(section["ne0"])
        ne_edge = float(section.get("ne_edge", 0.0))
        alpha = float(section.get("ne_alpha", 1.0))
        gamma = float(section.get("ne_gamma", 1.0))
        core = ne_edge + (ne0 - ne_edge) * np.maximum(0.0, 1.0 - rho**alpha) ** gamma
        return np.where(rho <= 1.0 + 1e-9, core, 0.0)
    raise ValueError("Профиль ne: нужны ne_rho/ne_values или ne0")


def te_profile(section, rho):
    """Профиль ``Te(rho)`` по ключам ``Te0``/``Te_edge``/``Te_alpha``/``Te_gamma``.

    Возвращает массив или ``None``, если ``Te0`` не задан. Форма та же, что у
    :func:`ne_profile`; за LCFS держится ``Te_edge`` (корона не моделируется).
    """
    if "Te0" not in section:
        return None
    rho = np.asarray(rho, dtype=np.float64)
    te0 = float(section["Te0"])
    te_edge = float(section.get("Te_edge", 0.0))
    alpha = float(section.get("Te_alpha", 1.0))
    gamma = float(section.get("Te_gamma", 1.0))
    core = te_edge + (te0 - te_edge) * np.maximum(0.0, 1.0 - rho**alpha) ** gamma
    return np.where(rho <= 1.0, core, te_edge)


def nu_ei(ne, te, zeff=1.0, ln_lambda=15.0):
    """Частота электрон-ионных столкновений ``nu_ei`` (NRL), с⁻¹.

    ``nu_ei = 2.91e-6 · Zeff · ne[см⁻³] · lnΛ / Te[эВ]^{3/2}``.
    ``Te`` ограничена снизу 1 эВ, чтобы избежать деления на ноль.
    """
    ne = np.asarray(ne, dtype=np.float64)
    te = np.asarray(te, dtype=np.float64)
    return (2.91e-6 * float(zeff) * (ne * 1e-6) * float(ln_lambda)
            / np.maximum(te, 1.0) ** 1.5)


def prepare(cfg):
    """Строит профили плазмы и безразмерные коэффициенты (CPU, FP64).

    :param cfg: словарь конфигурации (см. ``configs/base.toml``).
    :returns: заполненный :class:`SimParams`.
    """
    grid = cfg["grid"]
    time_cfg = cfg["time"]
    physics = resolve_physics(cfg)
    source = resolve_source(cfg)
    absorber = cfg["absorber"]
    compute = cfg["compute"]

    freq = source["freq"]  # частота зондирования, Гц
    lambda0 = C / freq
    dx = lambda0 / grid["cells_per_wavelength"]
    S = time_cfg["courant"]  # число Куранта
    dt = S * dx / C
    omega0 = 2.0 * math.pi * freq

    Nx, Ny, Nz = grid["Nx"], grid["Ny"], grid["Nz"]
    n_steps = time_cfg["n_steps"]

    # --- Создание профилей плазмы на CPU в FP64 ---
    x = np.arange(Nx, dtype=np.float64) * dx
    y = (np.arange(Ny, dtype=np.float64) - Ny / 2.0) * dx
    z = (np.arange(Nz, dtype=np.float64) - Nz / 2.0) * dx
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    # Профиль электронной плотности ne.
    # Ветка этапа B: таблица ne(rho) по метке потока. Без неё — прежняя
    # линейная формула (бит-в-бит как раньше).
    if (physics.get("ne_rho") is None) != (physics.get("ne_values") is None):
        raise ValueError("physics.ne_rho и physics.ne_values задаются вместе")
    if physics.get("ne_rho") is not None or "ne0" in physics:
        ne = ne_profile(physics, flux_label(physics, X, Y))
    else:
        ne = np.maximum(0.0, (X - physics["density_x_start"]) * physics["density_gradient"])

    # Магнитное поле B0 вдоль оси Z (например, 1.8 Тл с градиентом 1/R)
    B0_z = physics["b0"] / (1.0 + physics["b0_grad"] * X)
    nu = np.full_like(ne, physics["nu"])  # частота столкновений, с^-1

    # Переход к безразмерным коэффициентам (как в FluidX3D — заранее на CPU в FP64)
    wpe2_dt2 = (ne * E_CHARGE**2 / (EPS0 * M_E)) * (dt**2)
    wce_z_dt = (E_CHARGE * B0_z / M_E) * dt
    nu_dt = nu * dt

    gamma = 2.0 / (2.0 + nu_dt)
    alpha = (2.0 - nu_dt) / (2.0 + nu_dt)
    Oz = wce_z_dt / (2.0 + nu_dt)
    inv_1_O2 = 1.0 / (1.0 + Oz**2)
    wp2_eff = gamma * wpe2_dt2

    # --- Поглощающий слой на границах (CPML-заменитель для прототипа) ---
    # pml_width — число (одинаково по осям) или список [px, py, pz].
    # 0 по оси отключает поглощение и делает ось периодической (тонкий срез).
    pml_width = absorber["pml_width"]
    if isinstance(pml_width, (int, float)):
        pml_width = [pml_width, pml_width, pml_width]
    if len(pml_width) != 3:
        raise ValueError("absorber.pml_width должен быть числом или списком из 3 чисел")
    mask = np.ones((Nx, Ny, Nz), dtype=np.float64)
    for axis, (N, pw) in enumerate(zip([Nx, Ny, Nz], pml_width)):
        if pw <= 0:
            continue
        idx = np.arange(N)
        dist = np.minimum(idx, N - 1 - idx)
        # Плавное квадратичное затухание в приграничных pw ячейках
        layer = np.where(
            dist < pw,
            1.0 - absorber["damping"] * ((pw - dist) / pw) ** 2,
            1.0,
        )
        shape = [1, 1, 1]
        shape[axis] = N
        mask *= layer.reshape(shape)

    # Ось без поглощения считается периодической: это корректное условие для
    # тороидально игнорируемого направления в квази-2D (тонкий срез по Z).
    # Иначе необновляемые граничные слои работают как жёсткие стенки Ey=0 и
    # мода с k_z ~ 1/dx оказывается закритичной (волна не переносится).
    periodic = tuple(pw == 0 for pw in pml_width)

    # --- Профиль гауссова пучка в плоскости источника (x = src_x) ---
    src_x = int(pml_width[0] + source["offset_from_pml"])
    w0 = source["waist_lambda"] * lambda0
    Y_2d, Z_2d = np.meshgrid(y, z, indexing='ij')
    src_profile = np.exp(-(Y_2d**2 + Z_2d**2) / (w0**2))

    # Входной угол пучка задаётся наклоном волнового фронта в плоскости
    # источника: сама плоскость остаётся x = src_x, поэтому наклонить пучок
    # можно только поперечной фазой. Ось x — радиальная (направление
    # распространения), y — полоидальная, z — тороидальная (B0 ∥ z).
    # theta_p > 0 отклоняет пучок к +y, theta_t > 0 — к +z.
    theta_p = math.radians(source.get("poloidal_angle_deg", 0.0))
    theta_t = math.radians(source.get("toroidal_angle_deg", 0.0))
    for key, theta in (("poloidal_angle_deg", theta_p),
                       ("toroidal_angle_deg", theta_t)):
        if abs(theta) >= 0.5 * math.pi:
            raise ValueError(f"source.{key} должен быть меньше 90° по модулю")
    # Плоская волна sin(ωt + φ) на плоскости источника:
    # φ(y, z) = -k0·(y·sinθ_p + z·sinθ_t), k0 = ω0/c.
    k0 = omega0 / C
    src_phase = -k0 * (Y_2d * math.sin(theta_p) + Z_2d * math.sin(theta_t))
    # Профиль, домноженный на cos/sin фазы. При нулевых углах cos = 1, sin = 0,
    # поэтому src_cos в точности равен src_profile, а src_sin — нулю: источник
    # совпадает с прежним (побитово).
    src_cos = src_profile * np.cos(src_phase)
    src_sin = src_profile * np.sin(src_phase)

    return SimParams(
        Nx=Nx,
        Ny=Ny,
        Nz=Nz,
        n_steps=n_steps,
        dx=dx,
        dt=dt,
        S=S,
        omega0=omega0,
        freq=freq,
        src_x=src_x,
        theta_p=theta_p,
        threads_per_block=tuple(compute["threads_per_block"]),
        ne=ne,
        wp2_eff=wp2_eff,
        Oz=Oz,
        alpha=alpha,
        inv_1_O2=inv_1_O2,
        damping_mask=mask,
        src_profile=src_profile,
        src_cos=src_cos,
        src_sin=src_sin,
        periodic=periodic,
    )

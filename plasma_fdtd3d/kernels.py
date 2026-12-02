"""Ядра CUDA C для обновления полей на сетке Йи в FP32.

Ядра — прямые аналоги прежних ``@cuda.jit``-функций: тот же порядок арифметики
и та же обработка периодических осей. Компилируются NVRTC через
:class:`cupy.RawModule` (один модуль на все три ядра) и запускаются средствами
CuPy, поэтому массивы полей не копируются между библиотеками.

Осознанное отличие от эталона на ``numba-cuda`` одно: CuPy безусловно добавляет
компилятору ``-ftz=true`` (``cupy/cuda/compiler.py``), из-за чего денормали
(``|x| < 1.18e-38``) обнуляются. Это на 38 порядков ниже масштаба полей и на
физику не влияет; на нормальных числах арифметика совпадает побитово.

Раскладка потоков: самые быстрые потоки (``threadIdx.x``) идут вдоль
непрерывной оси ``k`` (Z сетки), поэтому соседние потоки варпа читают соседние
адреса и обращения сливаются в 128-байтные линии. Оси ``i`` и ``j``
обслуживают старшие индексы блока (``threadIdx.z`` и ``threadIdx.y``).
Обратный порядок (как в первой версии порта) упирался в кэш: каждый поток
варпа попадал в отдельную линию, из-за чего пропускная способность падала
в 2–9 раз по мере роста ``Nz`` — при постоянном размере домена.
"""

import cupy as cp
import numpy as np

_CUDA_SRC = r"""
extern "C" __global__
void update_B_kernel(
    float* __restrict__ Ex, float* __restrict__ Ey, float* __restrict__ Ez,
    float* __restrict__ Bx, float* __restrict__ By, float* __restrict__ Bz,
    const float S, const int Nx, const int Ny, const int Nz,
    const int px, const int py, const int pz)
{
    /* Самые быстрые потоки — вдоль непрерывной оси k (см. docstring). */
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= Nx || j >= Ny || k >= Nz) return;
    if (!(px || i < Nx - 1) || !(py || j < Ny - 1) || !(pz || k < Nz - 1)) return;

    /* Смещения к соседям: idx = (i*Ny + j)*Nz + k при C-непрерывной раскладке. */
    const int sx = Ny * Nz;
    const int idx = (i * Ny + j) * Nz + k;

    /* На периодической оси последний узел заворачивается на первый. */
    const int o_ip = (px && i == Nx - 1) ? -(Nx - 1) * sx : sx;
    const int o_jp = (py && j == Ny - 1) ? -(Ny - 1) * Nz : Nz;
    const int o_kp = (pz && k == Nz - 1) ? -(Nz - 1) : 1;

    /* dB/dt = -rot(E) */
    Bx[idx] -= S * ((Ez[idx + o_jp] - Ez[idx]) - (Ey[idx + o_kp] - Ey[idx]));
    By[idx] -= S * ((Ex[idx + o_kp] - Ex[idx]) - (Ez[idx + o_ip] - Ez[idx]));
    Bz[idx] -= S * ((Ey[idx + o_ip] - Ey[idx]) - (Ex[idx + o_jp] - Ex[idx]));
}

extern "C" __global__
void update_EJ_kernel(
    float* __restrict__ Ex, float* __restrict__ Ey, float* __restrict__ Ez,
    float* __restrict__ Bx, float* __restrict__ By, float* __restrict__ Bz,
    float* __restrict__ Jx, float* __restrict__ Jy, float* __restrict__ Jz,
    const float* __restrict__ wp2_eff,
    const float* __restrict__ Ox, const float* __restrict__ Oy,
    const float* __restrict__ Oz,
    const float* __restrict__ alpha, const float* __restrict__ inv_1_O2,
    const float S, const int Nx, const int Ny, const int Nz,
    const int px, const int py, const int pz)
{
    /* Самые быстрые потоки — вдоль непрерывной оси k (см. docstring). */
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= Nx || j >= Ny || k >= Nz) return;
    if (!(px || (i >= 1 && i < Nx - 1)) ||
        !(py || (j >= 1 && j < Ny - 1)) ||
        !(pz || (k >= 1 && k < Nz - 1))) return;

    const int sx = Ny * Nz;
    const int idx = (i * Ny + j) * Nz + k;

    const int o_im = (px && i == 0) ? (Nx - 1) * sx : -sx;
    const int o_jm = (py && j == 0) ? (Ny - 1) * Nz : -Nz;
    const int o_km = (pz && k == 0) ? (Nz - 1) : -1;

    /* 1. Ротор B (соседи по кругу на периодических осях) */
    const float curlBx = (Bz[idx] - Bz[idx + o_jm]) - (By[idx] - By[idx + o_km]);
    const float curlBy = (Bx[idx] - Bx[idx + o_km]) - (Bz[idx] - Bz[idx + o_im]);
    const float curlBz = (By[idx] - By[idx + o_im]) - (Bx[idx] - Bx[idx + o_jm]);

    /* E читается до обновления J — как в исходном ядре */
    const float ex = Ex[idx];
    const float ey = Ey[idx];
    const float ez = Ez[idx];

    /* 2. Плотность тока J: ускорение полем E, полушаг вращения, точный поворот
       (аналитическое обращение гиротропной матрицы 3x3). Ox/Oy оставлены под
       наклонное B0; при wp2 == 0 J остаётся нулём, и ток в закон Ампера не входит. */
    const float wp2 = wp2_eff[idx];
    float jx_half = 0.0f;
    float jy_half = 0.0f;
    float jz_half = 0.0f;
    if (wp2 > 0.0f) {
        const float jx = Jx[idx];
        const float jy = Jy[idx];
        const float jz = Jz[idx];

        const float ox = Ox[idx];
        const float oy = Oy[idx];
        const float oz = Oz[idx];
        const float a = alpha[idx];
        const float inv_denom = inv_1_O2[idx];

        const float j_star_x = a * jx - (jy * oz - jz * oy) + wp2 * ex;
        const float j_star_y = a * jy - (jz * ox - jx * oz) + wp2 * ey;
        const float j_star_z = a * jz - (jx * oy - jy * ox) + wp2 * ez;

        const float j_dot_o = j_star_x * ox + j_star_y * oy + j_star_z * oz;
        const float jx_new = (j_star_x - (j_star_y * oz - j_star_z * oy) + j_dot_o * ox) * inv_denom;
        const float jy_new = (j_star_y - (j_star_z * ox - j_star_x * oz) + j_dot_o * oy) * inv_denom;
        const float jz_new = (j_star_z - (j_star_x * oy - j_star_y * ox) + j_dot_o * oz) * inv_denom;

        Jx[idx] = jx_new;
        Jy[idx] = jy_new;
        Jz[idx] = jz_new;

        /* Ток на шаге n + 1/2: закон Ампера требует именно его, усреднение даёт
           линейную неустойчивость (см. TODO/stability.md). */
        jx_half = jx_new;
        jy_half = jy_new;
        jz_half = jz_new;
    }

    /* 3. Обновление электрического поля */
    Ex[idx] = ex + S * curlBx - jx_half;
    Ey[idx] = ey + S * curlBy - jy_half;
    Ez[idx] = ez + S * curlBz - jz_half;
}

extern "C" __global__
void apply_damping_and_source_kernel(
    float* __restrict__ Ex, float* __restrict__ Ey, float* __restrict__ Ez,
    float* __restrict__ Bx, float* __restrict__ By, float* __restrict__ Bz,
    const float* __restrict__ damping_mask,
    const float* __restrict__ src_profile,
    const int src_x, const float amp,
    const int Nx, const int Ny, const int Nz)
{
    /* Самые быстрые потоки — вдоль непрерывной оси k (см. docstring). */
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= Nx || j >= Ny || k >= Nz) return;

    const int idx = (i * Ny + j) * Nz + k;

    /* 1. Мягкий источник (возбуждаем Ey для X-моды при B0 вдоль Z) */
    if (i == src_x) {
        Ey[idx] += amp * src_profile[j * Nz + k];
    }

    /* 2. Поглощение у границ бокса (адиабатический поглотитель) */
    const float d = damping_mask[idx];
    if (d < 1.0f) {
        Ex[idx] *= d;
        Ey[idx] *= d;
        Ez[idx] *= d;
        Bx[idx] *= d;
        By[idx] *= d;
        Bz[idx] *= d;
    }
}
"""

# Кэш скомпилированных модулей по индексу устройства: RawModule компилируется
# под архитектуру текущего GPU, поэтому переиспользовать его между разными
# устройствами нельзя.
_KERNELS = {}


class Kernels:
    """Три ядра одного :class:`cupy.RawModule` с обёртками запуска.

    Обёртки приводят скаляры к типам ядра (``float32``/``int32``) и скрывают
    от вызывающей стороны позиционный список аргументов.
    """

    def __init__(self, module):
        self._update_B = module.get_function("update_B_kernel")
        self._update_EJ = module.get_function("update_EJ_kernel")
        self._damping = module.get_function("apply_damping_and_source_kernel")

    def update_B(self, grid, threads, Ex, Ey, Ez, Bx, By, Bz,
                 S, Nx, Ny, Nz, px, py, pz):
        """Шаг 1: обновление магнитного поля B (закон Фарадея)."""
        self._update_B(grid, threads, (
            Ex, Ey, Ez, Bx, By, Bz,
            np.float32(S), np.int32(Nx), np.int32(Ny), np.int32(Nz),
            np.int32(px), np.int32(py), np.int32(pz),
        ))

    def update_EJ(self, grid, threads, Ex, Ey, Ez, Bx, By, Bz, Jx, Jy, Jz,
                  wp2_eff, Ox, Oy, Oz, alpha, inv_1_O2,
                  S, Nx, Ny, Nz, px, py, pz):
        """Шаги 2 и 3: слитое ядро обновления тока J и поля E."""
        self._update_EJ(grid, threads, (
            Ex, Ey, Ez, Bx, By, Bz, Jx, Jy, Jz,
            wp2_eff, Ox, Oy, Oz, alpha, inv_1_O2,
            np.float32(S), np.int32(Nx), np.int32(Ny), np.int32(Nz),
            np.int32(px), np.int32(py), np.int32(pz),
        ))

    def apply_damping_and_source(self, grid, threads, Ex, Ey, Ez, Bx, By, Bz,
                                 damping_mask, src_profile, src_x, amp, Nx, Ny, Nz):
        """Поглощающий слой на границах бокса и мягкий источник гауссова пучка."""
        self._damping(grid, threads, (
            Ex, Ey, Ez, Bx, By, Bz,
            damping_mask, src_profile,
            np.int32(src_x), np.float32(amp),
            np.int32(Nx), np.int32(Ny), np.int32(Nz),
        ))


def get_kernels(device_index=None):
    """Возвращает ядра для устройства, компилируя их при первом обращении.

    :param device_index: индекс CUDA-устройства; по умолчанию — текущее.
    """
    if device_index is None:
        device_index = int(cp.cuda.Device().id)
    kernels = _KERNELS.get(device_index)
    if kernels is None:
        with cp.cuda.Device(device_index):
            kernels = Kernels(cp.RawModule(code=_CUDA_SRC))
        _KERNELS[device_index] = kernels
    return kernels

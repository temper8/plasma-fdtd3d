"""Ядра Numba CUDA MLIR для обновления полей на сетке Йи в FP32."""

from numba_cuda_mlir import cuda


@cuda.jit
def update_B_kernel(Ex, Ey, Ez, Bx, By, Bz, S, Nx, Ny, Nz, px, py, pz):
    """Шаг 1: Обновление магнитного поля B (закон Фарадея).

    ``px/py/pz`` — признак периодичности оси (1/0). На периодической оси сосед
    берётся по кругу и обновляются все ячейки; иначе последний слой
    пропускается (граница).
    """
    # cuda.grid(3) = (x, y, z): самый быстрый поток (x) — вдоль непрерывной оси Z
    k, j, i = cuda.grid(3)
    if i < Nx and j < Ny and k < Nz:
        if (px or i < Nx - 1) and (py or j < Ny - 1) and (pz or k < Nz - 1):
            # dB/dt = -rot(E)
            ip = (i + 1) % Nx if px else i + 1
            jp = (j + 1) % Ny if py else j + 1
            kp = (k + 1) % Nz if pz else k + 1
            Bx[i, j, k] -= S * ((Ez[i, jp, k] - Ez[i, j, k]) - (Ey[i, j, kp] - Ey[i, j, k]))
            By[i, j, k] -= S * ((Ex[i, j, kp] - Ex[i, j, k]) - (Ez[ip, j, k] - Ez[i, j, k]))
            Bz[i, j, k] -= S * ((Ey[ip, j, k] - Ey[i, j, k]) - (Ex[i, jp, k] - Ex[i, j, k]))


@cuda.jit
def update_EJ_kernel(
    Ex, Ey, Ez, Bx, By, Bz, Jx, Jy, Jz,
    wp2_eff, Ox, Oy, Oz, alpha, inv_1_O2,
    S, Nx, Ny, Nz, px, py, pz
):
    """Шаг 2 и 3: Слитое ядро (Kernel Fusion) для обновления тока плазмы J и поля E.

    ``px/py/pz`` — признак периодичности оси (1/0): на периодической оси сосед
    берётся по кругу и обновляются все ячейки.
    """
    # cuda.grid(3) = (x, y, z): самый быстрый поток (x) — вдоль непрерывной оси Z
    k, j, i = cuda.grid(3)
    if i < Nx and j < Ny and k < Nz:
        if (px or (1 <= i < Nx - 1)) and (py or (1 <= j < Ny - 1)) and (pz or (1 <= k < Nz - 1)):
            # 1. Вычисляем ротор B (соседи по кругу на периодических осях)
            im = (i - 1) % Nx if px else i - 1
            jm = (j - 1) % Ny if py else j - 1
            km = (k - 1) % Nz if pz else k - 1
            curlBx = (Bz[i, j, k] - Bz[i, jm, k]) - (By[i, j, k] - By[i, j, km])
            curlBy = (Bx[i, j, k] - Bx[i, j, km]) - (Bz[i, j, k] - Bz[im, j, k])
            curlBz = (By[i, j, k] - By[im, j, k]) - (Bx[i, j, k] - Bx[i, jm, k])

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

                # Ток на шаге n + 1/2: закон Ампера на этом шаге требует именно
                # J^{n+1/2}, а не среднее J^n и J^{n+1/2}. Усреднение даёт ошибку
                # на полшага и линейную неустойчивость (см. docs/history/ej-stability.md).
                jx_half = jx_new
                jy_half = jy_new
                jz_half = jz_new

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
    damping_mask, src_cos, src_sin, src_x,
    amp_s_y, amp_c_y, amp_s_z, amp_c_z,
    Nx, Ny, Nz
):
    """Простой поглощающий слой на границах + мягкий источник наклонного пучка.

    ``src_cos``/``src_sin`` — гауссов профиль пучка, умноженный на ``cos``/``sin``
    поперечной фазы волнового фронта. ``amp_s_k``/``amp_c_k`` — множители
    ``amplitude_k·ramp·sin(ωt + ψ_k)`` и ``amplitude_k·ramp·cos(ωt + ψ_k)``
    для компоненты ``k``. Инжектируются обе поперечные компоненты: ``Ey`` —
    X-мода, ``Ez`` — O-мода. Набегание фазы ``ψ_z − ψ_y`` задаёт поляризацию
    (при равных амплитудах и ``ψ_z − ψ_y = ±90°`` — круговая).
    """
    # cuda.grid(3) = (x, y, z): самый быстрый поток (x) — вдоль непрерывной оси Z
    k, j, i = cuda.grid(3)
    if i < Nx and j < Ny and k < Nz:
        # 1. Мягкий источник на плоскости x = src_x:
        #    Ey — X-мода (B0 вдоль Z), Ez — O-мода (E вдоль B0).
        if i == src_x:
            Ey[i, j, k] += amp_s_y * src_cos[j, k] + amp_c_y * src_sin[j, k]
            Ez[i, j, k] += amp_s_z * src_cos[j, k] + amp_c_z * src_sin[j, k]

        # 2. Поглощение у границ бокса (адиабатический поглотитель)
        d = damping_mask[i, j, k]
        if d < 1.0:
            Ex[i, j, k] *= d
            Ey[i, j, k] *= d
            Ez[i, j, k] *= d
            Bx[i, j, k] *= d
            By[i, j, k] *= d
            Bz[i, j, k] *= d

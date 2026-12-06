"""Регрессионный тест устойчивости схемы E-J (см. ``docs/history/ej-stability.md``).

Историческая ошибка: ток в законе Ампера брался как среднее
``0.5·(J^n + J^{n+1/2})``, тогда как шаг ``n+1/2`` требует именно ``J^{n+1/2}``.
Это делало схему линейно неустойчивой при любой ненулевой плотности плазмы
(рост ∝ ``wp2_eff``), что приводило к взрывному росту поля на длинных прогонах.

Тест гоняет малый бокс с плазмой внутри (в отличие от ``nano``, где плотность
начинается вне домена) достаточно долго, чтобы на прежней схеме поле успело
разойтись, и проверяет, что оно остаётся ограниченным.
"""

import copy
import unittest

import numpy as np

from plasma_fdtd3d import config
from plasma_fdtd3d.plasma import prepare

try:
    from numba_cuda_mlir import cuda
    CUDA_AVAILABLE = cuda.is_available()
except Exception:  # pragma: no cover - зависит от окружения
    CUDA_AVAILABLE = False


def _plasma_config():
    """Малый бокс (на базе ``nano``) с плотной плазмой внутри домена."""
    cfg = copy.deepcopy(config.load_config("nano"))
    cfg["time"]["n_steps"] = 4000
    # Плазма начинается в 2 мм от края (бокс nano — 10 мм), к дальнему краю
    # ne достигает ~4·10^19 м^-3, wp2_eff ~ 2·10^-2 — режим, где прежняя
    # схема уверенно расходилась.
    cfg["physics"]["density_x_start"] = 0.002
    cfg["physics"]["density_gradient"] = 5.0e21
    cfg["physics"]["nu"] = 0.0
    cfg["absorber"]["pml_width"] = [8, 8, 0]
    return cfg


# Физические константы для фон-Неймановского анализа (СИ)
_C = 2.99792458e8
_EPS0 = 8.85418781e-12
_E = 1.60217663e-19
_ME = 9.1093837e-31


def _neumann_max_lambda(ne, scheme):
    """max|λ| линеаризованной 1D-схемы E-J (X-мода) по всем k.

    Перебирает волновые числа и для каждого строит матрицу перехода 4×4 по
    состоянию ``(Ey, Bz, Jx, Jy)``. Схема ``"new"`` — ток ``J^{n+1/2}``
    напрямую, ``"avg"`` — историческое усреднение ``0.5·(J^n + J^{n+1/2})``.
    """
    freq = 60.0e9
    dx = (_C / freq) / 20.0
    S = 0.5
    dt = S * dx / _C
    b0 = 2.0
    o = (_E * b0 / _ME) * dt / 2.0
    a = 1.0
    inv = 1.0 / (1.0 + o**2)
    wp2 = (ne * _E**2 / (_EPS0 * _ME)) * dt**2

    cx_x = inv * (a - o**2)
    cx_y = -inv * o * (1 + a)
    cx_e = -inv * o * wp2
    cy_x = inv * o * (1 + a)
    cy_y = inv * (a - o**2)
    cy_e = inv * wp2

    best = 0.0
    for m in range(1, 2001):
        kdx = np.pi * m / 2000.0
        t = np.exp(1j * kdx)
        e = t - 1.0
        A = 1.0 - 1.0 / t
        base = 1.0 + S**2 * A * e
        if scheme == "avg":
            re_e = base - 0.5 * cy_e
            re_b = -S * A
            re_x = -0.5 * cy_x
            re_y = -0.5 - 0.5 * cy_y
        else:
            re_e = base - cy_e
            re_b = -S * A
            re_x = -cy_x
            re_y = -cy_y
        M = np.array([
            [re_e, re_b, re_x, re_y],
            [-S * e, 1.0, 0.0, 0.0],
            [cx_e, 0.0, cx_x, cx_y],
            [cy_e, 0.0, cy_x, cy_y],
        ], dtype=complex)
        best = max(best, float(np.abs(np.linalg.eigvals(M)).max()))
    return best


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA-устройство недоступно")
class TestStability(unittest.TestCase):
    def test_field_stays_bounded_with_plasma(self):
        from plasma_fdtd3d.simulation import run

        cfg = _plasma_config()
        params = prepare(cfg)
        self.assertGreater(params.wp2_eff.max(), 1.0e-2,
                           "плазма должна реально присутствовать в боксе")

        result = run(params, cfg)

        for name, arr in result.fields.items():
            self.assertTrue(np.isfinite(arr).all(), f"{name}: NaN/Inf")

        # На исправленной схеме максимум (вблизи источника) ~0.3; прежняя
        # схема на том же прогоне давала max|E| ~ 6.6. Порог 1.0 разводит
        # эти режимы с запасом.
        max_e = max(np.abs(result.fields[c]).max()
                    for c in ("Ex", "Ey", "Ez"))
        self.assertLess(max_e, 1.0,
                        f"поле разошлось: max|E| = {max_e:.3e}")


class TestNeumann(unittest.TestCase):
    """Фон-Неймановский анализ схемы E-J (чистый NumPy, без CUDA)."""

    def test_new_scheme_neutrally_stable(self):
        for ne in (2.0e19, 2.0e20):
            lam = _neumann_max_lambda(ne, "new")
            self.assertLess(lam - 1.0, 1e-9,
                            f"ne={ne:.0e}: max|λ| = {lam:.10f}")

    def test_averaged_scheme_is_unstable(self):
        # Историческая ошибка: усреднение 0.5·(J^n + J^{n+1/2}) раскачивало
        # схему тем сильнее, чем выше плотность.
        lam1 = _neumann_max_lambda(2.0e19, "avg")
        lam2 = _neumann_max_lambda(2.0e20, "avg")
        self.assertGreater(lam1, 1.0)
        self.assertGreater(lam2, lam1)


if __name__ == "__main__":
    unittest.main()

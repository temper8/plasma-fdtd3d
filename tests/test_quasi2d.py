"""Регрессионный тест квази-2D-среза (тонкий Z, ось без PML периодическая).

Историческая ошибка: ось с ``pml_width[axis] == 0`` не обновлялась в граничных
слоях, из-за чего работала как жёсткая стенка ``Ey = 0``. На тонком срезе
(``Nz = 4``) вынужденная мода имеет эффективное ``k_z ~ 1/dx``, оказывается
закритичной и волна не переносится вдоль x — поле гаснет за пару ячеек даже в
вакууме. Теперь такая ось трактуется как периодическая (см. ``docs/numerics.md``).

Отдельный случай — ``Nz = 1`` с периодической Z: это строго двумерная
постановка (все производные по z равны нулю), см. ``test_nz1_is_exact_2d``.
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


def _vacuum_thin_config(Nz=4):
    """Вакуумный бокс с тонким Z (``Nz`` слоёв) и PML только по X/Y."""
    cfg = copy.deepcopy(config.load_config("nano"))
    cfg["grid"].update(Nx=100, Ny=80, Nz=Nz)
    cfg["absorber"]["pml_width"] = [10, 10, 0]
    cfg["physics"]["density_gradient"] = 0.0
    cfg["time"]["n_steps"] = 900
    cfg["output"]["frame_every"] = 100
    return cfg


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA-устройство недоступно")
class TestQuasi2D(unittest.TestCase):
    def test_wave_propagates_with_periodic_z(self):
        from plasma_fdtd3d.simulation import run

        cfg = _vacuum_thin_config()
        params = prepare(cfg)
        # Z без PML должна быть признана периодической
        self.assertEqual(params.periodic, (False, False, True))

        result = run(params, cfg)
        ey = np.abs(result.frames["Ey"][-1]).max(axis=1)  # профиль по x
        near = ey[params.src_x:params.src_x + 4].max()
        far = ey[60]
        self.assertGreater(far, 0.2 * near,
                           f"волна не дошла до x=60: near={near:.2e}, far={far:.2e}")
        self.assertGreater(far, 1e-2, f"слишком слабое поле: far={far:.2e}")

    def test_nz1_is_exact_2d(self):
        """``Nz = 1`` + периодическая Z — строго двумерная постановка.

        Все производные по z тождественно нулевы (сосед по кругу — та же ячейка),
        поэтому остаётся только мода (Ex, Ey, Bz), а Ez, Bx и By — точно нули.
        """
        from plasma_fdtd3d.simulation import run

        cfg = _vacuum_thin_config(Nz=1)
        params = prepare(cfg)
        self.assertEqual(params.Nz, 1)
        self.assertEqual(params.periodic, (False, False, True))

        result = run(params, cfg)
        ey = np.abs(result.frames["Ey"][-1]).max(axis=1)  # профиль по x
        near = ey[params.src_x:params.src_x + 4].max()
        far = ey[60]
        self.assertGreater(far, 0.2 * near,
                           f"волна не дошла до x=60: near={near:.2e}, far={far:.2e}")

        # Внеплоскостные компоненты в 2D не возбуждаются вообще
        for name in ("Ez", "Bx", "By"):
            self.assertEqual(float(np.abs(result.fields[name]).max()), 0.0,
                             f"{name} должен быть нулём в 2D")


if __name__ == "__main__":
    unittest.main()

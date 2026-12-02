"""plasma_fdtd3d — прототип 3D FDTD-решателя для X-моды в замагниченной плазме.

Пакет разбит на модули:
- ``config``        — загрузка TOML и разбор CLI;
- ``kernels``       — ядра CUDA C (NVRTC через CuPy);
- ``plasma``        — подготовка профилей и коэффициентов (CPU, FP64);
- ``simulation``    — аллокация на GPU и временной цикл;
- ``output``        — сохранение результатов;
- ``visualization`` — анимация и графики.

Точка входа: ``python -m plasma_fdtd3d [config]``.
"""

from .plasma import SimParams, prepare
from .simulation import SimResult, run

__all__ = ["SimParams", "prepare", "SimResult", "run"]

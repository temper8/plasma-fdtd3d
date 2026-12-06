"""Запуск 3D FDTD на GPU: аллокация полей и временной цикл.

Модуль не занимается визуализацией — он возвращает поля и кадры вызывающей
стороне (см. ``__main__``). Пошаговое продвижение вынесено в класс
:class:`Simulation`, поверх которого собран пакетный прогон :func:`run`.
"""

import logging
import math
import time
from dataclasses import dataclass

import cupy as cp
import numpy as np
from numba_cuda_mlir import cuda

from .config import plot_components
from .kernels import (
    apply_damping_and_source_kernel,
    update_B_kernel,
    update_EJ_kernel,
)
from .plasma import C, SimParams

logger = logging.getLogger(__name__)


def _select_device(cfg):
    """Делает текущим CUDA-устройство из ``[compute].device``.

    Ключ необязателен (по умолчанию 0) и нужен только для программного запуска:
    в CLI устройство задаётся флагом ``--gpu``, который этот ключ перекрывает.
    Возвращает индекс устройства; при выходе за диапазон доступных — ``ValueError``.
    """
    index = int(cfg.get("compute", {}).get("device", 0))
    n_devices = cp.cuda.runtime.getDeviceCount()
    if not 0 <= index < n_devices:
        raise ValueError(
            f"CUDA-устройство {index} недоступно: найдено устройств — {n_devices}")
    cp.cuda.Device(index).use()   # аллокации cupy
    cuda.select_device(index)     # ядра numba-cuda-mlir
    return index


def _gpu_name(index):
    """Имя CUDA-устройства, на котором идёт расчёт."""
    return cp.cuda.runtime.getDeviceProperties(index)["name"].decode()


@dataclass
class SimResult:
    """Результат расчёта: финальные поля, кадры и метрики производительности."""

    params: SimParams
    fields: dict        # имя компоненты -> numpy-массив (Nx, Ny, Nz)
    frames: dict        # имя компоненты -> (n_frames, Nx, Ny), либо None
    elapsed: float
    mcells_per_sec: float
    plot_components: tuple = ("Ey",)  # компоненты кадров и финальных графиков


class Simulation:
    """Расчёт на GPU с пошаговым продвижением.

    Аллоцирует поля и безразмерные коэффициенты, прогревает JIT и продвигает
    время методом :meth:`step`. Поля живут на GPU; центральный срез для
    отображения забирается через :meth:`frame`. Параметры источника
    (амплитуды, ``phase_ez_deg``, ``ramp_steps``) читаются из ``cfg['source']``
    на каждом шаге, поэтому их можно менять на ходу; для смены угла пучка есть
    :meth:`set_source_angle`.
    """

    def __init__(self, params, cfg):
        self.params = params
        self.cfg = cfg
        self.source = cfg["source"]

        self.Nx, self.Ny, self.Nz = params.Nx, params.Ny, params.Nz
        self.n_steps = params.n_steps
        self.S = params.S
        self.threads_per_block = params.threads_per_block
        self.frame_every = cfg["output"]["frame_every"]
        self.plot_components = tuple(plot_components(cfg))
        self.src_x = params.src_x
        self.omega0 = params.omega0
        self.dt = params.dt
        self.px, self.py, self.pz = params.periodic

        # Оси переставляются так, чтобы быстрый поток (x) шёл вдоль непрерывной Z
        self.blocks_per_grid = (
            math.ceil(self.Nz / self.threads_per_block[0]),
            math.ceil(self.Ny / self.threads_per_block[1]),
            math.ceil(self.Nx / self.threads_per_block[2]),
        )

        self.device_index = _select_device(cfg)
        logger.info("GPU: %s (устройство %d)",
                    _gpu_name(self.device_index), self.device_index)

        def zeros():
            return cp.zeros((self.Nx, self.Ny, self.Nz), dtype=cp.float32)

        # --- Загрузка всех массивов в VRAM GPU в FP32 ---
        self.Ex, self.Ey, self.Ez = zeros(), zeros(), zeros()
        self.Bx, self.By, self.Bz = zeros(), zeros(), zeros()
        self.Jx, self.Jy, self.Jz = zeros(), zeros(), zeros()

        self._fields = {"Ex": self.Ex, "Ey": self.Ey, "Ez": self.Ez,
                        "Bx": self.Bx, "By": self.By, "Bz": self.Bz,
                        "Jx": self.Jx, "Jy": self.Jy, "Jz": self.Jz}
        self.frame_fields = {name: self._fields[name]
                             for name in self.plot_components}

        self.wp2_eff = cp.asarray(params.wp2_eff, dtype=cp.float32)
        self.Ox, self.Oy = zeros(), zeros()
        self.Oz = cp.asarray(params.Oz, dtype=cp.float32)
        self.alpha = cp.asarray(params.alpha, dtype=cp.float32)
        self.inv_1_O2 = cp.asarray(params.inv_1_O2, dtype=cp.float32)
        self.damping_mask = cp.asarray(params.damping_mask, dtype=cp.float32)
        self.src_cos = cp.asarray(params.src_cos, dtype=cp.float32)
        self.src_sin = cp.asarray(params.src_sin, dtype=cp.float32)

        # Сетка поперечных координат (CPU, FP64) для пересчёта угла пучка на ходу
        self._src_profile = np.asarray(params.src_profile)
        self._Y2, self._Z2 = np.meshgrid(
            (np.arange(self.Ny, dtype=np.float64) - self.Ny / 2.0) * params.dx,
            (np.arange(self.Nz, dtype=np.float64) - self.Nz / 2.0) * params.dx,
            indexing="ij")

        self.step_index = 0

        self._warmup()

    def _warmup(self):
        """Прогрев JIT-компиляции всех трёх ядер перед основным циклом.

        Выполняется один шаг, но поля стартуют нулевыми, а источник на шаге 0
        ещё выключен (``ramp = 0``), поэтому результат остаётся нулевым —
        компилируются все ядра, а детерминизм не нарушается. ``step_index``
        возвращается к нулю.
        """
        logger.debug("Прогрев JIT-компиляции")
        self._advance_one()
        self.step_index = 0
        cuda.synchronize()

    def set_source_angle(self, poloidal_deg=None, toroidal_deg=None):
        """Меняет углы пучка и пересчитывает поперечную фазу источника.

        Пересчитываются только ``src_cos``/``src_sin`` (профиль пучка от угла
        не зависит) и обновляется ``params.theta_p``; повторный ``prepare()``
        не нужен. Аргумент ``None`` оставляет соответствующий угол как есть.
        """
        if poloidal_deg is not None:
            self.source["poloidal_angle_deg"] = float(poloidal_deg)
        if toroidal_deg is not None:
            self.source["toroidal_angle_deg"] = float(toroidal_deg)
        theta_p = math.radians(self.source.get("poloidal_angle_deg", 0.0))
        theta_t = math.radians(self.source.get("toroidal_angle_deg", 0.0))
        for key, theta in (("poloidal_angle_deg", theta_p),
                           ("toroidal_angle_deg", theta_t)):
            if abs(theta) >= 0.5 * math.pi:
                raise ValueError(f"source.{key} должен быть меньше 90° по модулю")
        k0 = self.omega0 / C
        phase = -k0 * (self._Y2 * math.sin(theta_p)
                       + self._Z2 * math.sin(theta_t))
        self.src_cos = cp.asarray(self._src_profile * np.cos(phase),
                                  dtype=cp.float32)
        self.src_sin = cp.asarray(self._src_profile * np.sin(phase),
                                  dtype=cp.float32)
        self.params.theta_p = theta_p

    def _advance_one(self):
        """Один шаг по времени (три ядра)."""
        step = self.step_index
        source = self.source
        # Плавное включение источника (ramp-up). Временная и поперечная фазы
        # пучка идут в ядро раздельно: sin(ωt + φ) = sin(ωt)·cos φ + cos(ωt)·sin φ.
        ramp = min(1.0, step / source["ramp_steps"])
        phase = self.omega0 * step * self.dt
        # Амплитуды компонент: A_ey — X-мода (Ey), A_ez — O-мода (Ez).
        # Разность фаз ψz = phase_ez_deg между Ez и Ey задаёт поляризацию:
        # при ψz = ±90° и A_ey = A_ez источник круговой.
        a_ey = source["amplitude_ey"]
        a_ez = source.get("amplitude_ez", 0.0)
        psi_z = math.radians(source.get("phase_ez_deg", 0.0))
        amp_s_y = np.float32(a_ey * ramp * math.sin(phase))
        amp_c_y = np.float32(a_ey * ramp * math.cos(phase))
        amp_s_z = np.float32(a_ez * ramp * math.sin(phase + psi_z))
        amp_c_z = np.float32(a_ez * ramp * math.cos(phase + psi_z))

        update_B_kernel[self.blocks_per_grid, self.threads_per_block](
            self.Ex, self.Ey, self.Ez, self.Bx, self.By, self.Bz,
            np.float32(self.S), self.Nx, self.Ny, self.Nz,
            self.px, self.py, self.pz,
        )
        update_EJ_kernel[self.blocks_per_grid, self.threads_per_block](
            self.Ex, self.Ey, self.Ez, self.Bx, self.By, self.Bz,
            self.Jx, self.Jy, self.Jz,
            self.wp2_eff, self.Ox, self.Oy, self.Oz,
            self.alpha, self.inv_1_O2,
            np.float32(self.S), self.Nx, self.Ny, self.Nz,
            self.px, self.py, self.pz,
        )
        apply_damping_and_source_kernel[self.blocks_per_grid, self.threads_per_block](
            self.Ex, self.Ey, self.Ez, self.Bx, self.By, self.Bz,
            self.damping_mask, self.src_cos, self.src_sin, self.src_x,
            amp_s_y, amp_c_y, amp_s_z, amp_c_z,
            self.Nx, self.Ny, self.Nz,
        )
        self.step_index += 1

    def step(self, n=1):
        """Продвигает расчёт на ``n`` шагов по времени."""
        for _ in range(n):
            self._advance_one()

    def sync(self):
        """Дожидается завершения ядер на GPU."""
        cuda.synchronize()

    def frame(self, component):
        """Центральный срез ``(Nx, Ny)`` компоненты на CPU (numpy, float32)."""
        return cp.asnumpy(self._fields[component][:, :, self.Nz // 2])

    def frame_magnitude(self, components=("Ex", "Ey", "Ez")):
        """Модуль поля на центральном срезе, посчитанный на GPU.

        Один перенос device→host вместо переноса каждой компоненты по
        отдельности — используется вьювером для отображения ``|E|``.
        """
        acc = None
        for name in components:
            v = self._fields[name][:, :, self.Nz // 2]
            term = v * v
            acc = term if acc is None else acc + term
        return cp.asnumpy(cp.sqrt(acc))

    def fields(self):
        """Финальные поля всех компонент на CPU (numpy, float32)."""
        return {name: cp.asnumpy(arr) for name, arr in self._fields.items()}

    def run(self, collect_frames=True):
        """Пакетный прогон всех ``n_steps`` шагов.

        :param collect_frames: собирать ли центральные срезы для анимации.
        :returns: :class:`SimResult` с полями, кадрами и метриками.
        """
        frames = {name: [] for name in self.plot_components} if collect_frames else {}

        logger.debug("Старт временного цикла: %d шагов", self.n_steps)
        t0 = time.perf_counter()
        for _ in range(self.n_steps):
            self._advance_one()
            # Сохраняем центральный срез каждой выбранной компоненты для анимации
            if collect_frames and self.step_index % self.frame_every == 0:
                for name, field in self.frame_fields.items():
                    frames[name].append(cp.asnumpy(field[:, :, self.Nz // 2]))
        cuda.synchronize()
        logger.debug("Временной цикл завершён")
        elapsed = time.perf_counter() - t0
        mcells_per_sec = (self.Nx * self.Ny * self.Nz * self.n_steps) / elapsed / 1e6

        frames_arr = {name: (np.stack(chunks) if chunks else None)
                      for name, chunks in frames.items()}

        return SimResult(
            params=self.params,
            fields=self.fields(),
            frames=frames_arr,
            elapsed=elapsed,
            mcells_per_sec=mcells_per_sec,
            plot_components=self.plot_components,
        )


def run(params, cfg):
    """Выполняет расчёт на GPU и возвращает :class:`SimResult`.

    Пакетная обёртка над :class:`Simulation` — поведение прежнее.

    :param params: подготовленные параметры (:func:`plasma.prepare`).
    :param cfg: словарь конфигурации (нужны секции ``source`` и ``output``).
    """
    return Simulation(params, cfg).run()

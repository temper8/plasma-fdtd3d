"""Вьювер расчёта в реальном времени (Tkinter).

Запуск::

    pfdtd-live [config]

Показывает центральный срез поля и продвигает расчёт пошагово, без сохранения
результатов (папка ``output/`` не создаётся). Управление: выбор конфига,
пуск/пауза, один шаг, сброс, скорость (шагов на кадр), прореживание картинки,
выбор отображаемой компоненты и живые параметры источника — полоидальный угол
пучка, ``amplitude_ey``, ``amplitude_ez`` и ``phase_ez_deg``. Угол пересчитывает
поперечную фазу источника на лету (:meth:`Simulation.set_source_angle`),
остальные читаются ядром на каждом шаге.

Физика (``freq``, ``b0``, профиль плотности, поглотитель) на ходу не меняется:
это требует повторного :func:`plasma.prepare` и переаллокации полей. Смена
таких параметров — через выбор другого конфига.
"""

import argparse
import logging
import math
import sys
import time

import numpy as np
from matplotlib.figure import Figure

from .config import CONFIG_DIR, load_config, meta, resolve_config_path
from .plasma import prepare
from .simulation import Simulation
from .visualization import (_axes, _beam_axis, _draw_density_contours,
                            BEAM_ARROW_ALPHA, BEAM_ARROW_COLOR, BEAM_ARROW_HALFY,
                            BEAM_ARROW_SCALE, BEAM_ARROW_STYLE, BEAM_ARROW_XMAX)

logger = logging.getLogger("plasma_fdtd3d")

# Отображаемые величины: |E| по умолчанию, иначе одна компонента поля
DISPLAY_COMPONENTS = ("|E|", "Ey", "Ez", "Ex")

# Пределы и шаг слайдеров источника
ANGLE_LIMIT_DEG = 45.0
AMPLITUDE_MAX = 2.0
PHASE_LIMIT_DEG = 180.0

# Целевой темп отрисовки, кадров/с (расчёт подстраивается шагами на кадр)
TARGET_FPS = 30.0


class LiveViewer:
    """Окно Tkinter: поле в реальном времени и панель управления расчётом."""

    def __init__(self, config_name=None, gpu=None):
        import tkinter as tk
        from tkinter import messagebox, ttk

        self._tk = tk
        self._messagebox = messagebox

        self.gpu = gpu
        self.sim = None
        self.params = None
        self.cfg = None
        self.current_config = None
        self.running = False
        self._after_id = None
        self._pending_angle = None
        self._vmax = 0.0
        self._last_tick = None
        self._fps = 0.0
        self._image = None
        self._arrow = None
        self._colorbar = None

        self.root = tk.Tk()
        self.root.title("pfdtd-live — расчёт в реальном времени")

        self._build_controls(ttk)

        self._fig = Figure(figsize=(9.0, 5.0), constrained_layout=True)
        self._ax = self._fig.add_subplot(111)

        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        self._canvas = FigureCanvasTkAgg(self._fig, master=self.root)
        self._canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self._status = tk.Label(self.root, text="", anchor="w", font=("Consolas", 9))
        self._status.pack(side=tk.BOTTOM, fill=tk.X)

        names = self._available_configs()
        if config_name is None and names:
            config_name = names[0]
        if config_name:
            self.load_config(config_name)

    # --- Панель управления -------------------------------------------------
    def _build_controls(self, ttk):
        tk = self._tk
        bar = tk.Frame(self.root)
        bar.pack(side=tk.TOP, fill=tk.X)

        # Выбор конфига
        row = tk.Frame(bar)
        row.pack(side=tk.TOP, fill=tk.X, padx=6, pady=(4, 2))
        tk.Label(row, text="Конфигурация:").pack(side=tk.LEFT)
        self._config_var = tk.StringVar()
        combo = ttk.Combobox(row, textvariable=self._config_var, state="readonly",
                             width=28, values=self._available_configs())
        combo.pack(side=tk.LEFT, padx=4)
        combo.bind("<<ComboboxSelected>>",
                   lambda _e: self.load_config(self._config_var.get()))

        # Кнопки прогона
        self._run_btn = tk.Button(row, text="▶", width=3, command=self.toggle_run)
        self._run_btn.pack(side=tk.LEFT, padx=(8, 2))
        tk.Button(row, text="Шаг", command=self.step_once).pack(side=tk.LEFT, padx=2)
        tk.Button(row, text="Сброс", command=self.reset).pack(side=tk.LEFT, padx=2)

        tk.Label(row, text="  Компонента:").pack(side=tk.LEFT)
        self._component_var = tk.StringVar(value=DISPLAY_COMPONENTS[0])
        comp = ttk.Combobox(row, textvariable=self._component_var, state="readonly",
                            width=6, values=DISPLAY_COMPONENTS)
        comp.pack(side=tk.LEFT, padx=4)
        comp.bind("<<ComboboxSelected>>", lambda _e: self.render())

        self._stride_var = tk.BooleanVar(value=False)
        tk.Checkbutton(row, text="Прореживать ×2", variable=self._stride_var,
                       command=self.render).pack(side=tk.LEFT, padx=8)

        # Слайдеры: скорость и параметры источника
        sliders = tk.Frame(bar)
        sliders.pack(side=tk.TOP, fill=tk.X, padx=6, pady=2)

        self._speed_scale = self._slider(
            sliders, "Скорость, шагов/кадр", 1, 200, 20, 1, None)
        self._angle_scale = self._slider(
            sliders, "Угол, °", -ANGLE_LIMIT_DEG, ANGLE_LIMIT_DEG, 0, 1,
            self._on_angle)
        self._aey_scale = self._slider(
            sliders, "A_ey", 0.0, AMPLITUDE_MAX, 1.0, 0.05, self._on_aey)
        self._aez_scale = self._slider(
            sliders, "A_ez", 0.0, AMPLITUDE_MAX, 0.0, 0.05, self._on_aez)
        self._phase_scale = self._slider(
            sliders, "φ_ez, °", -PHASE_LIMIT_DEG, PHASE_LIMIT_DEG, 0.0, 5.0,
            self._on_phase)

    def _slider(self, parent, label, lo, hi, init, resolution, command):
        tk = self._tk
        cell = tk.Frame(parent)
        cell.pack(side=tk.LEFT, padx=6)
        tk.Label(cell, text=label).pack(side=tk.TOP)
        scale = tk.Scale(cell, from_=lo, to=hi, resolution=resolution,
                         orient=tk.HORIZONTAL, length=150, command=command)
        scale.set(init)
        scale.pack(side=tk.TOP)
        return scale

    # --- Живые параметры источника ----------------------------------------
    def _on_angle(self, value):
        self._pending_angle = float(value)
        # На паузе применяем сразу; в прогоне — на ближайшем тике, чтобы
        # пересчёт фазы источника не тормозил перетаскивание слайдера.
        if not self.running:
            self._apply_pending_angle()

    def _on_aey(self, value):
        if self.cfg:
            self.cfg["source"]["amplitude_ey"] = float(value)

    def _on_aez(self, value):
        if self.cfg:
            self.cfg["source"]["amplitude_ez"] = float(value)

    def _on_phase(self, value):
        if self.cfg:
            self.cfg["source"]["phase_ez_deg"] = float(value)

    def _apply_pending_angle(self):
        if self.sim is None or self._pending_angle is None:
            return
        self.sim.set_source_angle(poloidal_deg=self._pending_angle)
        self._pending_angle = None
        self._update_arrow()

    # --- Загрузка и пересборка --------------------------------------------
    def load_config(self, name):
        self.running = False
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None
        try:
            cfg = load_config(name)
        except FileNotFoundError as exc:
            self._messagebox.showerror("Ошибка", str(exc))
            return
        if self.gpu is not None:
            cfg.setdefault("compute", {})["device"] = self.gpu

        self.cfg = cfg
        self.current_config = name
        self._config_var.set(name)
        self.params = prepare(cfg)

        # Сбрасываем поля и метрики: тот же конфиг с нуля
        self.sim = Simulation(self.params, cfg)
        self._vmax = 0.0
        self._fps = 0.0
        self._last_tick = None

        # Слайдеры синхронизируются со значениями конфига
        source = cfg["source"]
        self._angle_scale.set(source.get("poloidal_angle_deg", 0.0))
        self._aey_scale.set(source.get("amplitude_ey", 1.0))
        self._aez_scale.set(source.get("amplitude_ez", 0.0))
        self._phase_scale.set(source.get("phase_ez_deg", 0.0))
        self._pending_angle = None

        self._build_axes()
        self.render()

    def reset(self):
        if self.current_config:
            self.load_config(self.current_config)

    def _build_axes(self):
        """Пересобирает фигуру под текущий конфиг: изображение, контуры, стрелку."""
        # Полная пересборка фигуры: так не остаётся осиротевших colorbar/легенд
        # при повторной загрузке конфига.
        self._fig.clear()
        self._colorbar = None
        self._arrow = None
        ax = self._fig.add_subplot(111)
        self._ax = ax
        ax.set_xlabel("X (см) — направление вглубь плазмы")
        ax.set_ylabel("Y (см)")

        extent, contour_x, contour_y = _axes(self.params)
        self._extent = extent

        zero = np.zeros((self.params.Nx, self.params.Ny), dtype=np.float32)
        self._image = ax.imshow(zero.T, origin="lower", extent=extent,
                                cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
        self._colorbar = self._fig.colorbar(self._image, ax=ax,
                                            label="Поле (безразм.)")

        ne_slice = self.params.ne[:, :, self.params.Nz // 2]
        _draw_density_contours(ax, contour_x, contour_y, ne_slice,
                               self.cfg["visualization"])

        self._update_arrow()

    def _update_arrow(self):
        if self.sim is None or self._image is None:
            return
        if self._arrow is not None:
            self._arrow.remove()
        extent = self._extent
        sx = self.params.src_x * self.params.dx * 100.0
        ex, ey = _beam_axis(sx, math.degrees(self.sim.params.theta_p),
                            extent[1] * BEAM_ARROW_XMAX,
                            extent[3] * BEAM_ARROW_HALFY)
        self._arrow = self._ax.annotate(
            "", xy=(sx + BEAM_ARROW_SCALE * (ex - sx), BEAM_ARROW_SCALE * ey),
            xytext=(sx, 0.0),
            arrowprops=dict(arrowstyle=BEAM_ARROW_STYLE, color=BEAM_ARROW_COLOR,
                            lw=1.4, alpha=BEAM_ARROW_ALPHA), zorder=4)
        self._canvas.draw_idle()

    # --- Отрисовка и цикл --------------------------------------------------
    def _slice(self):
        """Срез выбранной компоненты на CPU (без накопления)."""
        component = self._component_var.get()
        if component == "|E|":
            ex = self.sim.frame("Ex")
            ey = self.sim.frame("Ey")
            ez = self.sim.frame("Ez")
            return np.sqrt(ex * ex + ey * ey + ez * ez)
        return self.sim.frame(component)

    def render(self):
        if self.sim is None or self._image is None:
            return
        data = self._slice()
        stride = 2 if self._stride_var.get() else 1
        shown = data[::stride, ::stride]

        # Шкала растёт монотонно — картинка не «дрожит» на каждом кадре
        self._vmax = max(self._vmax, float(np.abs(shown).max()))
        vmax = self._vmax if self._vmax > 0.0 else 1.0
        if self._component_var.get() == "|E|":
            self._image.set_clim(0.0, vmax)
        else:
            self._image.set_clim(-vmax, vmax)
        self._image.set_data(shown.T)

        title = meta(self.cfg).get("title") or self.current_config
        self._ax.set_title(f"{title} — {self._component_var.get()} "
                           f"({self.params.freq / 1e9:.0f} ГГц)")
        self._canvas.draw_idle()
        self._update_status()

    def _update_status(self):
        steps = self.sim.step_index if self.sim else 0
        total = self.sim.n_steps if self.sim else 0
        angle = self._angle_scale.get()
        self._status.config(
            text=f"шаг {steps}/{total} | {self._fps:.1f} fps | "
                 f"θ_p = {angle:+.0f}° | {self.current_config}")

    def _tick(self):
        self._after_id = None
        self._apply_pending_angle()

        t0 = time.perf_counter()
        if self.sim is not None and self.sim.step_index < self.sim.n_steps:
            n = int(self._speed_scale.get())
            n = min(n, self.sim.n_steps - self.sim.step_index)
            self.sim.step(n)
            self.sim.sync()
        self.render()

        dt = time.perf_counter() - t0
        if dt > 0:
            self._fps = 0.7 * self._fps + 0.3 * (1.0 / dt)

        if self.sim is not None and self.sim.step_index >= self.sim.n_steps:
            self.running = False
            self._run_btn.config(text="▶")
            self._update_status()
            return

        if self.running:
            delay = max(1, int(1000.0 / TARGET_FPS - dt * 1000.0))
            self._after_id = self.root.after(delay, self._tick)

    def toggle_run(self):
        self.running = not self.running
        self._run_btn.config(text="⏸" if self.running else "▶")
        if self.running and self._after_id is None:
            self._tick()

    def step_once(self):
        if self.running:
            return
        self._apply_pending_angle()
        if self.sim is not None and self.sim.step_index < self.sim.n_steps:
            self.sim.step(int(self._speed_scale.get()))
            self.sim.sync()
        self._fps = 0.0
        self.render()

    def run(self):
        self.root.mainloop()

    @staticmethod
    def _available_configs():
        return sorted(p.stem for p in CONFIG_DIR.glob("*.toml"))


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="pfdtd-live",
        description="Расчёт в реальном времени (Tkinter): поле без сохранения",
    )
    parser.add_argument("config", nargs="?",
                        help="имя конфига в configs/ (по умолчанию — первый)")
    parser.add_argument("--gpu", type=int, default=None,
                        help="индекс CUDA-устройства (перекрывает [compute].device)")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    try:
        import tkinter  # noqa: F401
    except Exception as exc:  # pragma: no cover - зависит от окружения
        print(f"Tkinter недоступен: {exc}", file=sys.stderr)
        raise SystemExit(1)
    logging.basicConfig(level=logging.WARNING)
    LiveViewer(args.config, gpu=args.gpu).run()


if __name__ == "__main__":
    main()

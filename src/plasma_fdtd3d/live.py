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

Отзывчивость интерфейса:

* после первого полного кадра обновляется только область осей (blitting) —
  статичные контуры, легенда и подписи не перерисовываются;
* картинка по умолчанию прореживается до :data:`MAX_RENDER_PX` по стороне,
  рисуется с ``interpolation="nearest"`` и без ``constrained_layout``;
* цветовая шкала пересчитывается не каждый кадр, а лишь при заметном росте
  максимума поля (:data:`CLIM_GROWTH`);
* шаг продвигается порциями, и между порциями управление возвращается
  Tk (``root.after``), поэтому слайдеры и кнопки не «залипают»;
* угол применяется по отпусканию слайдера, а не на каждое движение.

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

from .config import (available_configs, grouped_configs, load_config, meta,
                     select_address, split_address)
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
# Бюджет физики на один тик: больше шагов за раз не запускаем, чтобы управление
# успевало обрабатывать события (слайдер — потолок, бюджет — ограничитель)
STEP_BUDGET_MS = 40.0

# Авто-прореживание: сторона отображаемой картинки не больше стольких пикселей
MAX_RENDER_PX = 600
# Цветовая шкала пересчитывается при росте максимума поля на столько процентов
CLIM_GROWTH = 1.05
# Слайдер скорости логарифмический: шагов/кадр = 2 ** (значение / 10)
SPEED_SLIDER_TO = 100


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
        self._clim_vmax = None
        self._auto_stride = 1
        self._bg = None
        self._image = None
        self._arrow = None
        self._colorbar = None
        self._contours = None
        self._legend = None
        self._fps = 0.0
        self._last_step_ms = 0.0
        self._last_render_ms = 0.0
        self._per_step_ms = 0.0
        self._resize_after = None
        self._last_size = None

        self.root = tk.Tk()
        self.root.title("pfdtd-live — расчёт в реальном времени")

        self._start_config = config_name
        self._build_controls(ttk)

        self._fig = Figure(figsize=(9.0, 5.0), constrained_layout=False)
        self._ax = self._fig.add_subplot(111)

        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        self._canvas = FigureCanvasTkAgg(self._fig, master=self.root)
        self._canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self._status = tk.Label(self.root, text="", anchor="w", font=("Consolas", 9))
        self._status.pack(side=tk.BOTTOM, fill=tk.X)

        self.root.bind("<Configure>", self._on_configure)

        setup0, run0 = select_address(self._start_config)
        if setup0:
            self.load_config(f"{setup0}/{run0}")

    # --- Панель управления -------------------------------------------------
    def _build_controls(self, ttk):
        tk = self._tk
        bar = tk.Frame(self.root)
        bar.pack(side=tk.TOP, fill=tk.X)

        # Выбор конфига: сначала связка, затем прогон внутри неё
        row = tk.Frame(bar)
        row.pack(side=tk.TOP, fill=tk.X, padx=6, pady=(4, 2))
        self._groups = grouped_configs()
        setup0, run0 = select_address(self._start_config)
        tk.Label(row, text="Модель:").pack(side=tk.LEFT)
        self._setup_var = tk.StringVar(value=setup0)
        setup_combo = ttk.Combobox(row, textvariable=self._setup_var,
                                   state="readonly", width=14,
                                   values=[s for s, _ in self._groups])
        setup_combo.pack(side=tk.LEFT, padx=4)
        setup_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_setup())
        tk.Label(row, text="Прогон:").pack(side=tk.LEFT)
        self._run_var = tk.StringVar(value=run0)
        self._run_combo = ttk.Combobox(row, textvariable=self._run_var,
                                       state="readonly", width=24,
                                       values=self._runs_of(setup0))
        self._run_combo.pack(side=tk.LEFT, padx=4)
        self._run_combo.bind(
            "<<ComboboxSelected>>",
            lambda _e: self.load_config(
                f"{self._setup_var.get()}/{self._run_var.get()}"))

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
        comp.bind("<<ComboboxSelected>>", self._on_component)

        self._full_res_var = tk.BooleanVar(value=False)
        tk.Checkbutton(row, text="Полное разрешение", variable=self._full_res_var,
                       command=self.render).pack(side=tk.LEFT, padx=8)

        # Бесконечный прогон (только на текущую сессию вьювера)
        self._unlimited_var = tk.BooleanVar(value=False)
        tk.Checkbutton(row, text="Бесконечно (до ⏹)", variable=self._unlimited_var,
                       command=self._update_status).pack(side=tk.LEFT, padx=8)

        # Слайдеры: скорость и параметры источника
        sliders = tk.Frame(bar)
        sliders.pack(side=tk.TOP, fill=tk.X, padx=6, pady=2)

        # Скорость — логарифмический слайдер (шагов/кадр = 2 ** (значение / 10))
        speed_cell = tk.Frame(sliders)
        speed_cell.pack(side=tk.LEFT, padx=6)
        self._speed_label = tk.Label(speed_cell, text="Скорость, шагов/кадр: 5")
        self._speed_label.pack(side=tk.TOP)
        self._speed_scale = tk.Scale(speed_cell, from_=0, to=SPEED_SLIDER_TO,
                                     resolution=1, orient=tk.HORIZONTAL,
                                     length=150, command=self._on_speed)
        self._speed_scale.set(self._steps_to_slider(5))
        self._speed_scale.pack(side=tk.TOP)

        self._angle_scale = self._slider(
            sliders, "Угол, °", -ANGLE_LIMIT_DEG, ANGLE_LIMIT_DEG, 0, 1,
            self._on_angle)
        # Угол применяем по отпусканию, а не на каждое движение слайдера
        self._angle_scale.bind("<ButtonRelease-1>",
                               lambda _e: self._apply_pending_angle())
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

    # --- Скорость (логарифмический слайдер) --------------------------------
    @staticmethod
    def _slider_to_steps(value):
        return max(1, int(round(2.0 ** (float(value) / 10.0))))

    @staticmethod
    def _steps_to_slider(steps):
        return int(round(10.0 * math.log2(max(1.0, steps))))

    def _steps_per_tick(self):
        return self._slider_to_steps(self._speed_scale.get())

    def _steps_for_tick(self):
        """Шагов на тик: потолок со слайдера, ограниченный бюджетом времени."""
        if self._per_step_ms <= 0.0:
            return 1          # первый тик — только замер времени шага
        n = min(self._steps_per_tick(),
                max(1, int(STEP_BUDGET_MS / self._per_step_ms)))
        return max(1, n)

    def _on_speed(self, value):
        self._speed_label.config(
            text=f"Скорость, шагов/кадр: {self._slider_to_steps(value)}")

    # --- Живые параметры источника ----------------------------------------
    def _on_angle(self, value):
        # Только запоминаем: тяжёлый пересчёт src_cos/src_sin — по отпусканию
        self._pending_angle = float(value)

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
        if not self.running:
            # На паузе сразу показываем новое направление пучка
            self._blit_dynamic()

    # --- Загрузка и пересборка --------------------------------------------
    def _runs_of(self, setup):
        for name, runs in self._groups:
            if name == setup:
                return runs
        return []

    def _on_setup(self):
        runs = self._runs_of(self._setup_var.get())
        self._run_combo.configure(values=runs)
        self._run_var.set(runs[0] if runs else "")
        if runs:
            self.load_config(f"{self._setup_var.get()}/{runs[0]}")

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

        # Считаем физику ДО смены состояния: конфликтный конфиг (например,
        # профиль разряда и в [physics], и в [discharge]) не должен ломать
        # текущий прогон и выделение в списках.
        try:
            params = prepare(cfg)
        except ValueError as exc:
            self._messagebox.showerror("Ошибка конфигурации", str(exc))
            self._restore_selection()
            return

        self.cfg = cfg
        self.current_config = name
        setup, run = split_address(name)
        if setup is not None:
            self._setup_var.set(setup)
            self._run_combo.configure(values=self._runs_of(setup))
            self._run_var.set(run)
        self.params = params

        # Сбрасываем поля и метрики: тот же конфиг с нуля
        self.sim = Simulation(self.params, cfg)
        self._vmax = 0.0
        self._clim_vmax = None
        self._bg = None
        self._fps = 0.0
        self._last_step_ms = 0.0
        self._last_render_ms = 0.0
        self._per_step_ms = 0.0
        self._auto_stride = max(
            1, math.ceil(max(self.params.Nx, self.params.Ny) / MAX_RENDER_PX))

        # Слайдеры синхронизируются со значениями конфига
        source = cfg["source"]
        self._angle_scale.set(source.get("poloidal_angle_deg", 0.0))
        self._aey_scale.set(source.get("amplitude_ey", 1.0))
        self._aez_scale.set(source.get("amplitude_ez", 0.0))
        self._phase_scale.set(source.get("phase_ez_deg", 0.0))
        self._pending_angle = None

        self._build_axes()
        self.render()

    def _restore_selection(self):
        """Возвращает списки к последнему успешно загруженному конфигу."""
        if self.current_config is None:
            return
        setup, run = split_address(self.current_config)
        if setup is not None:
            self._setup_var.set(setup)
            self._run_combo.configure(values=self._runs_of(setup))
            self._run_var.set(run)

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
        self._bg = None
        self._contours = None
        self._legend = None
        ax = self._fig.add_subplot(111)
        self._ax = ax
        ax.set_xlabel("X (см) — направление вглубь плазмы")
        ax.set_ylabel("Y (см)")

        extent, contour_x, contour_y = _axes(self.params)
        self._extent = extent

        zero = np.zeros((self.params.Nx, self.params.Ny), dtype=np.float32)
        self._image = ax.imshow(zero.T, origin="lower", extent=extent,
                                cmap="RdBu_r", vmin=-1.0, vmax=1.0,
                                aspect="auto", interpolation="nearest")
        self._colorbar = self._fig.colorbar(self._image, ax=ax,
                                            label="Поле (безразм.)")

        ne_slice = self.params.ne[:, :, self.params.Nz // 2]
        # Контуры и легенда статичны, но лежат над полем: при blit непрозрачное
        # поле закрашивает их, поэтому держим ссылки и перерисовываем каждый кадр.
        self._contours = _draw_density_contours(ax, contour_x, contour_y,
                                                ne_slice,
                                                self.cfg["visualization"])
        self._legend = ax.get_legend()

        self._update_title()
        self._update_arrow()

    def _update_title(self):
        title = meta(self.cfg).get("title") or self.current_config
        self._ax.set_title(f"{title} — {self._component_var.get()} "
                           f"({self.params.freq / 1e9:.0f} ГГц)")

    def _update_arrow(self):
        """Пересоздаёт стрелку пучка; она анимированная — в фон не попадает."""
        if self.sim is None or self._image is None:
            return
        if self._arrow is not None:
            self._arrow.remove()
            self._arrow = None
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
        # Исключаем из обычной отрисовки: рисуем поверх фона при каждом blit
        self._arrow.set_animated(True)

    # --- Отрисовка и цикл --------------------------------------------------
    def _slice(self):
        """Срез выбранной компоненты на CPU (без накопления)."""
        component = self._component_var.get()
        if component == "|E|":
            return self.sim.frame_magnitude()
        return self.sim.frame(component)

    def _rebuild_background(self):
        """Полный кадр и снимок статичного слоя (оси, контуры, colorbar)."""
        if self._image is None:
            return
        self._canvas.draw()
        self._bg = self._canvas.copy_from_bbox(self._ax.bbox)

    def _blit_dynamic(self):
        """Быстрое обновление: поле поверх фона плюс статичные слои над ним.

        Непрозрачное поле занимает всю область осей и закрашивает всё, что
        «впечатано» в сохранённый фон, поэтому контуры плотности и их легенду
        приходится перерисовывать после поля (порядок — по z-order: поле 0,
        контуры 2, стрелка 4, легенда 5).
        """
        if self._bg is None:
            return
        self._canvas.restore_region(self._bg)
        self._ax.draw_artist(self._image)
        if self._contours is not None:
            self._ax.draw_artist(self._contours)
        if self._arrow is not None:
            self._ax.draw_artist(self._arrow)
        if self._legend is not None:
            self._ax.draw_artist(self._legend)
        self._canvas.blit(self._ax.bbox)

    def render(self):
        if self.sim is None or self._image is None:
            return
        data = self._slice()
        stride = 1 if self._full_res_var.get() else self._auto_stride
        shown = data[::stride, ::stride]

        peak = float(np.abs(shown).max())
        if peak > self._vmax:
            self._vmax = peak
        # Полную перерисовку (с обновлением colorbar) делаем редко — при
        # заметном росте шкалы, а не каждый кадр.
        need_full = (self._clim_vmax is None
                     or self._vmax > self._clim_vmax * CLIM_GROWTH)
        if need_full:
            self._clim_vmax = self._vmax
        vmax = self._clim_vmax if self._clim_vmax and self._clim_vmax > 0 else 1.0
        component = self._component_var.get()
        clim = (0.0, vmax) if component == "|E|" else (-vmax, vmax)
        self._image.set_clim(*clim)
        self._image.set_data(shown.T)

        if need_full:
            self._rebuild_background()
        self._blit_dynamic()
        self._update_status()

    def _update_status(self):
        steps = self.sim.step_index if self.sim else 0
        if self.sim is not None and self._unlimited_var.get():
            total = "∞"
        else:
            total = self.sim.n_steps if self.sim else 0
        angle = self._angle_scale.get()
        stride = 1 if self._full_res_var.get() else self._auto_stride
        self._status.config(
            text=f"шаг {steps}/{total} | {self._fps:.1f} fps | "
                 f"физика {self._last_step_ms:.1f} мс/тик "
                 f"({self._per_step_ms:.1f} мс/шаг) | "
                 f"рендер {self._last_render_ms:.1f} мс | "
                 f"θ_p = {angle:+.0f}° | ×{stride} | {self.current_config}")

    def _tick(self):
        self._after_id = None
        self._apply_pending_angle()

        t0 = time.perf_counter()
        unlimited = self._unlimited_var.get()
        n_used = 0
        if self.sim is not None and (unlimited or self.sim.step_index < self.sim.n_steps):
            n = self._steps_for_tick()
            if not unlimited:
                n = min(n, self.sim.n_steps - self.sim.step_index)
            self.sim.step(n)
            self.sim.sync()
            n_used = n
        t1 = time.perf_counter()
        self.render()
        t2 = time.perf_counter()

        self._last_step_ms = (t1 - t0) * 1000.0
        self._last_render_ms = (t2 - t1) * 1000.0
        if n_used:
            self._per_step_ms = self._last_step_ms / n_used
        dt = t2 - t0
        if dt > 0:
            self._fps = 0.7 * self._fps + 0.3 * (1.0 / dt)

        if (self.sim is not None and not unlimited
                and self.sim.step_index >= self.sim.n_steps):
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
        t0 = time.perf_counter()
        unlimited = self._unlimited_var.get()
        n_used = 0
        if self.sim is not None and (unlimited or self.sim.step_index < self.sim.n_steps):
            n = self._steps_for_tick()
            if not unlimited:
                n = min(n, self.sim.n_steps - self.sim.step_index)
            self.sim.step(n)
            self.sim.sync()
            n_used = n
        t1 = time.perf_counter()
        self._fps = 0.0
        self.render()
        self._last_step_ms = (t1 - t0) * 1000.0
        self._last_render_ms = (time.perf_counter() - t1) * 1000.0
        if n_used:
            self._per_step_ms = self._last_step_ms / n_used
        self._update_status()

    def _on_component(self, _event=None):
        self._clim_vmax = None
        self._update_title()
        self.render()

    def _on_configure(self, event):
        # Холст изменил размер → сохранённый фон (blit) больше не годится
        if event.widget is not self.root:
            return
        size = (event.width, event.height)
        if size == self._last_size:
            return
        self._last_size = size
        if self._resize_after is not None:
            self.root.after_cancel(self._resize_after)
        self._resize_after = self.root.after(150, self._rebuild_background)

    def run(self):
        self.root.mainloop()

    @staticmethod
    def _available_configs():
        return available_configs()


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

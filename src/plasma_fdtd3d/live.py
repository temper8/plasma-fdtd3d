"""Вьювер расчёта в реальном времени (Tkinter).

Запуск::

    pfdtd-live [config]

Показывает центральный срез поля и продвигает расчёт пошагово, без сохранения
результатов: поля/анимация не пишутся, единственный создаваемый файл — метрики
``output/live.log`` (CSV с ротацией). Управление: выбор конфига,
пуск/пауза, один шаг, сброс, скорость (шагов на кадр), прореживание картинки,
выбор отображаемой компоненты, стиль оформления графиков (matplotlib),
стандартная панель навигации (zoom/pan/Home/Back/Forward/сохранение) и живые
параметры источника — полоидальный угол
пучка, ``amplitude_ey``, ``amplitude_ez`` и ``phase_ez_deg``. Угол пересчитывает
поперечную фазу источника на лету (:meth:`Simulation.set_source_angle`),
остальные читаются ядром на каждом шаге.

Расчёт идёт в отдельном потоке (:class:`~plasma_fdtd3d.sim_worker.SimWorker`):
он шагает :class:`Simulation`, забирает центральный срез и публикует кадры, а
главный поток Tk только блитит последний кадр. Поэтому ``sync()`` и перенос
device→host больше не блокируют интерфейс, а кадры не копятся (очередь размера 1
вытесняет старый кадр).

Отзывчивость интерфейса:

* после первого полного кадра обновляется только область осей (blitting) —
  статичные контуры, легенда и подписи не перерисовываются;
* картинка по умолчанию прореживается до :data:`MAX_RENDER_PX` по стороне,
  рисуется с ``interpolation="nearest"`` и без ``constrained_layout``;
* цветовая шкала пересчитывается не каждый кадр, а лишь при заметном росте
  максимума поля (:data:`CLIM_GROWTH`);
* угол применяется по отпусканию слайдера, а не на каждое движение.

Физика (``freq``, ``b0``, профиль плотности, поглотитель) на ходу не меняется:
это требует повторного :func:`plasma.prepare` и переаллокации полей. Смена
таких параметров — через выбор другого конфига.
"""

import argparse
import logging
import math
import os
import sys
import time

import numpy as np
from matplotlib import rcParams
from matplotlib import style as mpl_style
from matplotlib.figure import Figure

from .config import (available_configs, grouped_configs, load_config, meta,
                     select_address, split_address)
from .output import LiveMetricsWriter
from .plasma import prepare
from .simulation import Simulation
from .sim_worker import SimWorker
from .visualization import (_axes, _beam_axis, _draw_density_contours,
                            BEAM_ARROW_ALPHA, BEAM_ARROW_COLOR, BEAM_ARROW_HALFY,
                            BEAM_ARROW_SCALE, BEAM_ARROW_STYLE, BEAM_ARROW_XMAX)

logger = logging.getLogger("plasma_fdtd3d")

# Отображаемые величины: |E| по умолчанию, иначе одна компонента поля
DISPLAY_COMPONENTS = ("|E|", "Ey", "Ez", "Ex")

# Стиль оформления графиков: default плюс все встроенные стили matplotlib
STYLE_DEFAULT = "default"
STYLE_NAMES = (STYLE_DEFAULT,) + tuple(mpl_style.available)

# Пределы и шаг слайдеров источника
ANGLE_LIMIT_DEG = 45.0
AMPLITUDE_MAX = 2.0
PHASE_LIMIT_DEG = 180.0

# Период опроса очереди кадров рабочего потока в главном потоке, мс
POLL_MS = 10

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
        self.worker = SimWorker()
        self._poll_id = None
        self._pending_angle = None
        self._vmax = 0.0
        self._clim_vmax = None
        self._auto_stride = 1
        self._bg = None
        self._image = None
        self._arrow = None
        self._arrow_theta = None
        self._colorbar = None
        self._contours = None
        self._legend = None
        self._fps = 0.0
        self._last_render_ms = 0.0
        self._last_frame = None
        self._last_frame_time = None
        self._resize_after = None
        self._last_size = None
        self._metrics = None

        self.root = tk.Tk()
        self.root.title("pfdtd-live — расчёт в реальном времени")

        self._start_config = config_name
        self._build_controls(ttk)

        # Оформление графиков вьювера — стиль matplotlib (по умолчанию default).
        # Только для live: configviz и сохраняемые PNG не затрагиваются.
        mpl_style.use(STYLE_DEFAULT)

        self._fig = Figure(figsize=(9.0, 5.0), constrained_layout=False)
        self._ax = self._fig.add_subplot(111)

        from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                                       NavigationToolbar2Tk)
        self._canvas = FigureCanvasTkAgg(self._fig, master=self.root)
        self._canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self._status = tk.Label(self.root, text="", anchor="w", font=("Consolas", 9))
        self._status.pack(side=tk.BOTTOM, fill=tk.X)

        # Стандартная панель навигации matplotlib под холстом и над статусом:
        # zoom/pan/Home/Back/Forward/Subplots/ Save. Её полные перерисовки
        # (draw_event) пересобирают сохранённый фон для blitting.
        self._toolbar = NavigationToolbar2Tk(self._canvas, self.root)

        # Полная перерисовка холста (навигация, resize) обновляет снимок фона
        self._canvas.mpl_connect("draw_event", self._on_canvas_draw)

        self.root.bind("<Configure>", self._on_configure)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.worker.start()
        self._poll_id = self.root.after(POLL_MS, self._poll_frames)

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
                       command=self._render_cached).pack(side=tk.LEFT, padx=8)

        # Бесконечный прогон (только на текущую сессию вьювера)
        self._unlimited_var = tk.BooleanVar(value=False)
        tk.Checkbutton(row, text="Бесконечно (до ⏹)", variable=self._unlimited_var,
                       command=self._on_unlimited).pack(side=tk.LEFT, padx=8)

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

        # Стиль оформления графиков (matplotlib): применяется на лету
        style_cell = tk.Frame(sliders)
        style_cell.pack(side=tk.RIGHT, padx=6)
        tk.Label(style_cell, text="Стиль").pack(side=tk.TOP)
        self._style_var = tk.StringVar(value=STYLE_DEFAULT)
        self._style_combo = ttk.Combobox(
            style_cell, textvariable=self._style_var, state="readonly",
            width=26, values=STYLE_NAMES)
        self._style_combo.pack(side=tk.TOP)
        self._style_combo.bind("<<ComboboxSelected>>", self._on_style)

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

    def _on_speed(self, value):
        steps = self._slider_to_steps(value)
        self._speed_label.config(text=f"Скорость, шагов/кадр: {steps}")
        self.worker.set_speed(steps)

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
        # Пересчёт фазы пучка — только в рабочем потоке; стрелка обновится,
        # когда придёт кадр с новым углом.
        self.worker.set_angle(self._pending_angle)
        self._pending_angle = None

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
        self.worker.set_running(False)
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

        if self._metrics is None:
            self._open_metrics(cfg)

        # Сбрасываем поля и метрики: тот же конфиг с нуля
        self.sim = Simulation(self.params, cfg)
        self._vmax = 0.0
        self._clim_vmax = None
        self._bg = None
        self._fps = 0.0
        self._last_render_ms = 0.0
        self._last_frame = None
        self._last_frame_time = None
        self._arrow_theta = None
        self._auto_stride = max(
            1, math.ceil(max(self.params.Nx, self.params.Ny) / MAX_RENDER_PX))

        # Слайдеры синхронизируются со значениями конфига
        source = cfg["source"]
        self._angle_scale.set(source.get("poloidal_angle_deg", 0.0))
        self._aey_scale.set(source.get("amplitude_ey", 1.0))
        self._aez_scale.set(source.get("amplitude_ez", 0.0))
        self._phase_scale.set(source.get("phase_ez_deg", 0.0))
        self._pending_angle = None

        # Передаём расчёт и живые настройки рабочему потоку
        self.worker.set_sim(self.sim)
        self.worker.set_component(self._component_var.get())
        self.worker.set_speed(self._steps_per_tick())
        self.worker.set_unlimited(self._unlimited_var.get())

        self._build_axes()
        self._rebuild_background()

    def _open_metrics(self, cfg):
        """Открывает ``output/live.log`` (один раз за сессию вьювера)."""
        path = os.path.join(cfg["output"].get("dir", "output"), "live.log")
        self._metrics = LiveMetricsWriter(path)
        if self._metrics.error is not None:
            logger.warning("Метрики вьювера недоступны (%s): %s",
                           path, self._metrics.error)
        else:
            logger.info("Метрики вьювера: %s", path)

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
        # Смена пределов осей (zoom/pan/Home/Back) делает снимок фона
        # недействительным — следующий кадр пересоберёт его полностью.
        ax.callbacks.connect("xlim_changed", self._on_axes_limits)
        ax.callbacks.connect("ylim_changed", self._on_axes_limits)
        # Новая фигура — старые пределы в истории навигации недействительны
        self._toolbar.update()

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
        theta = math.degrees(self.sim.params.theta_p)
        self._arrow_theta = theta
        sx = self.params.src_x * self.params.dx * 100.0
        ex, ey = _beam_axis(sx, theta,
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
    def _on_axes_limits(self, _ax):
        """Пределы осей изменились (навигация) — снимок фона устарел."""
        self._bg = None

    def _on_canvas_draw(self, event):
        """После любой полной перерисовки обновляет снимок фона для blit."""
        if event.canvas is not self._canvas or self._image is None:
            return
        self._bg = self._canvas.copy_from_bbox(self._ax.bbox)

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

    def _poll_frames(self):
        """Опрос очереди кадров рабочего потока (в главном потоке)."""
        self._poll_id = None
        frame = None
        while True:
            item = self.worker.poll()
            if item is None:
                break
            frame = item          # берём самый свежий, промежуточные пропускаем
        if frame is not None:
            now = time.perf_counter()
            if self._last_frame_time is not None:
                dt = now - self._last_frame_time
                if dt > 0:
                    self._fps = 0.7 * self._fps + 0.3 * (1.0 / dt)
            self._last_frame_time = now
            self._handle_frame(frame)
        self._poll_id = self.root.after(POLL_MS, self._poll_frames)

    def _handle_frame(self, frame):
        if frame.error:
            self._fail_ui(frame.error)
            return
        self._render_from(frame)
        if (not self._unlimited_var.get() and frame.n_steps
                and frame.step_index >= frame.n_steps):
            self.running = False
            self._run_btn.config(text="▶")

    def _fail_ui(self, message):
        self.running = False
        self._fps = 0.0
        self._run_btn.config(text="▶")
        self._messagebox.showerror("Ошибка расчёта", message)
        self._update_status()

    def _render_from(self, frame):
        """Рисует готовый кадр (срез уже посчитан рабочим потоком)."""
        if self._image is None or frame.data is None:
            return
        t0 = time.perf_counter()
        self._last_frame = frame
        stride = 1 if self._full_res_var.get() else self._auto_stride
        shown = frame.data[::stride, ::stride]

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
        clim = (0.0, vmax) if frame.component == "|E|" else (-vmax, vmax)
        self._image.set_clim(*clim)
        self._image.set_data(shown.T)

        # Стрелка пучка обновляется, если угол изменился в рабочем потоке
        theta = math.degrees(self.sim.params.theta_p)
        if self._arrow_theta is None or abs(theta - self._arrow_theta) > 1e-6:
            self._update_arrow()

        if need_full or self._bg is None:
            self._rebuild_background()
        self._blit_dynamic()
        self._last_render_ms = (time.perf_counter() - t0) * 1000.0
        self._update_status()
        if self._metrics is not None:
            self._metrics.log(
                config=self.current_config, step=frame.step_index,
                n_steps=frame.n_steps, fps=self._fps,
                physics_ms=frame.physics_ms, per_step_ms=frame.per_step_ms,
                render_ms=self._last_render_ms, component=frame.component,
                angle_deg=self._angle_scale.get())

    def _render_cached(self):
        """Перерисовка последнего кадра (полное разрешение, повторный blit)."""
        if self._last_frame is not None and self._last_frame.data is not None:
            self._render_from(self._last_frame)

    def _update_status(self):
        frame = self._last_frame
        steps = frame.step_index if frame else 0
        if self.sim is not None and self._unlimited_var.get():
            total = "∞"
        elif frame is not None:
            total = frame.n_steps
        else:
            total = self.sim.n_steps if self.sim else 0
        physics = frame.physics_ms if frame else 0.0
        per_step = frame.per_step_ms if frame else 0.0
        angle = self._angle_scale.get()
        stride = 1 if self._full_res_var.get() else self._auto_stride
        self._status.config(
            text=f"шаг {steps}/{total} | {self._fps:.1f} fps | "
                 f"физика {physics:.1f} мс/тик "
                 f"({per_step:.1f} мс/шаг) | "
                 f"рендер {self._last_render_ms:.1f} мс | "
                 f"θ_p = {angle:+.0f}° | ×{stride} | {self.current_config}")

    def toggle_run(self):
        self.running = not self.running
        self._run_btn.config(text="⏸" if self.running else "▶")
        if self.running:
            self._apply_pending_angle()
            self._last_frame_time = None
        self._fps = 0.0
        self.worker.set_running(self.running)

    def step_once(self):
        if self.running:
            return
        self._apply_pending_angle()
        self._fps = 0.0
        self.worker.request_step()

    def _on_component(self, _event=None):
        self._clim_vmax = None
        self._update_title()
        # Новый срез посчитает рабочий поток и опубликует кадр (даже на паузе)
        self.worker.set_component(self._component_var.get())

    def _on_unlimited(self):
        self.worker.set_unlimited(self._unlimited_var.get())
        self._update_status()

    def _on_style(self, _event=None):
        """Смена стиля matplotlib: применяется сразу к текущей фигуре."""
        name = self._style_var.get()
        try:
            mpl_style.use(name)
        except OSError as exc:
            self._messagebox.showerror("Ошибка стиля", str(exc))
            return
        # Часть rcParams (фон фигуры, оси, шрифты) читается при создании
        # фигуры/осей, поэтому пересобираем фигуру целиком.
        self._fig.set_facecolor(rcParams["figure.facecolor"])
        if self.params is not None:
            self._build_axes()
            self._rebuild_background()
            self._render_cached()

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

    def _on_close(self):
        if self._poll_id is not None:
            self.root.after_cancel(self._poll_id)
            self._poll_id = None
        if self._resize_after is not None:
            self.root.after_cancel(self._resize_after)
            self._resize_after = None
        if self._metrics is not None:
            self._metrics.close()
        self.worker.stop()
        self.root.destroy()

    def run(self):
        try:
            self.root.mainloop()
        finally:
            if self._metrics is not None:
                self._metrics.close()
            self.worker.stop()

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

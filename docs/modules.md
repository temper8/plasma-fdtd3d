# Модули

Описание публичного API и ключевых деталей каждого модуля пакета.

---

## `config.py`

Загрузка TOML-конфигурации и разбор аргументов командной строки.

| Объект | Описание |
| --- | --- |
| `CONFIG_DIR` | `Path` к каталогу `configs/` в корне репозитория. |
| `MACHINE_DIR` | `Path` к каталогу `configs/machines/` (старая библиотека установок). |
| `RUNS_DIRNAME` | Имя папки прогонов внутри связки (`"runs"`). |
| `GROUPS` | Допустимые группы `[include]` — имена папок, совпадающие с именами секций TOML (из схемы). |
| `resolve_config_path(name) -> Path` | Адрес `<связка>/<имя>` (или одиночное имя) → путь в `configs/`; папка `runs/` опускается. Абсолютные пути и `..` → `ValueError`, совпадение одиночного имени в разных связках → `ValueError`. |
| `available_configs() -> list[str]` | Идентификаторы прогонов `<связка>/<имя>` (только `configs/*/runs/*.toml`). |
| `grouped_configs() -> list[(setup, list[str])]` | Связки и их прогоны для двухуровневого выбора (связка → прогон), отсортированы. |
| `split_address(address) -> (setup, run)` | Разбирает `<связка>/<прогон>`; для голого имени связка — `None`. |
| `select_address(address=None) -> (setup, run)` | Стартовая пара для двухуровневого выбора: принимает адрес, голое имя или `None`; неизвестное/неоднозначное имя заменяет первым доступным. |
| `load_config(name) -> dict` | Читает TOML по адресу; если есть `[include]` — собирает секции групп в один cfg. Если файла нет — `FileNotFoundError`; неизвестная группа, дубль секции, лишняя секция прогона, нарушение режима (`[physics]` в токaмаке или `[discharge]` вне его) или отсутствие обязательной секции → `ValueError`. |
| `load_machine(name) -> dict` | Читает параметры установки `configs/machines/<name>.toml`. Если файла нет — `FileNotFoundError`. |
| `META_DEFAULTS` | Значения необязательной секции `[meta]` по умолчанию — пустые строки и пустой список `tags`. |
| `META_TAGS` | Допустимые значения `[meta].tags` (набор меток назначения, см. `docs/config.md`). |
| `meta(cfg) -> dict` | Секция `[meta]` с заполненными значениями по умолчанию; конфиг без неё даёт пустые `name`/`title`/`description`/`derived_from` и пустой `tags`. |
| `resolve_physics(cfg) -> dict` | Возвращает `[physics]` с учётом установки: секция `[machine]`. Без установки — как есть; с установкой — добавляет `b0`, `b0_grad` (`b0 = B0`, `b0_grad = 1/R0`; с `[geometry]` якорь — `R_start` и знак `radial_sign`: `R = R_start + radial_sign·x`, `b0 = B0·R0/R_start`, `b0_grad = radial_sign/R_start`), явные ключи `[physics]` переопределяют. `[geometry]` без `[machine]`, `R_start ≤ 0`, нечисловой `R_start` или `radial_sign ∉ {-1, +1}` → `ValueError`. |
| `normalize_contour_levels(raw) -> list[dict]` | Приводит `contour_levels` к записям `{value, color, label}`; старый список чисел тоже принимается. Неизвестный ключ записи или отсутствие `value` → `ValueError`. |
| `contour_levels(cfg) -> list[dict]` | Уровни контуров из `[visualization]` (см. `normalize_contour_levels`); читают `visualization.py` и `configviz.py`. |
| `normalize_axis_aspect(raw) -> tuple[float, float]` | Приводит `axis_aspect` к паре `(x, y)`; `(0, 0)` — авто, частичный ноль и отрицательные значения → `ValueError`. |
| `axis_aspect(cfg) -> tuple[float, float]` | Пара масштабов осей из `[visualization]` (см. `normalize_axis_aspect`). |
| `FIELD_COMPONENTS` | Кортеж допустимых имён компонент поля (`Ex`…`Jz`) для валидации вывода. |
| `normalize_plot_components(raw) -> list[str]` | Приводит `plot_components` к непустому списку без дубликатов; пустой список или неизвестная компонента → `ValueError`. |
| `plot_components(cfg) -> list[str]` | Обязательный список компонент кадров/графиков из `[output]`; отсутствие ключа → `ValueError`. |
| `parse_args(argv=None) -> Namespace` | `argparse` с одним обязательным позиционным аргументом `config`. |

Пример:

```python
from plasma_fdtd3d.config import load_config
cfg = load_config("box_3d/smoke")
```

Константы `GROUPS`, `RUN_SECTIONS`, `REQUIRED_SECTIONS`, `META_TAGS`,
`FIELD_COMPONENTS` и `CONTOUR_LEVEL_KEYS` выводятся из схемы
`docs/config-schema.toml` (модуль `config_schema.py`).

---

## `config_schema.py`

Схема формата конфигурации: единый источник допустимых секций, ключей, групп
`[include]` и словарей. Из неё генерируется справочник `docs/config-schema.md`
(команда `pfdtd-schema`). Процедурные проверки (конфликт discharge/physics,
каскад `machine → geometry`, `axis_aspect`, уровни контуров, ширина PML)
остаются в `config.py` — схема хранит только их имена.

| Объект | Описание |
| --- | --- |
| `SCHEMA_NAME`, `SCHEMA_DOC_NAME` | Имена файлов схемы и справочника. |
| `load_schema() -> dict` | Читает и кэширует `docs/config-schema.toml` (путь ищется от пакета вверх, либо через `PLASMA_FDTD3D_SCHEMA`). |
| `schema_path() / docs_path() -> Path` | Пути к схеме и к генерируемому справочнику. |
| `groups() / run_sections() / required_sections() -> tuple[str, ...]` | Значения из `[structure]`. |
| `enum(name) -> tuple[str, ...]` | Значения из `[enums]`. |
| `sections() / fields(section) / field(section, key)` | Доступ к описаниям секций и полей. |
| `render_markdown(schema=None) -> str` | Детерминированный рендер `docs/config-schema.md`. |
| `main()` | Точка входа `pfdtd-schema`: перезаписывает справочник. |

Согласованность схемы и реальных конфигов/справочника проверяет
`tests/test_config_schema.py`.

---

## `log.py`

Настройка логирования.

| Объект | Описание |
| --- | --- |
| `LOG_FORMAT`, `LOG_DATE_FORMAT` | Формат записей лога. |
| `setup_logging(level="INFO", log_file=None)` | Настраивает корневой логгер: консоль + опциональный файл. Удаляет прежние обработчики и приглушает сторонние логгеры (`numba_cuda_mlir`, `matplotlib`, `PIL`) до `WARNING`. Неизвестный уровень → `ValueError`. |

---

## `kernels.py`

Ядра Numba CUDA MLIR (`numba_cuda_mlir`). Все массивы — трёхмерные, форма `(Nx, Ny, Nz)`, тип `float32`.
Сетка потоков задаётся как `cuda.grid(3)`, причём быстрая ось потока (`x`)
направлена вдоль непрерывной оси `Z`: `k, j, i = cuda.grid(3)` — соседние потоки
варпа читают соседние адреса. Сетка блоков считается как `(⌈Nz/bx⌉, ⌈Ny/by⌉, ⌈Nx/bz⌉)`.

| Ядро | Назначение |
| --- | --- |
| `update_B_kernel(Ex, Ey, Ez, Bx, By, Bz, S, Nx, Ny, Nz)` | Обновление `B` по закону Фарадея `∂B/∂t = -∇×E`. Внутренняя область `i<Nx-1, j<Ny-1, k<Nz-1`. |
| `update_EJ_kernel(Ex, Ey, Ez, Bx, By, Bz, Jx, Jy, Jz, wp2_eff, Ox, Oy, Oz, alpha, inv_1_O2, S, Nx, Ny, Nz)` | Слитое ядро: ротор `B`, обновление тока `J` (полушаг ускорения + точный поворот) и `E`. Область `1 ≤ i,j,k ≤ N-1`. |
| `apply_damping_and_source_kernel(Ex, Ey, Ez, Bx, By, Bz, damping_mask, src_cos, src_sin, src_x, amp_s, amp_c, Nx, Ny, Nz)` | Мягкий источник наклонного пучка (`i == src_x`) с поперечной фазой (`src_cos`/`src_sin`, `amp_s`/`amp_c`) и поглощение у границ. |

Подробнее о численной схеме — в [numerics.md](numerics.md).

---

## `plasma.py`

Подготовка сетки и профилей плазмы на CPU в FP64.

### Константы

`C` (скорость света), `EPS0`, `E_CHARGE`, `M_E` — фундаментальные константы в СИ.

### `SimParams`

`@dataclass` с полями: `Nx, Ny, Nz, n_steps, dx, dt, S, omega0, freq, src_x,
theta_p, threads_per_block` и массивами `ne, wp2_eff, Oz, alpha, inv_1_O2,
damping_mask, src_profile, src_cos, src_sin`.

### `prepare(cfg) -> SimParams`

Строит:

1. производные величины (`lambda0, dx, dt, omega0`);
2. профили `ne(x)`, `B0_z(x)`, `nu`;
3. безразмерные коэффициенты (`gamma, alpha, Oz, inv_1_O2, wp2_eff`);
4. маску поглощающего слоя `damping_mask`;
5. профиль гауссова пучка `src_profile` и поперечную фазу `src_cos`/`src_sin`
   (входной угол пучка) в плоскости `x = src_x`.

---

## `simulation.py`

Запуск расчёта на GPU. Визуализацией не занимается. Пошаговое продвижение
вынесено в класс `Simulation`, поверх которого собран пакетный `run`.

### `Simulation(params, cfg)`

Расчёт с пошаговым продвижением — точка интеграции вьювера. Держит поля и
безразмерные коэффициенты в VRAM, прогревает JIT в конструкторе (один нулевой
шаг — компилируются все три ядра).

| Метод | Описание |
| --- | --- |
| `step(n=1)` | Продвигает время на `n` шагов (три ядра на шаг). |
| `sync()` | `cuda.synchronize()` — дожидается ядер. |
| `frame(component) -> ndarray` | Центральный срез `(Nx, Ny)` компоненты на CPU, без накопления. |
| `frame_magnitude(components=("Ex", "Ey", "Ez")) -> ndarray` | Модуль поля на центральном срезе, посчитанный на GPU (`sqrt(Ex²+Ey²+Ez²)`); один перенос device→host вместо трёх. |
| `fields() -> dict` | Все девять компонент на CPU (numpy, float32). |
| `set_source_angle(poloidal_deg=None, toroidal_deg=None)` | Меняет угол пучка на ходу: пересчитывает `src_cos`/`src_sin` и `params.theta_p`, не требует повторного `prepare()`. Угол ≥ 90° по модулю → `ValueError`. |
| `run(collect_frames=True) -> SimResult` | Пакетный прогон всех `n_steps` шагов. |

Атрибуты: `step_index`, `n_steps`, `params`, `source` (живой словарь
`cfg["source"]` — амплитуды и `phase_ez_deg` читаются ядром на каждом шаге).

### `SimResult`

`@dataclass`: `params`, `fields` (словарь компонент → numpy-массив), `frames`
(словарь компонента → `(n_frames, Nx, Ny)` кадров), `elapsed`, `mcells_per_sec`,
`plot_components` (кортеж имён выводимых компонент).

### `run(params, cfg) -> SimResult`

Пакетная обёртка над `Simulation` — `Simulation(params, cfg).run()`; поведение
прежнее. Дальше описан полный цикл:

1. Вычисляет сетку блоков `(⌈Nz/bx⌉, ⌈Ny/by⌉, ⌈Nx/bz⌉)` по `threads_per_block`.
2. Аллоцирует поля и коэффициенты в VRAM (`cupy.zeros` / `cupy.asarray`, FP32).
3. Прогревает JIT нулевым шагом — компилируются все три ядра, поля остаются
   нулевыми, `step_index` сбрасывается в 0.
4. Выполняет временной цикл из `n_steps` шагов (три ядра на шаг), собирает
   центральные срезы `c[:, :, Nz//2]` для каждой компоненты из
   `[output].plot_components` каждые `frame_every` шагов.
5. Возвращает `SimResult` (поля скопированы на хост через `cupy.asnumpy`).

Нужны секции `source` (амплитуды, ramp-up) и `output` (`frame_every` и
обязательный `plot_components`).

---

## `output.py`

Сохранение результатов и метрик вьювера.

| Функция | Описание |
| --- | --- |
| `make_run_dir(output_root) -> str` | Создаёт `output/<YYYY-MM-DD_HH-MM-SS>/`. |
| `copy_config(config_path, run_dir) -> str` | Копирует использованный конфиг в `config.toml`. |
| `save_fields(run_dir, fields, frames, meta, components) -> str` | Пишет `fields.npz` (`np.savez_compressed`) с выбранными компонентами, кадрами и метаданными. `frames` — словарь `{компонента: (n, Nx, Ny)}` или `None`; каждая пишется как `frames_<имя>`, порядок — в `frame_components`. Неизвестная компонента → `ValueError`. |
| `LiveMetricsWriter(path, …)` | CSV-файл метрик `pfdtd-live` (шапка + строка на кадр, прореживание `min_interval_s`, ротация по `max_bytes` в `<path>.1…N`). Ошибки ввода-вывода оседают в `error` и не роняют вьювер. |

---

## `visualization.py`

Изолированная визуализация (принимает готовые массивы).

| Функция | Описание |
| --- | --- |
| `save_animation(run_dir, frames, ne_slice, params, vis, meta, frame_every, fps, component="Ey") -> str` | Собирает `FuncAnimation` и сохраняет `<component>_animation.mp4`; заголовок — из `meta["title"]`. |
| `plot_final(field_slice, ne_slice, params, vis, meta, show=False, save_path=None, component="Ey") -> str` | Финальный срез `component` с контурами плотности; сохраняет PNG и/или показывает окно. |
| `_title_text(title, params, suffix=None) -> str` | Заголовок графика: `title` из `[meta]` или исторический авто-текст; `suffix` — например, номер шага. |
| `_final_title(title, params) -> str` | Заголовок финального PNG: заданный `title` либо исторический «… от замагниченной плазмы». |
| `_axis_aspect(vis) -> float или "auto"` | Аргумент `aspect` для `imshow`: отношение `y / x` из пары `axis_aspect` либо `"auto"` при `[0, 0]`. |
| `_figure_size(vis, extent) -> (float, float)` | Размер холста в дюймах под форму поля (`aspect * Ly / Lx` плюс места под цветовую шкалу и подписи), чтобы картинка не сжималась в середине холста; при `auto` — исторические `FIG_WIDTH × FIG_HEIGHT`. |
| `_beam_axis(sx, angle_deg, x_max, half_y) -> tuple` | Конец отрезка оси пучка из `(sx, 0)` под углом к оси `x`; луч обрезается границами панели (геометрия как в `configviz._beam_axis`). |
| `_draw_beam_arrow(ax, params, extent)` | Полупрозрачная красная стрелка направления пучка из плоскости источника (плоскость X–Y, угол — `params.theta_p`), укороченная до `BEAM_ARROW_SCALE` полного луча; подписи нет. |
| `_contour_levels(vis, ne_slice) -> list[dict]` | Уровни контуров из `[visualization].contour_levels` (`{value, color, label}`), попадающие в диапазон `ne`; внедиапазонные пропускаются, список отсортирован по `value`. |
| `_contour_colors(specs) -> list` | По цвету на уровень: из записи, а для пустого — точки `CONTOUR_CMAP` в диапазоне `CONTOUR_COLOR_RANGE`. |
| `_contour_label(spec) -> str` | Подпись уровня для легенды: `label (значение)` или только значение. |
| `_draw_density_contours(ax, contour_x, contour_y, ne_slice, vis)` | Штриховые цветные контуры плотности с легендой в углу; без уровней возвращает `None`. |

Вспомогательная `_axes(params)` возвращает `extent` и координаты для контуров
(в сантиметрах). Обе рисующие функции получают секции `[visualization]` (шкала,
контуры, масштаб осей) и `[meta]` (заголовок) целиком; пустой `meta["title"]`
даёт прежние заголовки. Масштаб осей, форму холста и направление пучка обе
берут у общих помощников: `_axis_aspect` (анимация и финальный PNG не
разъезжаются), `_figure_size` (форма поля диктует пропорции картинки —
`FIG_FIELD_WIDTH`, `FIG_COLORBAR`, `FIG_MARGIN_X/Y`) и `_draw_beam_arrow`
(полупрозрачная стрелка из плоскости источника, знак — как в
`docs/numerics.md`). И финальный PNG, и кадры анимации сохраняются с `FIG_DPI`
(200) — разрешение у них одинаковое. Контуры плотности в обоих случаях
рисует общая `_draw_density_contours`: цвета и подписи — из записей
`contour_levels` (для пустого цвета — срез colormap `CONTOUR_CMAP`), подписи — в
легенде в углу (`CONTOUR_LEGEND_LOC`), внедиапазонные уровни пропускаются.

---

## `configviz.py`

Визуализатор параметров (отдельный режим, Tkinter). Не влияет на расчёт и не
меняет основной CLI.

| Объект | Описание |
| --- | --- |
| `o_mode_cutoff_density(freq) -> float` | Плотность O-модной отсечки `ε₀mₑω²/e²`. |
| `x_mode_cutoff_densities(freq, B0) -> (ne_R, ne_L)` | Плотности R- и L-отсечек X-моды для локального `B0`. |
| `CUTOFF_MATCH_RTOL` | Относительный допуск (1 %) сопоставления уровня контуров с плотностью отсечки. |
| `GEOMETRY_VARIANTS` | Кортеж вариантов панели «Геометрия»; первый («Плазма») реализован, остальные — заглушки. |
| `_cutoff_style(levels, value, color, label) -> (color, label)` | Цвет и подпись кривой отсечки: из совпавшего уровня контуров, иначе прежние (см. `CUTOFF_MATCH_RTOL`). |
| `_machine_label(cfg) -> str` | Подпись установки для сводки: параметры `R0`/`B0` из `[machine]`, иначе `—`. |
| `_geometry_label(cfg) -> str \| None` | Подпись привязки бокса из `[geometry]` (`R_start`/`Z_start`) или `None`, если секции нет. |
| `miller_boundary(machine, n=361) -> (R, Z)` | Граница плазмы по Миллеру: `R = R0 + a·cos(θ + asin(δ)·sin θ)`, `Z = κ·a·sin θ`. |
| `draw_geometry(fig, cfg, variant=…, config_label="", with_summary=False, params=None)` | Рисует полоидальное сечение (`R–Z`, м) в готовую `Figure`: граница плазмы, магнитная ось, рамка бокса (в сторону `radial_sign`), метка источника; прочие варианты и конфиг без `[machine]` — заглушки. При `with_summary=True` справа добавляет текстовую сводку. |
| `build_geometry_figure(cfg, variant=…, config_label="", with_summary=False) -> Figure` | Новая фигура геометрии без GUI (для тестов/сохранения PNG). |
| `PANEL_ORDER` | Порядок панелей общего дашборда 2×3: `box_xz`, `ne`, `b0`, `source`, `box_xy`, `summary`. |
| `_field_data(cfg, params=None) -> namespace` | Общие для панелей массивы и скаляры (`params`, `physics`, `dx`, `x/y/z`, `ne`, `B0x`, отсечки); `prepare()` вызывается, если `params` не передан. |
| `_panel_box_xz/_panel_box_xy/_panel_ne/_panel_b0/_panel_source/_panel_summary` | Отрисовка одной панели в готовые оси (единая подпись `(ax, cfg, d, config_label, show_absorber_heatmap)`). |
| `draw_config(fig, cfg, config_label="", show_absorber_heatmap=False, panels=None, cols=3, suptitle=None, params=None)` | Рисует выбранные панели в готовую `Figure`; по умолчанию все шесть в сетке 2×3 (прежний дашборд). |
| `draw_profiles/draw_source/draw_schematics/draw_summary/draw_discharge(fig, cfg, config_label="", …, params=None)` | Вкладки по физике: профили (`ne`, `B0_z`), источник, схемы (бокс X–Z, X–Y и источник, с поглотителем), сводка, разряд. |
| `build_figure(cfg, config_label="", show_absorber_heatmap=False) -> Figure` | Общая фигура 2×3 без GUI (для тестов/сохранения PNG). |
| `build_profiles_figure/build_source_figure/build_schematics_figure/build_summary_figure/build_discharge_figure(cfg, …) -> Figure` | Фигуры вкладок без GUI (для тестов/сохранения PNG). |
| `config_dump(cfg) -> str` | Собранный конфиг (после `[include]`) текстом TOML; `_toml_value` сериализует скаляры, массивы и инлайн-таблицы. |
| `ConfigViewer(name)` | Приложение Tkinter: два списка выбора конфига (модель → прогон), кнопка «Обновить», чекбокс «Поглотитель тепловой картой», вкладки «Профили», «Схемы» (с источником), «Геометрия» (со сводкой и списком вариантов), «Разряд» (профили `ne`/`Te`/`ν_ei`) и «Конфиг» (текст TOML), встроенные фигуры и панели навигации. |
| `main(argv=None)` | Точка входа `pfdtd-viz [config]`. |

Панели сгруппированы по вкладкам по физике: «Профили» (профили `ne(x)` и
`B0_z(x)`), «Схемы» (бокс X–Z, бокс X–Y и профиль пучка `src_profile(y,z)`),
«Геометрия» (сечение `R–Z` плюс текстовая сводка справа). Общий дашборд 2×3
(`draw_config`/`build_figure`) собирает все шесть панелей и сохранён для
совместимости; вкладки вызывают `draw_config` с подмножеством `panels` и своим
заголовком (геометрия — отдельно, `draw_geometry`). В сводку идут строки
«Установка» (параметры `[machine]`) и, при наличии секции,
«Геометрия» (`R_start`/`Z_start`). Поглотитель на схемах рисуется штриховкой,
либо тепловой картой маски (через `show_absorber_heatmap=True`; в GUI —
чекбоксом). Рисуется через `prepare()`, поэтому совпадает с параметрами расчёта
(включая `[machine]` / `[geometry]`); в GUI `prepare()` считается
один раз на все вкладки. Если задан `[meta].title`, заголовок подписывается
`<prefix>: <title> — <конфиг>` (для общего дашборда — `<title> — <конфиг>`), а в
текстовую сводку добавляются строки «Имя», «Описание», «Производный»
(`derived_from`) и «Метки» (`tags`); без `[meta]` вывод прежний. Вкладка
«Конфиг» показывает `config_dump(cfg)` — все секции после сборки `[include]`;
вкладка «Разряд» рисует профили `ne(ρ)`, `Te(ρ)` и `ν_ei(ρ)` из `[discharge]`
(отсечки O-/X-мод, сводка параметров разряда), а без `[discharge]` — заглушку.

Вкладка «Геометрия» показывает полоидальное сечение установки в метрах: граница
плазмы (`miller_boundary` по `R0`/`a`/`kappa`/`delta` из `[machine]`), магнитная
ось, рамка бокса (`[geometry]` + `[grid]`; без `[geometry]` — от `R0`, в сторону
знака `radial_sign`) и золотистая
звёздочка в месте источника (`R = R_start + radial_sign·(pml_width[0] + offset_from_pml)·dx`).
Рисунок
выбирается списком «Вариант:» (`GEOMETRY_VARIANTS`); пока реализован только
«Плазма», остальные варианты и конфиг без `[machine]` дают заглушку-сообщение.
Справа (`with_summary=True`) выводится текстовая сводка — та же, что была на
прежней вкладке «Сводка».
Кривые отсечек берут цвет и подпись из `contour_levels`, если уровень совпал с
плотностью отсечки: так один и тот же уровень выглядит одинаково в дашборде и
на полевых графиках.

---

## `live.py`

Вьювер расчёта в реальном времени (Tkinter, без сохранения результатов). Папка
`output/` не создаётся. Точка входа — `pfdtd-live [config]`.

| Объект | Описание |
| --- | --- |
| `LiveViewer(config_name=None, gpu=None)` | Окно: два списка выбора конфига (модель → прогон), пуск/пауза, один шаг, сброс, логарифмический слайдер скорости (шагов/кадр), чекбокс «Полное разрешение» и выбор компоненты (`\|E\|`, `Ey`, `Ez`, `Ex`) и слайдеры источника. |
| `LiveViewer.load_config(name)` | Перезагружает конфиг: `prepare` + новый `Simulation`, пересобирает фигуру. |
| `LiveViewer.run()` | `Tk.mainloop()`. |
| `main(argv=None)` | Точка входа `pfdtd-live [config] [--gpu N]`. |

Продвижение расчёта идёт в отдельном потоке (`sim_worker.SimWorker`): воркер
шагает `Simulation`, забирает срез (`frame`/`frame_magnitude`) и публикует кадры,
а главный поток Tk только блитит последний кадр (опрос очереди — `root.after`,
период `POLL_MS`). Число шагов на кадр — логарифмический слайдер, ограниченный
бюджетом времени (`STEP_BUDGET_MS` в воркере); после первого полного кадра
обновляется только область осей (blitting), поэтому статичные контуры, легенда и
подписи не перерисовываются, а по умолчанию картинка авто-прореживается до
`MAX_RENDER_PX` по стороне. Цветовая шкала пересчитывается при заметном росте
максимума (`CLIM_GROWTH`). Угол применяется по отпусканию слайдера (команда
`set_angle`, пересчёт фазы — в воркере), амплитуды и `phase_ez_deg` ядро читает
каждый шаг. Физика (`freq`, `b0`, профиль плотности, поглотитель) на ходу не
меняется — только сменой конфига. В статусной строке — шаг, FPS, время
физики/рендера и угол. Закрытие окна (`WM_DELETE_WINDOW`) останавливает воркер.

Метрики каждого нарисованного кадра пишутся в `output/live.log` (CSV с шапкой,
через `output.LiveMetricsWriter`): `time, config, step, n_steps, fps,
physics_ms, per_step_ms, render_ms, component, angle_deg`. Строки прореживаются
(~5/с), файл ротируется по размеру (`live.log.1`, `live.log.2`, …). Если файл
открыть нельзя — вьювер работает без метрик.

Реиспользует рисующие помощники `visualization.py` (`_axes`,
`_draw_density_contours`, `_beam_axis`).

---

## `sim_worker.py`

Рабочий поток вьювера: продвигает `Simulation` и публикует кадры, **не завися**
от Tkinter и matplotlib. Общение с главным потоком — только через очереди:
команды (`set_running`, `request_step`, `set_speed`, `set_component`,
`set_angle`, `set_unlimited`, `set_sim`) и готовые кадры (`poll`). Очередь
кадров размера 1 — при отставании главного потока старый кадр вытесняется новым,
поэтому задержка не накапливается. CUDA-устройство привязывается к потоку
лениво (`cp.cuda.Device(...).use()` + `cuda.select_device`) — CuPy/numba хранят
текущее устройство в потоке. Используется вьювером `live.py`.

| Объект | Описание |
| --- | --- |
| `SimWorker(sim=None, …)` | Поток-производитель: владеет `Simulation`, шагает и публикует кадры. |
| `SimWorker.start()` / `stop()` | Запуск (идемпотентно) и корректное завершение с `join`. |
| `SimWorker.poll()` | Неблокирующе забирает последний кадр (`Frame`) или `None`. |
| `SimWorker.steps_for_tick()` | Шагов за батч: потолок слайдера, ограниченный бюджетом `STEP_BUDGET_MS`. |
| `Frame` | Кадр: `data`, `component`, `step_index`, `n_steps`, `physics_ms`, `per_step_ms`, `error`. |

---

## `__main__.py`

Точка входа `pfdtd [config]`. Функция `main(argv=None)`
связывает модули: `parse_args → load_config → prepare → run → output/visualization`.
Если в конфиге есть `[meta]`, его имя и заголовок пишутся в лог при старте.
`description` — только документация к конфигу, в лог он не идёт.

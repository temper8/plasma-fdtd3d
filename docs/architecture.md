# Архитектура

## Назначение

`plasma_fdtd3d` — прототип 3D FDTD-решателя для моделирования распространения и
отражения X-моды в замагниченной плазме. Код организован так, чтобы разделить
три ответственности:

1. **Подготовка** — физические параметры и профили (CPU, FP64).
2. **Расчёт** — обновление полей на GPU (FP32).
3. **Сохранение и визуализация** — независимые от расчёта модули.

## Структура пакета

```text
src/plasma_fdtd3d/
├── __init__.py        # реэкспорт prepare / run
├── __main__.py        # точка входа: CLI → расчёт → сохранение
├── config.py          # загрузка TOML и разбор аргументов
├── log.py             # настройка логирования
├── kernels.py         # ядра Numba CUDA MLIR
├── plasma.py          # SimParams + prepare() (CPU, FP64)
├── simulation.py      # Simulation + run() (GPU, FP32)
├── output.py          # папка запуска, копия конфига, fields.npz
├── visualization.py   # MP4-анимация и финальный график
├── configviz.py       # отдельный режим: просмотр параметров (Tkinter)
└── live.py            # отдельный режим: расчёт в реальном времени (Tkinter)
```

## Граф зависимостей

```text
__main__
 ├── config            (stdlib: argparse, tomllib)
 ├── log               (stdlib: logging)
 ├── plasma            (numpy)
 ├── simulation ──┬── kernels   (numba_cuda_mlir)
 │               └── plasma    (SimParams)
 ├── output            (numpy, shutil)
 └── visualization     (matplotlib)
```

Зависимости направлены «вниз»: `kernels`/`plasma` не знают о `simulation`, а
`simulation` не знает о `output`/`visualization`. Благодаря этому визуализацию
можно не запускать, а расчёт — использовать как библиотеку
(`from plasma_fdtd3d import prepare, run`).

`configviz` — независимый режим: он использует `config` и `plasma.prepare()`,
но не `simulation`, поэтому работает без GPU.

`live` — тоже отдельный режим (своя точка входа `pfdtd-live`): использует
`config`, `plasma.prepare()`, `simulation.Simulation` и рисующие помощники
`visualization`, но ничего не сохраняет.

## Поток данных

```text
argv[config]
   │
   ▼
config.load_config(name) ──► cfg: dict
   │
   ├─► output.make_run_dir() ──► output/<timestamp>/
   ├─► log.setup_logging() ────► консоль + run.log
   ├─► output.copy_config() ───► config.toml
   │
   ▼
plasma.prepare(cfg) ───────► SimParams  (CPU, FP64)
   │
   ▼
simulation.run(params, cfg) ► SimResult  (GPU, FP32 → numpy)
   │
   ├─► output.save_fields()           fields.npz
   ├─► visualization.save_animation() <component>_animation.mp4
   └─► visualization.plot_final()     final_<component>.png  (+ окно при show_plot)
```

## Слои параметров

Физические параметры можно задавать двумя способами:

- напрямую в `[physics]` (конфиги `base` / `smoke` / `nano`);
- через необязательную секцию `[machine]` (группа связки, вариант B) или
  старую `[tokamak].machine` — тогда `config.resolve_physics()` выводит
  `b0 = B0` и `b0_grad = 1/R0` из параметров установки, а явные ключи
  `[physics]` их переопределяют. Необязательная секция `[geometry]`
  (`R_start`, `Z_start`, `radial_sign`) переносит якорь поля в начало бокса:
  `B(R) = B0·R0/R`, `R = R_start + radial_sign·x`, т.е. `b0 = B0·R0/R_start`,
  `b0_grad = radial_sign/R_start` (связь
  машинных и боксовых координат — в [`coordinates.md`](coordinates.md)).

`prepare()` всегда вызывает `resolve_physics()`, поэтому все режимы сходятся в
единый набор низкоуровневых параметров, и ядра о выборе режима не знают.

## Логирование

Настраивается в `log.setup_logging()` из секции `[logging]`:

- консоль — всегда;
- файл `output/<timestamp>/run.log` — при `file = true`.

Папка запуска создаётся **до** расчёта, поэтому лог и копия конфига сохраняются
даже при сбое. Сторонние логгеры (`numba_cuda_mlir`, `matplotlib`) приглушены до
`WARNING`.

## Контракты данных

### `SimParams` (`plasma.py`)

Неизменяемый набор подготовленных величин и CPU-массивов (FP64):

- геометрия и шаги: `Nx, Ny, Nz, n_steps, dx, dt, S, omega0, freq, src_x`,
  `threads_per_block`;
- безразмерные профили: `ne`, `wp2_eff`, `Oz`, `alpha`, `inv_1_O2`,
  `damping_mask`, `src_profile`.

### `Simulation` (`simulation.py`)

Пошаговый расчёт: держит поля и коэффициенты в VRAM, прогревает JIT и продвигает
время методом `step(n)`. Центральный срез для показа берётся через `frame()`
или `frame_magnitude()` (без накопления), угол пучка меняется на ходу через
`set_source_angle()`; на нём
построен вьювер `live`. Пакетный `run()` — тонкая обёртка над этим классом.

### `SimResult` (`simulation.py`)

Результат расчёта:

- `params` — исходный `SimParams`;
- `fields` — словарь `{"Ex", ..., "Jz"} → numpy.ndarray (Nx, Ny, Nz) float32`;
- `frames` — словарь `{компонента: (n_frames, Nx, Ny)}` центральных срезов
  (компоненты из `[output].plot_components`);
- `elapsed` — время расчёта, с;
- `mcells_per_sec` — производительность, млн ячеек/с;
- `plot_components` — кортеж имён выводимых компонент.

## Соглашения

- **Единицы.** Входные параметры — в СИ (Гц, метры, Тл, с⁻¹). Внутри расчёта
  используются безразмерные коэффициенты.
- **Точность.** Профили и коэффициенты считаются на CPU в FP64, на GPU
  передаются массивы FP32 (как в FluidX3D).
- **Именование.** Компоненты полей — `Ex, Ey, Ez, Bx, By, Bz, Jx, Jy, Jz`;
  индексы сетки — `i, j, k`.
- **Артефакты.** Все результаты пишутся в `output/<YYYY-MM-DD_HH-MM-SS>/` и
  не коммитятся (см. `.gitignore`).
- **Расширение.** Новые физические эффекты добавляются в `plasma.py` (профили) и
  `kernels.py` (ядра), не затрагивая ввод-вывод.

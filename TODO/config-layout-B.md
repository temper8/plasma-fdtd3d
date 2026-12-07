# Раскладка конфигов, вариант B: файлы-группы и `[include]`

Статус: **согласовано 2026-12-07, ветка `config-layout-B`.** Код не менялся.
Зонтичная задача — [`config-layout.md`](config-layout.md).

## Идея

Вместо одного большого конфига на прогон и вместо наследования от `default.toml`
папка-связка (например `configs/box_2d/`) хранит **маленькие файлы по группам**:
`grid/`, `physics/`, `source/`, `absorber/`, … Внутри каждой группы — варианты.
Прогонный файл не дублирует параметры, а **собирает** конфиг из выбранных
вариантов секцией `[include]`.

Так одновременно решаются две оси: вертикальное дробление (по группам) и
переиспользование (варианты групп). Конфиг `_a15` отличается только файлом в
`source/`, остальное берётся из тех же групп.

## Решения (приняты 2026-12-07)

1. **Ссылки — map:** `[include] group = "variant"`, где ключ — имя папки-группы,
   значение — имя файла варианта в ней.
2. **Имена папок-групп фиксированы = секции TOML** (см. список в структуре);
   имена вариантов внутри — свободные.
3. **Отсутствие обязательной группы в `[include]` — ошибка:** молчаливого
   код-дефолта нет.
4. **Прогонный файл поверх include добавляет только `[meta]`;** переопределять
   секции групп нельзя.

## Структура папки-связки

```text
configs/box_2d/
├── grid/          { 600x800.toml, 900x1600.toml, 1200x3200.toml }
├── physics/       { plasma.toml, vacuum.toml }
├── source/        { xmode.toml, xmode_a15.toml, xmode_a45.toml, omode.toml, circ_vacuum.toml }
├── absorber/      { strong.toml, weak.toml }
├── time/          { default.toml }
├── output/        { default.toml }
├── visualization/ { default.toml }
├── compute/       { default.toml }
└── runs/
    ├── x_mode_900x1600.toml
    └── x_mode_900x1600_a15.toml
```

Группа — полноценный TOML со своими секциями; число секций в файле группы не
ограничено (например `grid/900x1600.toml` задаёт и `[grid]`, и
`[absorber].pml_width` для 2D-среза).

```toml
# grid/900x1600.toml
[grid]
Nx = 900
Ny = 1600
Nz = 1

[absorber]
pml_width = [20, 20, 0]
```

```toml
# source/xmode_a15.toml
[source]
amplitude_ey = 0.05
poloidal_angle_deg = 15
```

```toml
# runs/x_mode_900x1600_a15.toml
[include]
grid          = "900x1600"
physics       = "plasma"
source        = "xmode_a15"
absorber      = "strong"
time          = "default"
output        = "default"
visualization = "default"
compute       = "default"

[meta]
name = "X-мода 900x1600, 15°"
derived_from = "x_mode_900x1600"
```

## Сборка

1. Читается прогонный файл `configs/<setup>/runs/<name>.toml`.
2. Для каждой пары `(group, variant)` из `[include]` читается
   `configs/<setup>/<group>/<variant>.toml`, его секции мержатся в общий cfg.
3. Поверх добавляется `[meta]` прогонного файла.
4. Прогон не может переопределять секции групп (решение 4).

Ошибки: неизвестная группа в `[include]`; пропущенная обязательная группа;
отсутствующий файл варианта; дубль секции из двух групп.

## Обязательные группы

Предлагаю обязательными считать все группы, кроме `[meta]` (он задаётся прямо в
прогонном файле): `grid`, `physics`, `source`, `absorber`, `time`, `output`,
`visualization`, `compute`. Точный список — мелочь, уточняется при реализации;
сейчас в `[include]` перечисляются все.

## Что затрагивается в коде

- `config.load_config` — новый путь сборки для папок-связок (run + `[include]`);
  плоский режим (один `.toml`) сохраняется.
- `config.resolve_config_path` — принимать `subdir/name` (например
  `box_2d/runs/x_mode_900x1600_a15`).
- Тесты: побитовая эквивалентность собранного конфига текущему плоскому для
  представительного набора; ошибки `[include]`; адаптация `ALL_CONFIGS` /
  `DERIVED_DIFFS` под пути.
- `docs/config.md` — группы, `[include]`, CLI.

## Открытые мелочи

- Точный список обязательных групп (см. выше).
- Нужен ли `runs/` в пути CLI или прогоны лежат прямо в папке связки.
- Дублирование номеров установки (решение 1(а) в
  [`config-layout.md`](config-layout.md)) в терминах групп: отдельная группа
  `machine/` внутри `T-15MD_2d/`, `T-15MD_3D/`, `Globus-M2_*`, `FT-2_*`.
- Судьба `x_mode_3d_300x200x200` (в `box_3D` или в `T-15MD_3D/`).

## Связано с

- [`config-layout.md`](config-layout.md) — зонтичная задача и состав папок.
- [`tokamak-geometry.md`](tokamak-geometry.md) — рост к машинным координатам,
  форме сечения и разряду.
- [`../docs/config.md`](../docs/config.md) — текущее описание конфигов.

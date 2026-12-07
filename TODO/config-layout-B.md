# Раскладка конфигов, вариант B: файлы-группы и `[include]`

Статус: **резолвер `[include]` реализован 2026-12-07, ветка `config-layout-B`.**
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

## Обязательные секции

Обязательными считаются секции собранного конфига, без которых расчёт не
запустится: `grid`, `time`, `physics`, `source`, `absorber`, `output`,
`visualization`, `compute`. `[output]` задаётся прямо в прогонном файле (не
группой), `[meta]` — тоже; `logging` необязательна (есть код-дефолты). Список —
`config.REQUIRED_SECTIONS`; проверяется после сборки.

## Слои токамака: группы `machine` и `discharge` (вариант B)

Для токомачных связок добавляются группы `machine` (геометрия + номинал `B0`)
и `discharge` (разряд **внутри** связки). Ссылки — как у всех групп:
`[include] machine = "..."`, `discharge = "..."`. Секция `[tokamak]` уходит;
`resolve_physics` читает `cfg["machine"]`/`cfg["discharge"]`. Слои — в
[`tokamak-geometry.md`](tokamak-geometry.md), раздел «Слои параметров».

Форма файла установки — группа `machine/`, единственный вариант
`machine/default.toml` с секцией `[machine]` (заготовки переведены 2026-12-07).

## CLI и адресация прогонов (принято 2026-12-07)

Прогон адресуется как `<setup>/<имя-прогона>`, а папку `runs/` в пути
**опускают**: `runs/` — часть раскладки, а не адрес. Отсюда однозначное правило:
**конфиг — это только `configs/<setup>/runs/<имя>.toml`**; групповые файлы,
`machine.toml` и `configs/machines/` конфигами не считаются.

| Ввод | Файл |
| --- | --- |
| `box_2d/x_mode_2d_900x1600x1` | `configs/box_2d/runs/x_mode_2d_900x1600x1.toml` |
| `box_2d/runs/x_mode_2d_900x1600x1` (полный путь — тоже принимается) | то же |
| `x_mode_2d_900x1600x1` (без setup) | поиск по всем `*/runs/`; несколько совпадений — ошибка, нужен setup |
| `base` | `configs/box_3d/runs/base.toml` |

Следствия:

- Коллизии имён между связками (`t15md_2d` и `box_2d` имеют
  `x_mode_2d_900x1600x1`) разрешаются путём: имя прогона внутри связки менять не
  нужно.
- Набор доступных конфигов = прогоны из `runs/`; групповые `default`/`plasma`/
  `900x1600` и `machine.toml` из перечня выпадают.
- Заготовка `t15md_2d` (2026-12-07) устроена по этому правилу: группы +
  `machine/default.toml` + один прогон `runs/x_mode_2d_900x1600x1.toml`.

Алгоритм `resolve_config_path` (реализован):

1. отклонить абсолютный путь и `..`;
2. `setup[/runs]/name` → `configs/<setup>/runs/<name>.toml`;
3. одиночное имя → `configs/*/runs/<name>.toml`; более одного совпадения —
   `ValueError`;
4. файла нет → вернуть ожидаемый путь (ошибку бросит `load_config`).

## Реализация (2026-12-07)

- `config.resolve_config_path` — адрес `<setup>/<имя>` (и `runs/` явно),
  одиночное имя по `configs/*/runs/`; абсолютный путь и `..` → `ValueError`,
  неоднозначное одиночное имя → `ValueError`.
- `config.load_config` — плоский TOML или сборка прогона: секции групп из
  `[include]` + `[output]`/`[meta]` прогона; ошибки — неизвестная группа, дубль
  секции, лишняя секция прогона, отсутствие обязательной секции.
- `config.available_configs()` — идентификаторы `<setup>/<имя>` только из
  `configs/*/runs/*.toml`; на него переведены `configviz._available_configs`
  и `live._available_configs`.
- `config.resolve_physics` — читает секцию `[machine]` (вариант B) наравне со
  старой `[tokamak]`.
- Тесты `test_config.py` / `test_configviz.py` переведены на адреса и
  `available_configs()`; добавлены проверки неоднозначности и запрета `..`.
- Документация: `README.md`, `docs/config.md`, `docs/modules.md`,
  `docs/architecture.md`.

Осталось: `output.copy_config` копирует тонкий прогонный файл, а не собранный
cfg — для полной воспроизводимости нужен TOML-писатель (или копия групп рядом).

## Что затрагивается в коде

- `config.load_config` — новый путь сборки для папок-связок (run + `[include]`);
  плоский режим (один `.toml`) сохраняется.
- `config.resolve_config_path` — принимать `setup/name` (например
  `box_2d/x_mode_2d_900x1600x1`; `runs/` в пути опускается — см. «CLI и
  адресация прогонов»).
- Тесты: побитовая эквивалентность собранного конфига текущему плоскому для
  представительного набора; ошибки `[include]`; адаптация `ALL_CONFIGS` /
  `DERIVED_DIFFS` под пути.
- `docs/config.md` — группы, `[include]`, CLI.

## Открытые мелочи

- Точный список обязательных групп (см. выше).
- ~~Нужен ли `runs/` в пути CLI или прогоны лежат прямо в папке связки.~~
  Решено: `runs/` в пути опускается — см. «CLI и адресация прогонов».
- Раскладка слоёв установки и разряда (решение 1(а)): группы `machine/` и
  `discharge/` внутри связки; механика ссылок — вариант B (см. «Слои токамака»).
- Судьба `x_mode_3d_300x200x200` (в `box_3d` или в `t15md_3d/`).

## Связано с

- [`config-layout.md`](config-layout.md) — зонтичная задача и состав папок.
- [`tokamak-geometry.md`](tokamak-geometry.md) — рост к машинным координатам,
  форме сечения и разряду.
- [`../docs/config.md`](../docs/config.md) — текущее описание конфигов.

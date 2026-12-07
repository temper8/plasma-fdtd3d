"""Загрузка TOML-конфигурации и разбор аргументов командной строки."""

import argparse
import tomllib
from pathlib import Path

# Каталог конфигураций (в корне репозитория; код лежит в src/plasma_fdtd3d/)
CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
MACHINE_DIR = CONFIG_DIR / "machines"


# Значения необязательной секции [meta] по умолчанию
META_DEFAULTS = {"name": "", "title": "", "description": "", "derived_from": "",
                 "tags": []}

# Допустимые значения [meta].tags — назначение конфига для фильтрации/выборок.
# Тег — это метка, а не переключатель: на расчёт он не влияет.
META_TAGS = frozenset({
    "3d", "2d", "plasma", "vacuum", "x-mode", "o-mode",
    "reference", "control", "regression", "perf", "physics", "oblique",
})

# Поля записи уровня контуров в [visualization].contour_levels
CONTOUR_LEVEL_KEYS = ("value", "color", "label")

# Значение [visualization].axis_aspect, включающее автоматический масштаб осей
AXIS_ASPECT_AUTO = (0.0, 0.0)

# Все компоненты поля, доступные для вывода (совпадает с набором полей в
# simulation.run); используется для валидации [output].plot_components.
FIELD_COMPONENTS = ("Ex", "Ey", "Ez", "Bx", "By", "Bz", "Jx", "Jy", "Jz")


def _search_config_dir(filename):
    """Все файлы ``filename`` в ``configs/``, кроме машин (``configs/machines/``)."""
    return sorted(p for p in CONFIG_DIR.rglob(filename)
                  if MACHINE_DIR not in p.parents)


def resolve_config_path(name):
    """Преобразует имя конфига в путь внутри ``configs/`` (с расширением .toml).

    Имя может быть как полным путём относительно ``configs/``
    (``box_2d/x_mode_2d_900x1600x1``), так и просто именем файла
    (``x_mode_2d_900x1600x1``): во втором случае файл ищется по всем
    подпапкам-связкам, кроме ``configs/machines/``. Совпадение имён в разных
    связках — ошибка (нужен путь).
    """
    filename = name if name.endswith(".toml") else f"{name}.toml"
    direct = CONFIG_DIR / filename
    if direct.is_file():
        return direct
    matches = _search_config_dir(filename)
    if len(matches) > 1:
        found = ", ".join(str(p.relative_to(CONFIG_DIR)) for p in matches)
        raise ValueError(f"Неоднозначное имя конфигурации {name!r}: {found}")
    return matches[0] if matches else direct


def load_config(name):
    """Читает TOML-конфигурацию симуляции по имени. Файл обязателен."""
    path = resolve_config_path(name)
    if not path.is_file():
        raise FileNotFoundError(f"Не найден файл конфигурации: {path}")
    with path.open("rb") as f:
        return tomllib.load(f)


def load_machine(name):
    """Читает параметры установки из ``configs/machines/<name>.toml``."""
    path = MACHINE_DIR / f"{name}.toml"
    if not path.is_file():
        raise FileNotFoundError(f"Не найден файл установки: {path}")
    with path.open("rb") as f:
        return tomllib.load(f)


def meta(cfg):
    """Возвращает необязательную секцию ``[meta]`` с значениями по умолчанию.

    Конфиг без ``[meta]`` даёт пустые строки и пустой список ``tags``:
    заголовки графиков тогда остаются историческими (см.
    ``visualization._title_text``), а в лог и в дашборд ничего не добавляется.
    Список тегов всегда копируется, чтобы его правка не затронула
    ``META_DEFAULTS``.
    """
    values = {**META_DEFAULTS, **cfg.get("meta", {})}
    values["tags"] = list(values.get("tags", []))
    return values


def normalize_contour_levels(raw):
    """Приводит ``[visualization].contour_levels`` к записям ``{value, color, label}``.

    Уровень задаётся таблицей ``{ value = ..., color = ..., label = ... }``:
    ``value`` — плотность в м⁻³ (обязательна), ``color`` — цвет линии (пустая
    строка — автоматический цвет из палитры визуализации), ``label`` — подпись
    для легенды (пустая — только значение). Для совместимости принимается и
    старый вид — список чисел: он даёт уровень без цвета и подписи.

    Неизвестный ключ записи или отсутствие ``value`` — ошибка: опечатка в имени
    поля иначе молча потерялась бы.
    """
    if not isinstance(raw, (list, tuple)):
        raise ValueError("contour_levels должен быть списком уровней")
    specs = []
    for item in raw:
        if isinstance(item, dict):
            unknown = sorted(set(item) - set(CONTOUR_LEVEL_KEYS))
            if unknown:
                raise ValueError(f"Неизвестный ключ contour_levels: {unknown}")
            if "value" not in item:
                raise ValueError("Запись contour_levels должна содержать ключ 'value'")
            value = item["value"]
            color, label = item.get("color", ""), item.get("label", "")
        else:
            value, color, label = item, "", ""
        specs.append({"value": float(value), "color": str(color), "label": str(label)})
    return specs


def contour_levels(cfg):
    """Уровни контуров плотности из ``[visualization]`` (см. ``normalize_contour_levels``)."""
    vis = cfg.get("visualization", {})
    return normalize_contour_levels(vis.get("contour_levels", []))


def normalize_axis_aspect(raw):
    """Приводит ``[visualization].axis_aspect`` к паре ``(x, y)``.

    Пара задаёт относительные масштабы осей: в ``matplotlib`` уходит
    ``aspect = y / x``. ``(0.0, 0.0)`` — автоматический масштаб (оси растягиваются
    под окно фигуры), ``(1.0, 1.0)`` — физически равные масштабы (1 см по X и по Y
    занимают на экране одинаковую длину), ``(2.0, 1.0)`` — единица X вдвое шире
    единицы Y.

    Частичный ноль (``(0, 2)``) — ошибка: ноль означает «авто» целиком, а не
    «авто по одной оси», и допускал бы две разные трактовки. Отрицательные
    масштабы тоже запрещены.
    """
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError("axis_aspect должен быть парой [x, y]")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw):
        raise ValueError("axis_aspect должен содержать два числа")
    x, y = float(raw[0]), float(raw[1])
    if (x == 0.0) != (y == 0.0):
        raise ValueError("axis_aspect: ноль допустим только в паре [0, 0] (авто)")
    if x < 0.0 or y < 0.0:
        raise ValueError("axis_aspect: масштабы не могут быть отрицательными")
    return x, y


def axis_aspect(cfg):
    """Пара масштабов осей из ``[visualization]`` (см. ``normalize_axis_aspect``)."""
    vis = cfg.get("visualization", {})
    return normalize_axis_aspect(vis.get("axis_aspect", AXIS_ASPECT_AUTO))


def normalize_plot_components(raw):
    """Приводит ``[output].plot_components`` к непустому списку компонент.

    Ключ обязателен: без него неясно, какие поля рисовать, а молчаливый
    default ``["Ey"]`` прятал бы опечатку. Значение — список имён компонент
    (``Ex``, ``Ey``, ``Ez``, ``Bx``, ``By``, ``Bz``, ``Jx``, ``Jy``, ``Jz``);
    порядок сохраняется (масштаб шаблона вывода — одна компонента — один файл),
    дубликаты убираются. Пустой список или неизвестная компонента — ошибка.
    """
    if not isinstance(raw, (list, tuple)):
        raise ValueError("plot_components должен быть списком компонент")
    components = []
    for name in raw:
        if name not in FIELD_COMPONENTS:
            raise ValueError(
                f"Неизвестная компонента plot_components: {name!r} "
                f"(допустимо: {', '.join(FIELD_COMPONENTS)})")
        if name not in components:
            components.append(name)
    if not components:
        raise ValueError("plot_components не может быть пустым: укажите компоненту")
    return components


def plot_components(cfg):
    """Обязательный список компонент кадров/графиков из ``[output]``.

    Если ключа нет — ``ValueError``: он необязателен на уровне TOML только
    формально, по смыслу же обязан быть в каждом конфиге (см.
    ``normalize_plot_components``).
    """
    out = cfg.get("output", {})
    if "plot_components" not in out:
        raise ValueError(
            "В [output] обязателен ключ 'plot_components' — список компонент "
            "для анимации и финального графика (например, [\"Ey\"])")
    return normalize_plot_components(out["plot_components"])


def resolve_physics(cfg):
    """Возвращает низкоуровневые параметры ``[physics]`` с учётом ``[tokamak]``.

    Без секции ``[tokamak]`` возвращает ``[physics]`` без изменений. Если задана
    ``[tokamak].machine``, из параметров установки выводятся ``b0`` и ``b0_grad``
    (``b0 = B0``, ``b0_grad = 1/R0``), а явно заданные ключи ``[physics]`` их
    переопределяют.
    """
    physics = dict(cfg.get("physics", {}))
    tokamak = cfg.get("tokamak")
    if tokamak is None:
        return physics
    if "machine" not in tokamak:
        raise ValueError("Секция [tokamak] должна содержать ключ 'machine'")

    machine = load_machine(tokamak["machine"])
    derived = {"b0": machine["B0"], "b0_grad": 1.0 / machine["R0"]}
    return {**derived, **physics}


def parse_args(argv=None):
    """Разбирает аргументы командной строки."""
    parser = argparse.ArgumentParser(
        prog="pfdtd",
        description="3D FDTD: распространение и отражение X-моды в замагниченной плазме",
    )
    parser.add_argument(
        "config",
        help="имя файла конфигурации в configs/ (обязательно; .toml можно опускать)",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=None,
        metavar="N",
        help="индекс CUDA-устройства (по умолчанию 0)",
    )
    return parser.parse_args(argv)

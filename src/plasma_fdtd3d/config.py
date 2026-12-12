"""Загрузка TOML-конфигурации и разбор аргументов командной строки."""

import argparse
import tomllib
from pathlib import Path

from . import config_schema

# Каталог конфигураций (в корне репозитория; код лежит в src/plasma_fdtd3d/)
CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
MACHINE_DIR = CONFIG_DIR / "machines"

# Папка прогонов внутри связки: configs/<setup>/runs/<name>.toml. Связка —
# папка-семейство (box_2d, t15md_3d, ...), хранящая конфиги по группам.
RUNS_DIRNAME = "runs"

# Группы, которые может подтянуть [include]: имя папки = имя секции TOML.
# Источник — docs/config-schema.toml (structure.groups); output/ отсутствует,
# потому что группа output/ не существует, а секция [output] задаётся в прогоне.
GROUPS = frozenset(config_schema.groups())

# Секции, которые прогонный файл задаёт поверх [include]; переопределять
# секции групп нельзя (решение 4 в TODO/config-layout-B.md).
RUN_SECTIONS = config_schema.run_sections()

# Секции, обязательные в собранном конфиге: без них расчёт не запустится.
REQUIRED_SECTIONS = config_schema.required_sections()

# Ключи профиля разряда (плотность/температура). Каждая величина должна быть
# задана ровно в одном месте — либо в [physics], либо в [discharge]; иначе ошибка
# (см. check_discharge_conflicts).
DISCHARGE_PROFILE_KEYS = (
    # плотность: таблица / аналитика / линейная (physics)
    "ne_rho", "ne_values", "ne0", "ne_edge", "ne_alpha", "ne_gamma",
    "ne_edge_width", "density_x_start", "density_gradient",
    # температура
    "Te0", "Te_edge", "Te_alpha", "Te_gamma", "Te_edge_width",
)

# Профиль — одна физическая величина с одним хозяином. Проверяем по величине,
# а не по имени ключа: таблица (``ne_rho``/``ne_values``) и аналитика (``ne0``/…)
# задают одну и ту же плотность.
DISCHARGE_DENSITY_KEYS = tuple(
    k for k in DISCHARGE_PROFILE_KEYS if k.startswith(("ne", "density")))
DISCHARGE_TEMPERATURE_KEYS = tuple(
    k for k in DISCHARGE_PROFILE_KEYS if k.startswith("Te"))

# Ключи разряда, которые :func:`resolve_physics` переносит в ``[physics]``:
# профиль (ne/Te) и параметры для ``nu_ei``. Метаданные (``name``, ``Ip``)
# остаются в ``[discharge]``.
DISCHARGE_MERGE_KEYS = DISCHARGE_PROFILE_KEYS + ("Zeff", "lnLambda", "nu")


# Значения необязательной секции [meta] по умолчанию
META_DEFAULTS = {"name": "", "title": "", "description": "", "derived_from": "",
                 "tags": []}

# Допустимые значения [meta].tags — назначение конфига для фильтрации/выборок.
# Тег — это метка, а не переключатель: на расчёт он не влияет.
META_TAGS = frozenset(config_schema.enum("meta_tags"))

# Поля записи уровня контуров в [visualization].contour_levels
CONTOUR_LEVEL_KEYS = config_schema.enum("contour_level_keys")

# Значение [visualization].axis_aspect, включающее автоматический масштаб осей
AXIS_ASPECT_AUTO = (0.0, 0.0)

# Все компоненты поля, доступные для вывода (совпадает с набором полей в
# simulation.run); используется для валидации [output].plot_components.
FIELD_COMPONENTS = config_schema.enum("field_components")


def _read_toml(path):
    """Читает TOML-файл."""
    with path.open("rb") as f:
        return tomllib.load(f)


def resolve_config_path(name):
    """Преобразует адрес конфига в путь внутри ``configs/``.

    Адрес прогона — ``<setup>/<имя>`` (``box_2d/x_mode_2d_900x1600x1``): папка
    ``runs/`` в пути опускается, но принимается и явно. Одиночное имя ищется по
    всем связкам (``configs/*/runs/``); совпадение в разных связках — ошибка
    (нужен адрес со связкой). Плоский файл в корне ``configs/`` тоже
    поддерживается — для совместимости со старым режимом.

    Абсолютные пути и ``..`` запрещены: имя остаётся внутри ``configs/``.
    """
    name = name.replace("\\", "/")
    if Path(name).is_absolute():
        raise ValueError(f"Абсолютный путь недопустим: {name!r}")
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise ValueError(f"Недопустимое имя конфигурации: {name!r}")
    if parts[-1].endswith(".toml"):
        parts[-1] = parts[-1][:-5]
    if not parts[-1]:
        raise ValueError(f"Недопустимое имя конфигурации: {name!r}")

    if len(parts) >= 2:
        setup, rest = parts[0], parts[1:]
        if rest[0] == RUNS_DIRNAME:
            rest = rest[1:]
        if len(rest) != 1:
            raise ValueError(f"Недопустимый адрес прогона: {name!r}")
        return CONFIG_DIR / setup / RUNS_DIRNAME / f"{rest[0]}.toml"

    run_name = parts[0]
    matches = sorted(CONFIG_DIR.glob(f"*/{RUNS_DIRNAME}/{run_name}.toml"))
    if len(matches) > 1:
        found = ", ".join(str(p.relative_to(CONFIG_DIR)) for p in matches)
        raise ValueError(f"Неоднозначное имя конфигурации {name!r}: {found}")
    if matches:
        return matches[0]
    return CONFIG_DIR / f"{run_name}.toml"


def run_sort_key(name):
    """Ключ сортировки прогонов: обычные раньше, диагностические ``error*`` — в конце.

    Принимает как полный адрес ``<связка>/<прогон>``, так и голое имя прогона;
    внутри группы имена остаются по алфавиту. Так первый прогон связки — рабочий,
    а фикстуры ошибок (``error_*``) не открываются по умолчанию.
    """
    return (name.split("/")[-1].startswith("error"), name)


def available_configs():
    """Идентификаторы доступных прогонов — ``<setup>/<имя>`` (относительно configs/).

    Групповые файлы и ``machine.toml`` прогонами не считаются: в список попадают
    только ``configs/*/runs/*.toml`` (и плоские файлы в корне ``configs/``).
    Диагностические ``error*`` — в конце списка (:func:`run_sort_key`).
    """
    names = [f"{p.parent.parent.name}/{p.stem}"
             for p in CONFIG_DIR.glob(f"*/{RUNS_DIRNAME}/*.toml")]
    names += [p.stem for p in CONFIG_DIR.glob("*.toml")]
    return sorted(names, key=run_sort_key)


def grouped_configs():
    """Связки и их прогоны для двухуровневого выбора конфига.

    Возвращает список ``(связка, [имена прогонов])``, отсортированный по
    связке; прогоны внутри связки отсортированы. Плоские имена (без ``/``) в
    список не входят.
    """
    groups = {}
    for name in available_configs():
        if "/" in name:
            setup, run = name.split("/", 1)
            groups.setdefault(setup, []).append(run)
    return [(setup, groups[setup]) for setup in sorted(groups)]


def split_address(address):
    """Разбирает адрес ``<связка>/<прогон>``.

    Возвращает ``(связка, прогон)``; для голого имени связка — ``None``.
    """
    if "/" in address:
        setup, run = address.split("/", 1)
        return setup, run
    return None, address


def select_address(address=None):
    """Стартовая пара ``(связка, прогон)`` для двухуровневого выбора.

    Принимает ``<связка>/<прогон>``, голое имя прогона или ``None``.
    Неизвестные и неоднозначные имена заменяются первым доступным; при
    отсутствии прогонов возвращает ``("", "")``.
    """
    groups = grouped_configs()
    if not groups:
        return "", ""
    if address:
        setup, run = split_address(address)
        if setup is not None:
            for s, runs in groups:
                if s == setup:
                    return setup, run if run in runs else (runs[0] if runs else "")
            return groups[0][0], groups[0][1][0] if groups[0][1] else ""
        for s, runs in groups:
            if run in runs:
                return s, run
    setup, runs = groups[0]
    return setup, runs[0] if runs else ""


def _assemble_run(path, run_cfg):
    """Собирает прогон: секции групп из ``[include]`` + ``[output]``/``[meta]``.

    Секции берутся из ``configs/<setup>/<группа>/<вариант>.toml`` и мержатся в
    один cfg. Прогонный файл добавляет поверх только ``[output]`` и ``[meta]``;
    переопределять секции групп нельзя (иначе конфиг перестал бы быть сборкой из
    переиспользуемых частей). Отсутствие обязательной секции — ошибка.
    """
    setup = path.relative_to(CONFIG_DIR).parts[0]
    include = run_cfg["include"]
    if not isinstance(include, dict):
        raise ValueError(f"[include] должен быть таблицей: {path}")

    cfg = {}
    sources = {}  # секция -> файл-источник (для подробных сообщений)
    for group, variant in include.items():
        if group not in GROUPS:
            raise ValueError(f"Неизвестная группа [include]: {group!r} ({path})")
        if not isinstance(variant, str):
            raise ValueError(f"Вариант группы {group!r} должен быть строкой ({path})")
        group_path = CONFIG_DIR / setup / group / f"{variant}.toml"
        if not group_path.is_file():
            raise FileNotFoundError(f"Не найден файл группы {group!r}: {group_path}")
        for section, data in _read_toml(group_path).items():
            if section in cfg:
                raise ValueError(f"Секция {section!r} задана дважды (группа {group!r})")
            cfg[section] = data
            sources[section] = group_path.relative_to(CONFIG_DIR.parent).as_posix()

    extra = sorted(set(run_cfg) - {"include"} - set(RUN_SECTIONS))
    if extra:
        raise ValueError(
            f"Прогон может задавать только {list(RUN_SECTIONS)}: {extra} ({path})")
    for section in RUN_SECTIONS:
        if section in run_cfg:
            if section in cfg:
                raise ValueError(f"Секция {section!r} задана дважды ({path})")
            cfg[section] = run_cfg[section]

    # Жёсткое правило режима (docs/config-schema.toml, [modes]): токaмаковая
    # связка (есть [machine]/[tokamak]) берёт физику из [discharge] и запрещает
    # [physics]; остальные — наоборот. Так исключены молчаливые гибриды.
    mode_name = "tokamak" if ("machine" in cfg or "tokamak" in cfg) else "slab"
    mode = config_schema.mode(mode_name)
    forbidden = [s for s in mode.get("forbids", ()) if s in cfg]
    if forbidden:
        raise ValueError(
            f"Режим {mode_name!r}: секции {forbidden} недопустимы ({path}). "
            f"{mode.get('message', '')}".rstrip())
    required = list(REQUIRED_SECTIONS)
    required += [s for s in mode.get("requires", ()) if s not in required]
    missing = [s for s in required if s not in cfg]
    if missing:
        raise ValueError(
            f"В собранном конфиге нет секций: {', '.join(missing)} ({path})")
    # Семантические конфликты профиля проверяем здесь (знаем файлы-источники)
    # и кладём готовый текст в служебный ключ. Он не dict, поэтому config_dump
    # его пропускает, а resolve_physics бросает как ValueError.
    message = _discharge_conflict_message(cfg, sources)
    if message:
        cfg["__validation__"] = message
    return cfg


def load_config(name):
    """Читает конфигурацию: плоский TOML или прогон со сборкой ``[include]``."""
    path = resolve_config_path(name)
    if not path.is_file():
        raise FileNotFoundError(f"Не найден файл конфигурации: {path}")
    cfg = _read_toml(path)
    if "include" not in cfg:
        return cfg
    return _assemble_run(path, cfg)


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


def _discharge_conflict_message(cfg, sources=None):
    """Текст ошибки двойного задания профиля или ``None``, если конфликта нет.

    Плотность/``Te`` — одно физическое поле, у него должен быть один хозяин.
    Две копии (например, при миграции профиля в ``[discharge]``) — ошибка
    автора конфига, а не повод молча выбирать главного. Сравниваются **величины**
    (плотность и температура), а не имена ключей: таблица ``ne_rho``/``ne_values``
    и аналитика ``ne0``/… задают одну и ту же плотность. Числовые скаляры
    (``nu``, ``Zeff``, ``lnLambda``) пока не входят.

    ``sources`` — карта ``{секция: путь}`` из :func:`_assemble_run`; если она
    передана, в текст попадают конкретные файлы-источники.
    """
    discharge, physics = cfg.get("discharge"), cfg.get("physics")
    if not discharge or not physics:
        return None
    groups = []
    for label, keys in (("плотность", DISCHARGE_DENSITY_KEYS),
                        ("температура", DISCHARGE_TEMPERATURE_KEYS)):
        in_physics = [k for k in keys if k in physics]
        in_discharge = [k for k in keys if k in discharge]
        if in_physics and in_discharge:
            groups.append((label, in_physics, in_discharge))
    if not groups:
        return None
    lines = ["Профиль разряда задан дважды — и в [physics], и в [discharge].", "",
             "Совпадающие величины:"]
    for label, in_physics, in_discharge in groups:
        lines.append(f"  • {label}:")
        lines.append(f"      [physics]   — {', '.join(in_physics)}")
        lines.append(f"      [discharge] — {', '.join(in_discharge)}")
    if sources:
        lines.append("")
        lines.append("Источники:")
        if "physics" in sources:
            lines.append(f"  • [physics]   ← {sources['physics']}")
        if "discharge" in sources:
            lines.append(f"  • [discharge] ← {sources['discharge']}")
    lines += [
        "",
        "Плотность (ne_*, density_*) и температура (Te_*) должны быть ровно в одном",
        "месте: иначе неясно, какой профиль брать в расчёт.",
        "",
        "Как исправить — оставьте профиль только в одной секции:",
        "  • оставить в [physics]   — уберите ключи из discharge/<вариант>.toml;",
        "  • оставить в [discharge] — уберите ключи из physics/<вариант>.toml.",
    ]
    return "\n".join(lines)


def check_discharge_conflicts(cfg):
    """Ошибка, если профиль разряда задан и в ``[physics]``, и в ``[discharge]``.

    Запасной путь для конфигов, собранных вручную (без ``__validation__``):
    текст без файлов-источников. Собранные прогоны бросают подробное сообщение
    из ``resolve_physics`` (см. :func:`_discharge_conflict_message`).
    """
    message = _discharge_conflict_message(cfg)
    if message:
        raise ValueError(message)


def resolve_physics(cfg):
    """Возвращает низкоуровневые параметры ``[physics]`` с учётом установки.

    Установка берётся из секции ``[machine]`` (вариант B: группа ``machine/``)
    или, для совместимости, из старой ``[tokamak].machine`` (файл в
    ``configs/machines/``). Без установки возвращает ``[physics]`` без
    изменений. Иначе из параметров установки выводятся ``b0`` и ``b0_grad``,
    а явно заданные ключи ``[physics]`` их переопределяют.

    Необязательная секция ``[geometry]`` привязывает бокс к машинным
    координатам: ``R_start`` задаёт большой радиус точки ``x = 0``, а
    ``radial_sign`` (±1, по умолчанию +1) — направление оси ``x``:
    ``R = R_start + radial_sign·x``. Поле строится как ``B(R) = B0·R0/R``, что
    даёт ``b0 = B0·R0/R_start`` и ``b0_grad = radial_sign/R_start``
    (``radial_sign = +1`` — ``+x`` наружу, к росту R; ``-1`` — внутрь).
    Ключи ``poloidal_tilt_deg`` и ``toroidal_angle_deg`` — заглушки под будущий
    поворот осей, пока не влияют на расчёт. Без ``[geometry]`` якорь — ``R0``
    (``b0_grad = 1/R0``). ``[geometry]`` требует ``[machine]``.

    В результат пробрасываются также ``R0``, ``a``, ``kappa``, ``delta`` из
    ``[machine]`` и ``R_start``, ``Z_start``, ``radial_sign``,
    ``poloidal_tilt_deg`` из ``[geometry]`` — вход для профилей по метке потока
    (этап B); ядро по-прежнему читает только ``[physics]``. Явные ключи
    ``[physics]`` перекрывают выведенные.
    """
    validation = cfg.get("__validation__")
    if validation:
        raise ValueError(validation)
    check_discharge_conflicts(cfg)
    physics = dict(cfg.get("physics", {}))
    discharge = cfg.get("discharge")
    if discharge:
        # Профиль разряда — единый источник: переносим его физические ключи в
        # physics, чтобы ядро по-прежнему читало только [physics]. Явные ключи
        # [physics] важнее; пересечение профиля отвергнуто выше.
        for key in DISCHARGE_MERGE_KEYS:
            if key in discharge:
                physics.setdefault(key, discharge[key])
    geometry = cfg.get("geometry")
    machine = cfg.get("machine")
    if machine is None:
        tokamak = cfg.get("tokamak")
        if tokamak is not None:
            if "machine" not in tokamak:
                raise ValueError("Секция [tokamak] должна содержать ключ 'machine'")
            machine = load_machine(tokamak["machine"])
    if machine is None:
        if geometry is not None:
            raise ValueError("Секция [geometry] требует секции [machine]")
        return physics

    r_start = machine["R0"]
    sign = 1
    if geometry is not None:
        r_start = geometry.get("R_start")
        if isinstance(r_start, bool) or not isinstance(r_start, (int, float)):
            raise ValueError("[geometry].R_start должен быть числом")
        if r_start <= 0.0:
            raise ValueError("[geometry].R_start должен быть больше нуля")
        sign = geometry.get("radial_sign", 1)
        if isinstance(sign, bool) or sign not in (-1, 1):
            raise ValueError("[geometry].radial_sign должен быть +1 или -1")
    derived = {"b0": machine["B0"] * machine["R0"] / r_start,
               "b0_grad": sign / r_start}
    # Форма сечения и привязка бокса — для профилей по метке потока (этап B).
    # Явные ключи [physics] перекрывают выведенные. Частичные [machine] (без
    # a/kappa/delta) допустимы: добавляем только присутствующие ключи.
    for key in ("a", "kappa", "delta"):
        if key in machine:
            derived[key] = machine[key]
    derived["R0"] = machine["R0"]
    derived["R_start"] = r_start
    derived["radial_sign"] = sign
    if geometry is not None:
        derived["Z_start"] = geometry.get("Z_start", 0.0)
        derived["poloidal_tilt_deg"] = geometry.get("poloidal_tilt_deg", 0.0)
    return {**derived, **physics}


def resolve_source(cfg):
    """Возвращает ``[source]`` с гарантированным ключом ``freq``.

    Частота зондирования живёт в ``[source]`` (частота — свойство излучённой
    волны, а не плазмы; ``[physics]`` остаётся плазме и её численным
    параметрам). Ключ обязателен: без него не вывести ``lambda0``, ``dx`` и
    ``omega0``. Обратной совместимости со старым местом (``[physics].freq``)
    нет — все конфиги репозитория мигрированы.
    """
    source = dict(cfg.get("source", {}))
    if "freq" not in source:
        raise ValueError(
            "В [source] обязателен ключ 'freq' (частота зондирования, Гц). "
            "Раньше он лежал в [physics] — перенесите его в [source].")
    return source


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

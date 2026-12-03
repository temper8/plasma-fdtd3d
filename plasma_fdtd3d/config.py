"""Загрузка TOML-конфигурации и разбор аргументов командной строки."""

import argparse
import tomllib
from pathlib import Path

# Каталог конфигураций (в корне репозитория) и имя конфига по умолчанию
CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
MACHINE_DIR = CONFIG_DIR / "machines"
DEFAULT_CONFIG = "default"


# Значения необязательной секции [meta] по умолчанию
META_DEFAULTS = {"name": "", "title": "", "description": "", "derived_from": ""}


def resolve_config_path(name):
    """Преобразует имя конфига в путь внутри ``configs/`` (с расширением .toml)."""
    filename = name if name.endswith(".toml") else f"{name}.toml"
    return CONFIG_DIR / filename


def load_config(name=DEFAULT_CONFIG):
    """Читает TOML-конфигурацию симуляции. Файл обязателен."""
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

    Конфиг без ``[meta]`` даёт пустые строки: заголовки графиков тогда
    остаются историческими (см. ``visualization._title_text``), а в лог и в
    дашборд ничего не добавляется.
    """
    return {**META_DEFAULTS, **cfg.get("meta", {})}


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
        prog="plasma_fdtd3d",
        description="3D FDTD: распространение и отражение X-моды в замагниченной плазме",
    )
    parser.add_argument(
        "config",
        nargs="?",
        default=DEFAULT_CONFIG,
        help=f"имя файла конфигурации в configs/ (по умолчанию: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=None,
        metavar="N",
        help="индекс CUDA-устройства (по умолчанию 0)",
    )
    return parser.parse_args(argv)

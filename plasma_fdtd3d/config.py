"""Загрузка TOML-конфигурации и разбор аргументов командной строки."""

import argparse
import tomllib
from pathlib import Path

# Каталог конфигураций (в корне репозитория) и имя конфига по умолчанию
CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
DEFAULT_CONFIG = "default"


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
    return parser.parse_args(argv)

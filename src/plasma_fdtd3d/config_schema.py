"""Схема формата конфигурации: загрузка, доступ и рендер справочника.

Единый источник — ``docs/config-schema.toml``. Из него выводятся допустимые
группы ``[include]``, run-секции, обязательные секции, словари тегов/компонент
(их использует :mod:`plasma_fdtd3d.config`) и генерируется справочник
``docs/config-schema.md``.

Процедурные проверки (конфликт discharge/physics, каскад machine→geometry,
парность axis_aspect, уровни контуров, ширина PML) остаются в
:mod:`plasma_fdtd3d.config`; здесь для них хранятся лишь имена-ссылки.
"""

from __future__ import annotations

import os
import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Any

SCHEMA_NAME = "config-schema.toml"
SCHEMA_DOC_NAME = "config-schema.md"


def _find_schema() -> Path:
    """Ищет docs/config-schema.toml: env, затем вверх от пакета, затем cwd."""
    override = os.environ.get("PLASMA_FDTD3D_SCHEMA")
    if override:
        return Path(override)
    start = Path(__file__).resolve()
    for parent in list(start.parents):
        candidate = parent / "docs" / SCHEMA_NAME
        if candidate.is_file():
            return candidate
    candidate = Path.cwd() / "docs" / SCHEMA_NAME
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f"Не найдена схема конфигурации {SCHEMA_NAME}; ожидалась в <repo>/docs/. "
        "Задайте путь через переменную окружения PLASMA_FDTD3D_SCHEMA."
    )


@lru_cache(maxsize=1)
def load_schema() -> dict[str, Any]:
    """Читает и кэширует схему из TOML."""
    path = _find_schema()
    with path.open("rb") as handle:
        return tomllib.load(handle)


def schema_path() -> Path:
    """Путь к загруженной схеме."""
    return _find_schema()


def docs_path() -> Path:
    """Путь к генерируемому справочнику (docs/config-schema.md)."""
    return schema_path().with_name(SCHEMA_DOC_NAME)


def groups() -> tuple[str, ...]:
    """Допустимые ключи ``[include]`` (имена папок-групп)."""
    return tuple(load_schema()["structure"]["groups"])


def run_sections() -> tuple[str, ...]:
    """Секции, которые прогонный файл задаёт поверх ``[include]``."""
    return tuple(load_schema()["structure"]["run_sections"])


def required_sections() -> tuple[str, ...]:
    """Секции, обязательные в любом собранном конфиге (без учёта режима)."""
    return tuple(load_schema()["structure"]["required"])


def modes() -> dict[str, dict[str, Any]]:
    """Правила режимов связки: ``tokamak`` и ``slab``."""
    return load_schema()["modes"]


def mode(name: str) -> dict[str, Any]:
    """Правило одного режима (``requires``/``forbids``/``message``)."""
    return modes()[name]


def enum(name: str) -> tuple[str, ...]:
    """Значения словаря из ``[enums]``."""
    return tuple(load_schema()["enums"][name])


def sections() -> dict[str, Any]:
    """Все описанные секции схемы."""
    return load_schema()["sections"]


def fields(section: str) -> tuple[dict[str, Any], ...]:
    """Записи полей секции в порядке объявления."""
    return tuple(sections().get(section, {}).get("field", ()))


def field(section: str, name: str) -> dict[str, Any] | None:
    """Описание одного ключа секции или ``None``."""
    for item in fields(section):
        if item["name"] == name:
            return item
    return None


# ---------------------------------------------------------------------------
# Рендер справочника
# ---------------------------------------------------------------------------


def _format_value(value: Any) -> str:
    """Значение по умолчанию в виде TOML-подобной строки."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, float):
        text = repr(value)
        return text.replace("e+", "e").replace("e-0", "e-")
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_format_value(item) for item in value) + "]"
    return str(value)


def _field_note(item: dict[str, Any]) -> str:
    """Дополнения к описанию: словарь значений и поля записи."""
    parts = [" ".join(item.get("doc", "").split())]
    ref = item.get("enum")
    if ref:
        parts.append("Допустимо: " + ", ".join(f"`{value}`" for value in enum(ref)) + ".")
    record = item.get("record")
    if record:
        keys = enum(f"{record}_keys") if f"{record}_keys" in load_schema().get("enums", {}) else ()
        if keys:
            parts.append("Поля записи: " + ", ".join(f"`{key}`" for key in keys) + ".")
    return " ".join(part for part in parts if part)


def render_markdown(schema: dict[str, Any] | None = None) -> str:
    """Собирает docs/config-schema.md из схемы (детерминированно)."""
    schema = schema or load_schema()
    sections_map = schema["sections"]
    lines: list[str] = []
    lines.append("# Справочник ключей конфигурации")
    lines.append("")
    lines.append("> Файл сгенерирован автоматически из `config-schema.toml`.")
    lines.append("> Не редактируйте его вручную — перегенерируйте командой "
                 "`uv run pfdtd-schema`.")
    lines.append("")
    lines.append("Общее устройство конфигурации, идентификаторы прогонов и просмотр "
                 "параметров описаны в [config.md](config.md).")
    lines.append("")
    lines.append("## Режимы связки")
    lines.append("")
    lines.append("Режим определяется наличием `[machine]` (или старой `[tokamak]`) "
                 "в собранном конфиге; `[geometry]` без `[machine]` невозможна.")
    lines.append("")
    lines.append("| Режим | Обязательно | Запрещено | Условие |")
    lines.append("| --- | --- | --- | --- |")
    for name, rule in schema.get("modes", {}).items():
        requires = ", ".join(f"`{s}`" for s in rule.get("requires", [])) or "—"
        forbids = ", ".join(f"`{s}`" for s in rule.get("forbids", [])) or "—"
        note = " ".join(rule.get("message", "").split())
        lines.append(f"| `{name}` | {requires} | {forbids} | {note} |")
    lines.append("")
    lines.append("## Содержание")
    lines.append("")
    for name in sections_map:
        lines.append(f"- [`[{name}]`](#{name})")
    lines.append("")
    for name, spec in sections_map.items():
        lines.append(f"## `[{name}]`")
        lines.append("")
        doc = " ".join(spec.get("doc", "").split())
        if doc:
            lines.append(doc)
            lines.append("")
        item_fields = spec.get("field", ())
        if not item_fields:
            lines.append("_Ключей нет._")
            lines.append("")
            continue
        lines.append("| Ключ | Тип | По умолчанию | Обязательный | Описание |")
        lines.append("| --- | --- | --- | --- | --- |")
        for item in item_fields:
            default = item.get("default")
            default_text = "—" if default is None else f"`{_format_value(default)}`"
            required_text = "да" if item.get("required") else "—"
            type_text = f"`{item.get('type', '')}`"
            lines.append(
                f"| `{item['name']}` | {type_text} | {default_text} | "
                f"{required_text} | {_field_note(item)} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    """Точка входа консольной команды ``pfdtd-schema``."""
    target = docs_path()
    target.write_text(render_markdown(), encoding="utf-8")
    print(f"Схема:      {schema_path()}")
    print(f"Справочник: {target}")


if __name__ == "__main__":  # pragma: no cover - ручной запуск
    main()

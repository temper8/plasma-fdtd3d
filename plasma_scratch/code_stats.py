"""Аналитика кодовой базы: объём, тесты, конфиги, документация, git.

Скрипт не зависит от пакета, GPU и внешних библиотек — только стандартная
библиотека Python. Считает строки Python по областям (``src`` / ``tests`` /
``plasma_scratch``), число ``def``/``class`` и публичных/приватных функций,
соотношение кода, комментариев и пустых строк, тест-функции по файлам,
конфиги TOML по каталогам, объём документации Markdown и краткую статистику
git. Тяжёлые каталоги (``.venv``, ``.git``, ``output``, кеши) исключаются.

Запуск из корня репозитория:

    .venv/Scripts/python.exe plasma_scratch/code_stats.py
    .venv/Scripts/python.exe plasma_scratch/code_stats.py --json

Результат — разметка Markdown (по умолчанию) или JSON в stdout. Отчёт, на
который ссылается этот скрипт, — ``reports/<дата>-codebase-stats.md``.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

# Каталоги, которые не относятся к исходникам репозитория
EXCLUDE_DIRS = {
    ".git", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", "node_modules", "output", "build", "dist",
}

# Области Python-кода: подстрока пути -> имя области
AREAS = (
    ("src/plasma_fdtd3d", "src"),
    ("tests", "tests"),
    ("plasma_scratch", "plasma_scratch"),
)

RE_DEF = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)")
RE_CLASS = re.compile(r"^\s*class\s+([A-Za-z_]\w*)")
RE_TEST = re.compile(r"^\s*def\s+(test_\w*)")

SRC_PKG = "src/plasma_fdtd3d"


def iter_files(root, suffix=None):
    """Файлы под ``root`` без исключённых каталогов (в детерминированном порядке)."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDE_DIRS)
        for name in sorted(filenames):
            if suffix and not name.endswith(suffix):
                continue
            yield Path(dirpath) / name


def read_lines(path):
    """Строки файла как текст (ошибки декодирования игнорируются)."""
    try:
        return path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []


def rel(root, path):
    return path.relative_to(root).as_posix()


def area_of(relpath):
    for prefix, name in AREAS:
        if relpath.startswith(prefix + "/"):
            return name
    return "other"


def count_python(root):
    """Python-файлы, строки и объявления по областям (src / tests / scratch)."""
    def blank_bucket():
        return {"files": 0, "lines": 0, "code": 0, "comment": 0, "blank": 0,
                "defs": 0, "public": 0, "private": 0, "classes": 0}

    areas = {}
    total = blank_bucket()
    for path in iter_files(root, ".py"):
        rp = rel(root, path)
        area = area_of(rp)
        bucket = areas.setdefault(area, blank_bucket())
        lines = read_lines(path)
        for key in (bucket, total):
            key["files"] += 1
            key["lines"] += len(lines)
        for line in lines:
            stripped = line.strip()
            if not stripped:
                kind = "blank"
            elif stripped.startswith("#"):
                kind = "comment"
            else:
                kind = "code"
            for key in (bucket, total):
                key[kind] += 1
            m = RE_DEF.match(line)
            if m:
                for key in (bucket, total):
                    key["defs"] += 1
                    key["private" if m.group(1).startswith("_") else "public"] += 1
            elif RE_CLASS.match(line):
                for key in (bucket, total):
                    key["classes"] += 1
    return {"areas": dict(sorted(areas.items())), "totals": total}


def count_src_modules(root):
    """Разбивка пакета ``src/plasma_fdtd3d`` по модулям."""
    pkg = root / SRC_PKG
    modules = []
    for path in sorted(pkg.glob("*.py")):
        lines = read_lines(path)
        modules.append({
            "module": path.name,
            "lines": len(lines),
            "defs": sum(1 for line in lines if RE_DEF.match(line)),
            "classes": sum(1 for line in lines if RE_CLASS.match(line)),
        })
    modules.sort(key=lambda m: (-m["lines"], m["module"]))
    return modules


def count_tests(root):
    """Тест-функции по файлам ``tests/*.py``."""
    files = []
    for path in sorted((root / "tests").glob("*.py")):
        cases = sum(1 for line in read_lines(path) if RE_TEST.match(line))
        files.append({"file": path.name, "tests": cases})
    files.sort(key=lambda f: (-f["tests"], f["file"]))
    return {"files": files,
            "total_tests": sum(f["tests"] for f in files),
            "test_files": len(files)}


def count_configs(root):
    """TOML-конфиги по каталогам ``configs/*``."""
    cfg_root = root / "configs"
    dirs = []
    if cfg_root.is_dir():
        for d in sorted(p for p in cfg_root.iterdir() if p.is_dir()):
            n = sum(1 for _ in iter_files(d, ".toml"))
            dirs.append({"dir": d.name, "toml": n})
    root_toml = sum(1 for _ in iter_files(cfg_root, ".toml")) if cfg_root.is_dir() else 0
    return {"dirs": dirs, "total": root_toml}


def count_docs(root):
    """Объём документации Markdown (docs и reports+TODO)."""
    def block(paths):
        files = 0
        lines = 0
        for base in paths:
            for path in iter_files(base, ".md"):
                files += 1
                lines += len(read_lines(path))
        return {"files": files, "lines": lines}
    return {
        "docs": block([root / "docs"]),
        "reports_todo": block([root / "reports", root / "TODO"]),
    }


def git_stats(root):
    """Краткая статистика git (пусто, если это не репозиторий)."""
    def git(*args):
        try:
            out = subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True,
                encoding="utf-8", errors="ignore")
        except (OSError, ValueError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    if git("rev-parse", "--is-inside-work-tree") != "true":
        return {}
    authors = []
    shortlog = git("shortlog", "-sne", "HEAD")
    if shortlog:
        for line in shortlog.splitlines():
            authors.append(line.strip())
    return {
        "head": git("rev-parse", "--short", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "commits": int(git("rev-list", "--count", "HEAD") or 0),
        "branches_local": len([b for b in (git("branch") or "").splitlines() if b.strip()]),
        "branches_remote": len([b for b in (git("branch", "-r") or "").splitlines() if b.strip()]),
        "tags": len([t for t in (git("tag") or "").splitlines() if t.strip()]),
        "authors": authors,
    }


def collect(root):
    return {
        "root": str(root),
        "python": count_python(root),
        "src_modules": count_src_modules(root),
        "tests": count_tests(root),
        "configs": count_configs(root),
        "docs": count_docs(root),
        "git": git_stats(root),
    }


def render_markdown(data):
    """Человекочитаемый Markdown-вывод (то, что попадает в отчёт)."""
    out = []
    py = data["python"]
    out.append("## Объём кода")
    out.append("")
    out.append("| Область | Файлов | Строк | Код | Комм. | Пуст. | class | def |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for area, b in py["areas"].items():
        out.append(f"| {area} | {b['files']} | {b['lines']} | {b['code']} | "
                   f"{b['comment']} | {b['blank']} | {b['classes']} | {b['defs']} |")
    t = py["totals"]
    out.append(f"| **Python всего** | **{t['files']}** | **{t['lines']}** | "
               f"**{t['code']}** | **{t['comment']}** | **{t['blank']}** | "
               f"**{t['classes']}** | **{t['defs']}** |")
    out.append("")
    src = py["areas"].get("src", {})
    if src:
        out.append(f"В `src`: функций {src['defs']} "
                   f"(публичных {src['public']} / приватных {src['private']}), "
                   f"классов {src['classes']}.")
        out.append("")
    out.append("## Модули `src/plasma_fdtd3d`")
    out.append("")
    out.append("| Модуль | Строк | def | class |")
    out.append("|---|---:|---:|---:|")
    for m in data["src_modules"]:
        out.append(f"| {m['module']} | {m['lines']} | {m['defs']} | {m['classes']} |")
    out.append("")
    tests = data["tests"]
    out.append("## Тесты")
    out.append("")
    out.append(f"{tests['test_files']} файлов, **{tests['total_tests']} тест-функций**.")
    out.append("")
    out.append("| Файл | тестов |")
    out.append("|---|---:|")
    for f in tests["files"]:
        out.append(f"| {f['file']} | {f['tests']} |")
    out.append("")
    cfg = data["configs"]
    out.append("## Конфиги")
    out.append("")
    out.append(f"Всего TOML в `configs/`: **{cfg['total']}**.")
    out.append("")
    out.append("| Каталог | TOML |")
    out.append("|---|---:|")
    for d in cfg["dirs"]:
        out.append(f"| {d['dir']} | {d['toml']} |")
    out.append("")
    docs = data["docs"]
    out.append("## Документация")
    out.append("")
    out.append(f"- `docs/`: {docs['docs']['files']} md, {docs['docs']['lines']} строк")
    out.append(f"- `reports/` + `TODO/`: {docs['reports_todo']['files']} md, "
               f"{docs['reports_todo']['lines']} строк")
    out.append("")
    g = data["git"]
    if g:
        out.append("## Git")
        out.append("")
        out.append(f"- HEAD: `{g['head']}`"
                   f"{' (грязное дерево)' if g['dirty'] else ' (чисто)'}")
        out.append(f"- коммитов: {g['commits']}; веток: {g['branches_local']} "
                   f"локальных / {g['branches_remote']} удалённых; тегов: {g['tags']}")
        out.append("- авторы:")
        for a in g["authors"]:
            out.append(f"  - {a}")
        out.append("")
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="code_stats",
        description="Аналитика кодовой базы репозитория (stdlib, без GPU)")
    parser.add_argument("--root", default=None,
                        help="корень репозитория (по умолчанию — на уровень выше скрипта)")
    parser.add_argument("--json", action="store_true",
                        help="вывести JSON вместо Markdown")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parent.parent
    data = collect(root)

    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(render_markdown(data))
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass
    raise SystemExit(main())

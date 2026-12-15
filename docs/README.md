# Документация plasma_fdtd3d

Описание устройства кода прототипа 3D FDTD-решателя для X-моды в замагниченной
плазме. Общее описание проекта, установка и запуск — в корневом
[`README.md`](../README.md).

## Содержание

- [Архитектура](architecture.md) — структура пакета, поток данных, соглашения.
- [Модули](modules.md) — назначение и API каждого модуля.
- [Конфигурация](config.md) — устройство TOML-конфигов: связки, группы `[include]`,
  режимы, просмотр параметров.
- [Справочник ключей](config-schema.md) — таблицы всех секций и ключей (типы,
  значения по умолчанию). Генерируется из [`config-schema.toml`](config-schema.toml).
- [Система координат](coordinates.md) — машинные (`R`, `Z`, `φ`) и боксовые
  (`x`, `y`, `z`) координаты, привязка бокса и перевод профилей `ne`/`B`.
- [Численная схема](numerics.md) — сетка Йи, ядра, коэффициенты, PML, источник.
- [Производительность](performance.md) — измерения, трафик памяти, масштабирование на реальные токамаки.
- [Физическая верификация](physics.md) — что проверено сравнением с холодной
  плазмой: отсечки и резонанс, точка поворота, закон Снелла для наклонного
  пучка, период полос стоячей волны, WKB-туннелирование.
- [Словарь терминов](glossary.md) — единые определения: физика плазмы,
  туннелирование и измерения, численная схема, данные и инфраструктура.
- [Словарь перевода](glossary-translation.md) — английские термины, которые не
  переводятся один-в-один: принятый русский вариант, отвергнутые и почему.
- [История](history/README.md) — закрытые вехи: инженерный каркас,
  производительность CUDA-бэкенда, раскладка потоков, закрытые ветки,
  устойчивость схемы E-J, наклон пучка, фон утечки X-моды и настройка
  поглотителя.
- [Сравнение с IPF-FD3D](capabilities-comparison.md) — сопоставление расчётных
  возможностей C-кода IPF-FD3D и этого решателя: матрица возможностей, разбор
  по категориям, пробелы под синтетическую рефлектометрию.

## Быстрая навигация по коду

| Файл | Назначение |
| --- | --- |
| [`src/plasma_fdtd3d/__main__.py`](../src/plasma_fdtd3d/__main__.py) | точка входа `pfdtd [config]` |
| [`src/plasma_fdtd3d/config.py`](../src/plasma_fdtd3d/config.py) | загрузка TOML и CLI |
| [`src/plasma_fdtd3d/config_schema.py`](../src/plasma_fdtd3d/config_schema.py) | схема конфига и генератор `pfdtd-schema` |
| [`src/plasma_fdtd3d/log.py`](../src/plasma_fdtd3d/log.py) | настройка логирования |
| [`src/plasma_fdtd3d/kernels.py`](../src/plasma_fdtd3d/kernels.py) | ядра Numba CUDA MLIR |
| [`src/plasma_fdtd3d/plasma.py`](../src/plasma_fdtd3d/plasma.py) | профили и безразмерные коэффициенты (CPU, FP64) |
| [`src/plasma_fdtd3d/simulation.py`](../src/plasma_fdtd3d/simulation.py) | аллокация на GPU и временной цикл |
| [`src/plasma_fdtd3d/output.py`](../src/plasma_fdtd3d/output.py) | сохранение результатов |
| [`src/plasma_fdtd3d/visualization.py`](../src/plasma_fdtd3d/visualization.py) | анимация и графики |
| [`src/plasma_fdtd3d/configviz.py`](../src/plasma_fdtd3d/configviz.py) | просмотр параметров (`pfdtd-viz`) |
| [`src/plasma_fdtd3d/live.py`](../src/plasma_fdtd3d/live.py) | расчёт в реальном времени (`pfdtd-live`) |

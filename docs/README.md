# Документация plasma_fdtd3d

Описание устройства кода прототипа 3D FDTD-решателя для X-моды в замагниченной
плазме. Общее описание проекта, установка и запуск — в корневом
[`README.md`](../README.md).

## Содержание

- [Архитектура](architecture.md) — структура пакета, поток данных, соглашения.
- [Модули](modules.md) — назначение и API каждого модуля.
- [Конфигурация](config.md) — справочник всех ключей TOML.
- [Численная схема](numerics.md) — сетка Йи, ядра, коэффициенты, PML, источник.
- [Производительность](performance.md) — измерения, трафик памяти, масштабирование на реальные токамаки.
- [Физическая верификация](physics.md) — что проверено сравнением с холодной
  плазмой: отсечки и резонанс, точка поворота, закон Снелла для наклонного
  пучка, период полос стоячей волны, WKB-туннелирование.
- [История](history/README.md) — закрытые вехи: инженерный каркас,
  производительность CUDA-бэкенда, раскладка потоков, закрытые ветки,
  устойчивость схемы E-J, наклон пучка, пол утечки X-моды и настройка
  поглотителя.

## Быстрая навигация по коду

| Файл | Назначение |
| --- | --- |
| [`plasma_fdtd3d/__main__.py`](../plasma_fdtd3d/__main__.py) | точка входа `python -m plasma_fdtd3d [config]` |
| [`plasma_fdtd3d/config.py`](../plasma_fdtd3d/config.py) | загрузка TOML и CLI |
| [`plasma_fdtd3d/log.py`](../plasma_fdtd3d/log.py) | настройка логирования |
| [`plasma_fdtd3d/kernels.py`](../plasma_fdtd3d/kernels.py) | ядра Numba CUDA MLIR |
| [`plasma_fdtd3d/plasma.py`](../plasma_fdtd3d/plasma.py) | профили и безразмерные коэффициенты (CPU, FP64) |
| [`plasma_fdtd3d/simulation.py`](../plasma_fdtd3d/simulation.py) | аллокация на GPU и временной цикл |
| [`plasma_fdtd3d/output.py`](../plasma_fdtd3d/output.py) | сохранение результатов |
| [`plasma_fdtd3d/visualization.py`](../plasma_fdtd3d/visualization.py) | анимация и графики |

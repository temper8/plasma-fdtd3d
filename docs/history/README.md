# История — закрытые вехи

Завершённые вехи проекта: что было сделано, каким механизмом, с какими
измерениями. Здесь лежит только **закрытое**; актуальные открытые задачи — в
[`../../TODO/README.md`](../../TODO/README.md).

- Общее описание проекта — корневой [`README.md`](../../README.md).
- Текущее устройство кода — [`../README.md`](../README.md).

## Содержание

| Дата | Веха | Файл |
| --- | --- | --- |
| 2026-12-02 | Начало проекта — первый коммит `f8febc7` (Initial commit) | — |
| 2026-12-02 | Инженерный каркас: TOML-конфиг, CLI, модульный пакет, вывод полей и анимации, логирование, `configviz`, smoke-тесты | [engineering-skeleton.md](engineering-skeleton.md) |
| 2026-12-02 | Регресс производительности `numba-cuda` → `numba-cuda-mlir` — принят как цена перехода | [cuda-performance.md](cuda-performance.md) |
| 2026-12-02 | Устойчивость схемы E-J: найдено и исправлено | [ej-stability.md](ej-stability.md) |
| 2026-12-03 | Раскладка потоков в CUDA-ядрах — ускорение ×1.4…×5 | [cuda-performance.md](cuda-performance.md) |
| 2026-12-03 | Выбор GPU, флаг `--gpu` | [cuda-performance.md](cuda-performance.md) |
| 2026-12-03 | Ветка `migration-to-cupy-cuda-c` закрыта как измерительная | [cupy-cuda-c-branch.md](cupy-cuda-c-branch.md) |
| 2026-12-03 | Входной угол наклона пучка | [beam-angle.md](beam-angle.md) |
| 2026-12-06 | Природа фона в запрещённой зоне X-моды: переходный процесс + ошибка округления `float32` | [leak-floor-mechanism.md](leak-floor-mechanism.md) |
| 2026-12-06 | Настройка квадратичного поглотителя: −69 и −90 дБ | [absorber-tuning.md](absorber-tuning.md) |
| 2026-12-07 | Раскладка конфигов, вариант B: файлы-группы и `[include]` | [config-layout-B.md](config-layout-B.md) |
| 2026-12-08 | Вьювер `pfdtd-live`: физика в отдельном потоке | [live-threading.md](live-threading.md) |
| 2026-12-13 | Метрики вьювера в `output/live.log` | [live-metrics.md](live-metrics.md) |

Детальный разбор кодогенерации `numba-cuda-mlir` — в [mlir-perf.md](mlir-perf.md).

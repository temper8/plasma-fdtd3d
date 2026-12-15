# История — закрытые вехи

Завершённые вехи проекта: что было сделано, каким механизмом, с какими
измерениями. Здесь лежит только **закрытое**; актуальные открытые задачи — в
[`../../TODO/README.md`](../../TODO/README.md).

- Общее описание проекта — корневой [`README.md`](../../README.md).
- Текущее устройство кода — [`../README.md`](../README.md).

## Содержание

| Веха | Файл |
| --- | --- |
| Инженерный каркас: TOML-конфиг, CLI, модульный пакет, вывод полей и анимации, логирование, `configviz`, smoke-тесты | [engineering-skeleton.md](engineering-skeleton.md) |
| Регресс производительности `numba-cuda` → `numba-cuda-mlir` (2026-12-02) — принят как цена перехода | [cuda-performance.md](cuda-performance.md) |
| Раскладка потоков в CUDA-ядрах (2026-12-03) — ускорение ×1.4…×5 | [cuda-performance.md](cuda-performance.md) |
| Выбор GPU, флаг `--gpu` (2026-12-03) | [cuda-performance.md](cuda-performance.md) |
| Ветка `migration-to-cupy-cuda-c` закрыта как измерительная (2026-12-03) | [cupy-cuda-c-branch.md](cupy-cuda-c-branch.md) |
| Устойчивость схемы E-J: найдено и исправлено (2026-12-02) | [ej-stability.md](ej-stability.md) |
| Входной угол наклона пучка (2026-12-03) | [beam-angle.md](beam-angle.md) |
| Природа фона в запрещённой зоне X-моды: переходный процесс + ошибка округления `float32` (2026-12-06) | [leak-floor-mechanism.md](leak-floor-mechanism.md) |
| Настройка квадратичного поглотителя: −69 и −90 дБ (2026-12-06) | [absorber-tuning.md](absorber-tuning.md) |
| Раскладка конфигов, вариант B: файлы-группы и `[include]` (2026-12-07) | [config-layout-B.md](config-layout-B.md) |
| Вьювер `pfdtd-live`: физика в отдельном потоке (2026-12-08) | [live-threading.md](live-threading.md) |
| Метрики вьювера в `output/live.log` (2026-12-13) | [live-metrics.md](live-metrics.md) |

Детальный разбор кодогенерации `numba-cuda-mlir` — в [mlir-perf.md](mlir-perf.md).

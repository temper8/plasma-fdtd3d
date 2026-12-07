# Changelog

Формат — [Keep a Changelog](https://keepachangelog.com/ru/1.1.0/), версии —
[Semantic Versioning](https://semver.org/lang/ru/). Релизная версия хранится в
`pyproject.toml` (и в `uv.lock`); релиз оформляется отдельным коммитом
`release: ...` с аннотированным тегом `vX.Y.Z`.

## [Unreleased]

### Добавлено

- Связка `trt_2d` (ТРТ): группы, `machine/`, `geometry/{outboard,inboard}` и два
  прогона O-моды (`Ez`) на сетке 2400×1600 при частоте зондирования 100 ГГц и
  `B0 = 8 Тл` (бокс 36.0 × 24.0 см, O-отсечка `1.24e20 м⁻³` внутри на `x ≈ 31.4 см`);
  заглушка `trt_3d/machine/default.toml`.
  Опорные параметры установки: `R0 = 2.15`, `a = 0.57`, `B0 = 8`, `kappa = 1.8`,
  `delta = 0.4`. Профиль `ne` пока линейная аппроксимация края; реальная
  таблица `ne(rho)` — следующий шаг (этап B).

## [0.2.0] - 2026-12-07

### Добавлено

- Раскладка конфигов по связкам `configs/<setup>/`: маленькие файлы-группы
  (`grid/`, `physics/`, `source/`, `absorber/`, `time/`, `output/`,
  `visualization/`, `compute/`, `logging/`) и тонкие прогоны в `runs/`, которые
  собираются секцией `[include]` (вариант B). Связки: `box_2d`, `box_3d`,
  `t15md_2d`/`t15md_3d`, `globus_m2_2d`/`globus_m2_3d`, `ft2_2d`/`ft2_3d`.
- Адресация прогонов `<setup>/<имя>` (папку `runs/` в адресе опускают);
  одиночное имя ищется по всем `configs/*/runs/`.
- Секция `[geometry]` — привязка бокса к установке: `R_start`, `Z_start`,
  `radial_sign` (±1) и заглушки `poloidal_tilt_deg`/`toroidal_angle_deg`.
  `resolve_physics()` переносит якорь поля в начало бокса:
  `R = R_start + radial_sign·x`, `B(R) = B0·R0/R`.
- Группа `machine/` внутри связки — секция `[machine]` с `R0`, `a`, `B0`,
  `kappa`, `delta`.
- `pfdtd-viz`: вкладки «Профили», «Схемы», «Геометрия», «Разряд» (заглушка),
  «Конфиг»; двухуровневый выбор (связка → прогон); вкладка геометрии с сечением
  по Миллеру, рамкой бокса и звездой источника.
- Документация `docs/coordinates.md` — системы координат, привязка бокса, знак
  `radial_sign`.

### Изменено

- CLI: первый позиционный аргумент (конфиг) обязателен, автозагрузки нет.
- Плоские конфиги `configs/*.toml` заменены связками — ломающее изменение
  адресации прогонов.

## [0.1.0] - 2026-12-07

Исходный прототип: 3D FDTD X-моды (CuPy + Numba CUDA MLIR), единое ядро
`update_EJ_kernel`, мягкий источник наклонного гауссова пучка, квадратичный
поглощающий слой, сохранение результатов, визуализация и живой просмотр.

[Unreleased]: https://github.com/temper8/plasma-fdtd3d/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/temper8/plasma-fdtd3d/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/temper8/plasma-fdtd3d/releases/tag/v0.1.0

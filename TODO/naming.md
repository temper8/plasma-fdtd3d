# Имя проекта: подбор сокращённого названия (открыто 2026-12-08)

Проект нигде не «брендирован»: пакет и CLI названы описательно и длинно
(`plasma_fdtd3d`, `pfdtd`), а для README, докладов и возможной публикации нужно
короткое имя/аббревиатура. Ниже — требования, разведка кандидатов и их
компромиссы. Ничего не решено и не внедрено.

## Зачем

- Короткое запоминающееся имя вместо описательного `plasma_fdtd3d` в заголовке
  `README.md`, `description` в `pyproject.toml` и упоминаниях в `docs/`.
- Имя должно отражать суть решателя: полноволновой FDTD, O- и X-мода,
  рефлектометрия, холодная замагниченная плазма, токамак, GPU/CUDA.

## Текущее именование (факты)

- `pyproject.toml`: name `plasma-fdtd3d`, description «3D FDTD simulation of
  X-mode reflectometry in magnetized plasma (CuPy + Numba CUDA)».
- Python-пакет `plasma_fdtd3d`; entry points `pfdtd`, `pfdtd-viz`, `pfdtd-live`.
- Заголовок корневого `README.md` — `plasma_fdtd3d`.
- Явного акронима/бренда в репозитории нет.

## Требования к имени

- ASCII; читается и произносится.
- По возможности покрывает: Full-wave, O/X-mode, FDTD/Time-domain,
  Tokamak/Reflectometry.
- Без коллизий с известными научными кодами и пакетами (PyPI/GitHub).
- Применимо и как «кодовое имя» проекта, и потенциально как имя пакета/CLI.

## Кандидаты

### Основные

- **FOX3D** = **F**ull-wave, **O**- and **X**-mode **3D**. Рекомендуется:
  коротко, точно, известных коллизий не найдено (проверить занятость `fox3d`
  перед публикацией). Минус — не содержит «tokamak».
- **TWIST3D** = **T**okamak **W**ave **I**nteraction **S**imulation, **T**ime-domain
  + **3D**. Плюсы: танец, есть `Tokamak` (которого нет у FOX3D), `3D` роднит с
  FOX3D, физическая коннотация винтового поля. Минус: не называет `O/X-моду` и
  `рефлектометрию`. Коллизия: имя `TWIST` встречается (Twisted `twistd`), для
  научного кода терпимо — проверить `twist3d` перед публикацией.
- **FOXTROT** = **F**ull-wave, **O**- and **X**-mode **T**okamak **R**eflectometry
  **O**f **T**ime-domain. Плюсы: танец, «лиса» (`FOX` целиком), `T` = Tokamak.
  Минус: хвост «Of Time-domain» грамматически шершавый.

### Животные-акронимы

- **FROG** = Full-wave Reflectometry Of Gyrotropic plasma. Коллизия: известный
  акроним *Frequency-Resolved Optical Gating* (ультрабыстрая оптика).
- **ORCA** = O-mode Reflectometry in Cold Anisotropic plasma. Коллизии: пакет
  квантовой химии ORCA, нейтринный эксперимент ORCA.
- **CROW** = Cold-plasma Reflectometry Of Waves. Заметных коллизий не найдено.
- **NEWT** = Numerical Electromagnetic Wave Time-domain. Коллизия: код выгорания
  NEWT (SCALE).
- **WASP** = Wave Analysis Solver for Plasma. Коллизия: обзор экзопланет
  SuperWASP и др.
- **RAVEN** = Reflectometry Analysis of Vector Electromagnetic fields,
  Numerical. Расшифровка натянута; коллизия: фреймворк RAVEN (INL).

### Животные с `T` = Tokamak

- **TOAD** = **T**okamak **O**-mode **A**nalysis & **D**iagnostics. Коллизия:
  инструмент Oracle Toad.
- **TERN** = **T**okamak **E**lectromagnetic **R**eflectometry, **N**umerical.
- **TAPIR** = **T**okamak **A**nalysis of **P**lasma **I**nteraction &
  **R**eflectometry.

### Танцы

- **TANGO** = **T**okamak **A**nalysis, **N**umerical, **G**yrotropic, **O**-mode.
- **SWING** = **S**olver for **W**aves **I**n **N**umerical **G**yrotropic plasma.
- **TWIST** = **T**okamak **W**ave **I**nteraction **S**imulation, **T**ime-domain
  (с суффиксом `3D` — см. «Основные»).
- **CONGA** = **C**old-plasma **O**-mode **N**umerical **G**yrotropic **A**nalysis.
- **PASO** (от пасодобля) = **P**lasma **A**nalysis **S**olver, **O**-mode.

### Отведено

- **WALTZ**, **SALSA**, **SAMBA**, **RUMBA**, **MAMBO**, **BACHATA**,
  **KIZOMBA**, **JIVE**, **MAZURKA** — буквы (`Z`, `U`, `B`, `H`, `J`) не
  собираются из понятий кода.

## Объём внедрения (варианты)

- **(a)** только заголовок `README.md` + `description` в `pyproject.toml`
  (косметика, ничего не ломается).
- **(б)** плюс бренд-упоминания в `docs/`.
- **(в)** полное переименование пакета `plasma_fdtd3d` и CLI `pfdtd*` —
  **ломающее**: импорты, entry points, `viz.bat`/`live.bat`, тесты, `uv.lock`;
  только отдельным явным решением.

## Открытые вопросы

- [ ] Выбрать имя (предпочтения: **FOX3D**; с токамаком в имени — **TWIST3D** или **FOXTROT**).
- [ ] Выбрать глубину внедрения (a / б / в).
- [ ] Если (в): сохранять ли CLI-алиасы `pfdtd*` для обратной совместимости.
- [ ] Проверить занятость выбранного имени в PyPI и на GitHub перед публикацией.

## Связано с

- [`../README.md`](../README.md) — заголовок и описание проекта.
- [`../pyproject.toml`](../pyproject.toml) — `name` / `description` / entry points.
- [`../docs/config.md`](../docs/config.md) — упоминания имени/CLI в документации.

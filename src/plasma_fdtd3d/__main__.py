"""Точка входа: ``python -m plasma_fdtd3d [config]``."""

import logging
import os

from . import output, visualization
from .config import load_config, meta, parse_args, resolve_config_path
from .log import LOG_FORMAT, setup_logging
from .plasma import prepare
from .simulation import run

logger = logging.getLogger("plasma_fdtd3d")


def main(argv=None):
    args = parse_args(argv)

    try:
        cfg = load_config(args.config)
    except FileNotFoundError as exc:
        logging.basicConfig(level=logging.ERROR, format=LOG_FORMAT)
        logger.error("%s", exc)
        raise SystemExit(1)

    out_cfg = cfg["output"]
    # Переопределение устройства из CLI имеет приоритет над конфигом
    if args.gpu is not None:
        cfg.setdefault("compute", {})["device"] = args.gpu

    # Папка запуска создаётся до расчёта, чтобы туда легли лог и копия конфига
    run_dir = output.make_run_dir(out_cfg["dir"])

    log_cfg = cfg.get("logging", {})
    log_file = os.path.join(run_dir, "run.log") if log_cfg.get("file", True) else None
    setup_logging(level=log_cfg.get("level", "INFO"), log_file=log_file)

    logger.info("Конфигурация: %s", resolve_config_path(args.config))
    output.copy_config(resolve_config_path(args.config), run_dir)
    logger.info("Папка результатов: %s", run_dir)

    # Имя и заголовок расчёта из [meta] идут в лог; подробное описание — нет:
    # оно документация к конфигу и целиком лежит в копии config.toml прогона
    run_meta = meta(cfg)
    if run_meta["name"]:
        logger.info("Расчёт: %s", run_meta["name"])
    if run_meta["title"]:
        logger.info("Описание: %s", run_meta["title"])

    params = prepare(cfg)
    n_cells = params.Nx * params.Ny * params.Nz
    logger.info("Сетка: %dx%dx%d = %.2f млн ячеек",
                params.Nx, params.Ny, params.Nz, n_cells / 1e6)
    logger.info("dx = %.3f мм, dt = %.3f фс, шагов: %d",
                params.dx * 1e3, params.dt * 1e15, params.n_steps)
    logger.debug("Оценка VRAM: ~%.0f МБ", n_cells * 14 * 4 / 1e6)

    result = run(params, cfg)
    logger.info("Время расчета: %.2f с | Производительность: %.1f млн ячеек/с",
                result.elapsed, result.mcells_per_sec)

    ne_slice = params.ne[:, :, params.Nz // 2]

    # --- Сохранение полей и кадров ---
    components = out_cfg.get("save_fields", [])
    save_frames = out_cfg.get("save_frames", True)
    if components or save_frames:
        fields_meta = dict(
            Nx=params.Nx, Ny=params.Ny, Nz=params.Nz,
            dx=params.dx, dt=params.dt, S=params.S,
            freq=params.freq, omega0=params.omega0,
            src_x=params.src_x, n_steps=params.n_steps,
        )
        path = output.save_fields(
            run_dir, result.fields,
            result.frames if save_frames else None,
            fields_meta, components,
        )
        logger.info("Поля сохранены: %s", path)

    # --- Анимация и финальный график: по файлу на каждую компоненту ---
    save_animation = out_cfg.get("save_animation", True)
    show_plot = out_cfg.get("show_plot", False)
    for component in result.plot_components:
        frames = result.frames.get(component)
        if save_animation and frames is not None and len(frames):
            mp4 = visualization.save_animation(
                run_dir, frames, ne_slice, params,
                cfg["visualization"], run_meta, out_cfg["frame_every"], out_cfg["fps"],
                component=component,
            )
            logger.info("Анимация %s сохранена: %s", component, mp4)

        field_slice = result.fields[component][:, :, params.Nz // 2]
        png = visualization.plot_final(
            field_slice, ne_slice, params, cfg["visualization"], run_meta,
            show=show_plot,
            save_path=f"{run_dir}/final_{component.lower()}.png",
            component=component,
        )
        logger.info("Финальный кадр %s: %s", component, png)


if __name__ == "__main__":
    main()

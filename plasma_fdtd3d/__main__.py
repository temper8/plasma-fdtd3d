"""Точка входа: ``python -m plasma_fdtd3d [config]``."""

from . import output, visualization
from .config import load_config, parse_args, resolve_config_path
from .plasma import prepare
from .simulation import run


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config)
    params = prepare(cfg)

    n_cells = params.Nx * params.Ny * params.Nz
    print(f"Сетка: {params.Nx}x{params.Ny}x{params.Nz} = {n_cells / 1e6:.2f} млн ячеек")
    print(f"dx = {params.dx * 1e3:.3f} мм, dt = {params.dt * 1e15:.3f} фс")

    result = run(params, cfg)
    print(f"Время расчета: {result.elapsed:.2f} с | "
          f"Производительность: {result.mcells_per_sec:.1f} млн ячеек/с")

    out_cfg = cfg["output"]
    run_dir = output.make_run_dir(out_cfg["dir"])
    output.copy_config(resolve_config_path(args.config), run_dir)

    ne_slice = params.ne[:, :, params.Nz // 2]
    ey_slice = result.fields["Ey"][:, :, params.Nz // 2]

    # --- Сохранение полей и кадров ---
    components = out_cfg.get("save_fields", [])
    save_frames = out_cfg.get("save_frames", True)
    if components or save_frames:
        meta = dict(
            Nx=params.Nx, Ny=params.Ny, Nz=params.Nz,
            dx=params.dx, dt=params.dt, S=params.S,
            freq=params.freq, omega0=params.omega0,
            src_x=params.src_x, n_steps=params.n_steps,
        )
        path = output.save_fields(
            run_dir, result.fields,
            result.frames if save_frames else None,
            meta, components,
        )
        print(f"Поля сохранены: {path}")

    # --- Анимация ---
    if out_cfg.get("save_animation", True) and result.frames is not None and len(result.frames):
        mp4 = visualization.save_animation(
            run_dir, result.frames, ne_slice, params,
            cfg["visualization"], out_cfg["frame_every"], out_cfg["fps"],
        )
        print(f"Анимация сохранена: {mp4}")

    # --- Финальный график ---
    png = visualization.plot_final(
        ey_slice, ne_slice, params, cfg["visualization"],
        show=out_cfg.get("show_plot", False),
        save_path=f"{run_dir}/final_ey.png",
    )
    print(f"Финальный кадр: {png}")


if __name__ == "__main__":
    main()

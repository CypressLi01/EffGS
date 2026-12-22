import argparse
import math
from pathlib import Path

from presets import EFFGS_INDOOR, EFFGS_OUTDOOR, effgs_profile


def parse_args(argv=None):
    common = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    common.add_argument("-s", "--source_path", help="COLMAP root or Mill-19 scene directory")
    common.add_argument(
        "--scene", type=str.lower, help="Scene preset key, inferred from directory by default"
    )
    common.add_argument("--preset", choices=["base", "big", "city"])
    partial, _ = common.parse_known_args(argv)
    root = Path(partial.source_path or ".").expanduser().resolve()
    scene = partial.scene or root.name.lower()
    preset = partial.preset or ("city" if scene in ("building", "rubble") else "base")
    p = argparse.ArgumentParser(
        parents=[common],
        description="EffGS training",
        allow_abbrev=False,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("-m", "--model_path", help="Empty output directory")
    p.add_argument("-i", "--images", help="Image subdirectory")
    p.add_argument(
        "-r",
        "--resolution",
        choices=["auto", "1", "2", "4", "8"],
        default="auto",
        help="Downsample factor. Auto follows the scene input policy.",
    )
    p.add_argument(
        "--dry-run", action="store_true", help="Print resolved options and exit without GPU access"
    )
    p.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate saved PLY files on test views after training",
    )
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--debug", action="store_true", help="Enable rasterizer diagnostics")
    p.add_argument(
        "--iterations",
        default="auto",
        help="auto for training-only convergence, or fixed end step N >= 2",
    )
    a = p.add_argument_group("Automatic stopping")
    for key, default, desc in [
        ("auto_start", 30000, "First probe step"),
        ("max_iter", 0, "Safety cap for auto only, 0 disables"),
        ("check_every", 500, "Steps between probes"),
        ("window", 4, "Probes required within one pruning phase"),
        ("probe_views", 16, "Fixed training views per probe"),
        ("slope_db_per_k", 0.04, "Maximum absolute trend in dB/1k"),
        ("range_db", 0.08, "Maximum PSNR spread in dB"),
    ]:
        a.add_argument(
            "--effgs_" + key,
            "--" + key,
            dest="effgs_" + key,
            type=type(default),
            default=default,
            help=desc,
        )
    a.add_argument(
        "--effgs_no_save_control",
        "--no-save-control",
        action="store_false",
        dest="effgs_save_control",
        help="Skip the first probe PLY",
    )
    g = p.add_argument_group("EffGS guidance and modulation")
    options = dict(
        effgs_lambda_freq=0.1,
        effgs_freq_scale=0.2,
        effgs_schedule_steps=30000,
        effgs_min_gamma=0.01,
        effgs_beta_lr=0.001,
    )
    options.update(
        effgs_gamma_strength=0.1,
        effgs_threshold_start=1.0,
        effgs_threshold_end=1.0,
        effgs_reset_interval=1000,
    )
    for key, value in options.items():
        g.add_argument(
            "--" + key,
            default=value,
            type=type(value),
            help="See README.md",
        )
    g = p.add_argument_group("Shared optimization and density control")
    for key, default in dict(
        sh_degree=3,
        position_lr_init=0.00016,
        position_lr_final=0.0000016,
        position_lr_max_steps=30000,
        **effgs_profile(scene, preset),
        opacity_lr=0.025,
        scaling_lr=0.005,
        rotation_lr=0.001,
        lambda_dssim=0.2,
        opacity_reset_interval=3000,
        densify_from_iter=500,
    ).items():
        g.add_argument(
            "--" + key, type=type(default), default=default, help="See README.md"
        )
    args = p.parse_args(argv)
    if args.iterations != "auto":
        try:
            args.iterations = int(args.iterations)
        except ValueError:
            p.error("--iterations must be auto or a positive integer >= 2")
        if args.iterations < 2 or args.effgs_max_iter:
            p.error("Fixed mode needs N >= 2 and no --max_iter")
    if not args.source_path:
        p.error("Provide -s DATA")
    if not scene or scene in (".", "..") or "/" in scene:
        p.error("Invalid scene key")
    args.scene = scene
    args.preset = preset
    args.native_split = (root / "train" / "sparse" / "0").is_dir() or (
        preset == "city" and not (root / "sparse" / "0").is_dir()
    )
    if args.images is None:
        factor = 4 if scene in EFFGS_OUTDOOR else 2 if scene in EFFGS_INDOOR else 1
        folder = "images_" + str(factor)
        if factor > 1 and (root / folder).is_dir() and not args.native_split:
            args.images = folder
        else:
            args.images = "images"
            if factor > 1 and args.resolution == "auto":
                args.resolution = str(factor)
    for k, v in vars(args).items():
        if type(v) in (float, int) and (not math.isfinite(v) or v < 0):
            p.error("--" + k + " must be finite and non-negative")
    for k in (
        "effgs_check_every",
        "effgs_probe_views",
        "effgs_slope_db_per_k",
        "effgs_range_db",
        "effgs_schedule_steps",
        "effgs_freq_scale",
        "position_lr_init",
        "position_lr_final",
        "position_lr_max_steps",
        "densification_interval",
        "opacity_reset_interval",
        "effgs_box_factor",
        "effgs_split_ratio",
    ):
        if getattr(args, k) <= 0:
            p.error("--" + k + " must be positive")
    if args.seed >= 2**32 or not 1 <= args.sh_degree <= 3:
        p.error("Use a uint32 seed and SH degree 1 to 3")
    if args.effgs_lambda_freq + args.lambda_dssim > 1:
        p.error("Loss weights must sum to at most 1")
    if args.effgs_freq_scale > 1 or args.effgs_error_threshold > 1 or args.effgs_min_gamma > 2:
        p.error("Scale factor / loss threshold must be <=1, effgs_min_gamma <=2")
    if args.densify_from_iter >= args.densify_until_iter:
        p.error("Expected densify_from_iter < densify_until_iter")
    if args.iterations == "auto" and (
        args.effgs_window < 3
        or args.effgs_auto_start < max(2, args.densify_until_iter)
        or (args.effgs_max_iter and args.effgs_max_iter <= args.effgs_auto_start)
    ):
        p.error(
            "Auto requires window >= 3, auto_start >= densify_until_iter and max_iter = 0 or > auto_start"
        )
    args.source_path = str(Path(args.source_path).expanduser().resolve())
    args.model_path = str(
        Path(args.model_path or "output/{}_{}_{}".format(args.scene, args.preset, args.iterations))
        .expanduser()
        .resolve()
    )
    if args.model_path == args.source_path:
        p.error("Use a separate output path")
    return args

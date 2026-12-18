"""Stream one RealityView scene using independent Pi3X timestamps and a projection cache."""

import argparse
from pathlib import Path

from driverender.cli import add_generation_options, parse_generation_args
from ..config import add_options, configuration
from ..preprocessing.pi3x import DEPTH_SIZE
from .cache import DEFAULT_ROOT
from .plan import StreamPlan


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m realityview.streaming", description=__doc__, allow_abbrev=False
    )
    add_options(parser, single_frame=True)
    add_generation_options(parser.add_argument_group("DriveRender generation"))

    group = parser.add_argument_group("streaming")
    group.add_argument(
        "--reconstruction-device",
        default="cuda:0",
        help="Pi3X device (default: cuda:0)",
    )
    group.add_argument(
        "--generation-device", default="cuda:0", help="Wan device (default: cuda:0)"
    )
    group.add_argument(
        "--projection-workers",
        type=int,
        default=6,
        help="Concurrent CPU projections (default: 6)",
    )
    group.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_ROOT,
        help=f"Projection cache (default: {DEFAULT_ROOT})",
    )
    group.add_argument(
        "--cache-only",
        action="store_true",
        help="Require a complete cache and skip reconstruction",
    )
    group.add_argument(
        "--dry-run",
        action="store_true",
        help="Show output, cache hits and window padding without loading models",
    )

    # Accept the previous single-frame command. These settings are now fixed.
    for flag in ("--single-frame", "--cache-rope", "--cuda-graph"):
        parser.add_argument(flag, action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--depth-width", type=int, choices=(DEPTH_SIZE[0],), help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--history-frames", type=int, choices=(0,), help=argparse.SUPPRESS
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parse_generation_args(parser, argv)
    if args.projection_workers < 1:
        parser.error("--projection-workers must be positive")
    scene_label = args.scene[0]
    cfg = configuration(parser, args)
    cfg["coverage_warping"] = False

    plan = StreamPlan(args, cfg, scene_label)
    plan.describe(args)
    if args.cache_only and plan.missing:
        first = next(iter(plan.missing.values()))
        parser.error(f"Incomplete --cache-only input, missing {first.path}")
    if args.dry_run:
        if plan.missing:
            print(
                f"Pi3X on {args.reconstruction_device}: independent timestamps, "
                f"{DEPTH_SIZE[0]} x {DEPTH_SIZE[1]}, RoPE2D, CUDA Graph, "
                "visible ego vehicle motion mask"
            )
        print(f"DriveRender on {args.generation_device}")
        return
    if plan.output.exists() and not args.overwrite:
        parser.error(f"Output exists: {plan.output}. Use --overwrite to replace it.")

    from .pipeline import run

    run(args, cfg, plan)


if __name__ == "__main__":
    main()

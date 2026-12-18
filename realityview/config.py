"""Shared CLI options and paths for depth, projection and inference."""

import argparse
import math
import re
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "config" / "pandaset.yaml"
COUNT = 80
DEPTH_MODEL = "pi3x"
HOLE_PRESETS = {"large": (1024, 9), "small": (64, 3)}
CASE_TYPES = {"orbit": "orbit360", "follow": "follow"}


def validate_dataset(cfg):
    if cfg.get("depth_model", DEPTH_MODEL) != DEPTH_MODEL:
        raise ValueError("RealityView uses Pi3X. Remove depth_model from the configuration.")
    dataset = cfg.get("dataset", "pandaset")
    if dataset not in ("argoverse2", "nuscenes", "pandaset"):
        raise ValueError(f"Unsupported RealityView dataset: {dataset}")
    if cfg.get("motion_source", "gmos_s") != "gmos_s":
        raise ValueError("RealityView requires GMOS-S motion masks")
    if dataset == "nuscenes":
        if (
            cfg.get("split") != "test"
            or Path(cfg["raw_root"]).name != "v1.0-test"
            or Path(cfg["processed_root"]).name != "test"
        ):
            raise ValueError(
                "RealityView requires nuScenes split test, raw_root ending in v1.0-test and processed_root ending in test"
            )


def mode(cfg):
    align = cfg.get("align_lidar", True)
    if not isinstance(align, bool):
        raise ValueError("align_lidar must be true or false")
    if align and cfg.get("lidar_method", "knn") != "knn":
        raise ValueError("Remove the obsolete lidar_method setting and use align_lidar")
    return "pi3x_knn" if align else "pi3x"


def hole_filter(cfg):
    """Return the area and opening diameter for the initial projection holes."""
    policy = cfg.get("hole_mode", "large")
    if policy not in HOLE_PRESETS:
        raise ValueError("hole_mode must be large or small")
    enabled = cfg.get("coverage_warping", True)
    if not isinstance(enabled, bool):
        raise ValueError("coverage_warping must be true or false")
    if not enabled:
        return None
    area, diameter = HOLE_PRESETS[policy]
    prefix = "small_" if policy == "small" else ""
    area = cfg.get(prefix + "min_hole_area", area)
    diameter = cfg.get(prefix + "hole_kernel_size", diameter)
    if type(area) is not int or not 1 <= area <= 832 * 480:
        raise ValueError(f"{prefix}min_hole_area must be an integer from 1 to 399360")
    if type(diameter) is not int or not 1 <= diameter <= 479 or diameter % 2 == 0:
        raise ValueError(
            f"{prefix}hole_kernel_size must be an odd integer from 1 to 479"
        )
    return area, diameter


def frame_count(cfg):
    count = cfg.get("num_frames", COUNT)
    if type(count) is not int or count < 17:
        raise ValueError("num_frames must be an integer of at least 17 for inference")
    return count


def min_confidence(cfg):
    value = cfg.get("pi3x_min_confidence", 0.1)
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("pi3x_min_confidence must be between 0 and 1")
    return float(value)


def depth_root(cfg):
    count = frame_count(cfg)
    name = "pi3x_pose_depth_conf"
    return Path(cfg["output_root"]) / (name if count == COUNT else f"{name}_{count}")


def history_limit(cfg):
    """None keeps the original bidirectional projection order."""
    temporal = cfg.get("temporal_mode", "bidirectional")
    if temporal not in ("causal", "bidirectional"):
        raise ValueError("temporal_mode must be causal or bidirectional")
    history = cfg.get("history_frames", 10)
    if history == "all":
        history = frame_count(cfg) - 1
    if type(history) is not int or history < 0:
        raise ValueError("history_frames must be a nonnegative integer or 'all'")
    return history if temporal == "causal" else None


def ground_height(cfg):
    """Road Z in the ego coordinate system, in metres."""
    default = -0.4 if cfg.get("dataset", "pandaset") == "pandaset" else 0.0
    height = cfg.get("ground_m", default)
    if type(height) not in (int, float) or not math.isfinite(height):
        raise ValueError("ground_m must be a finite number")
    return float(height)


def input_root(cfg):
    """Separate projections by trajectory, LiDAR alignment and filtering settings."""
    root = Path(cfg["output_root"])
    if cfg["trajectory"] == "follow":
        root = root / "follow"
    name = f"{mode(cfg)}_pose_gmos_s_conf{min_confidence(cfg)}"
    for key, suffix in (
        ("filter_flying_points", "_filtered"),
        ("match_exposure", "_exposure"),
        ("reduce_road_cast", "_road"),
    ):
        if not isinstance(cfg.get(key, False), bool):
            raise ValueError(f"{key} must be true or false")
        if cfg.get(key, False):
            name += suffix
    thresholds = hole_filter(cfg)
    if thresholds:
        area, diameter = thresholds
        name += f"_{cfg.get('hole_mode', 'large')}_{area}_{diameter}"
    history = history_limit(cfg)
    if history is not None:
        name += f"_causal_{cfg.get('history_frames', 10)}"
    count = frame_count(cfg)
    if count != COUNT:
        name += f"_f{count}"
    return root / name


def add_options(parser, *, allow_input_dir=False, single_frame=False):
    parser.add_argument(
        "--trajectory",
        choices=tuple(CASE_TYPES),
        help="Override the camera path in the YAML",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--num-frames", type=int, help="Input clip length (default: 80)"
    )
    inputs = parser.add_mutually_exclusive_group(required=not allow_input_dir)
    if allow_input_dir:
        inputs.add_argument(
            "--example",
            dest="input_dir",
            action="store_const",
            const=[HERE / "examples/argoverse2/161_preview"],
            help="Run the included 17-frame Argoverse 2 preview",
        )
        inputs.add_argument(
            "--input-dir",
            type=Path,
            nargs="+",
            help="Prepared scene directories, each containing frames_pc and two NPZ files",
        )
    inputs.add_argument(
        "--scene",
        nargs=1 if single_frame else "+",
        help="One scene ID (AV2 training index or log UUID)"
        if single_frame
        else "Scene IDs (AV2 indices, log UUIDs or prepared input keys)",
    )
    parser.add_argument(
        "--align-lidar",
        action=argparse.BooleanOptionalAction,
        help="Apply KNN LiDAR alignment after camera-scale calibration (default: enabled)",
    )
    if single_frame:
        parser.set_defaults(temporal_mode="causal", history_frames=0, hole_mode=None)
        return
    parser.add_argument(
        "--temporal-mode",
        choices=("causal", "bidirectional"),
        help="Choose which timestamps may supply static points for warping",
    )
    parser.add_argument(
        "--history-frames",
        type=lambda s: s if s == "all" else int(s),
        help="Maximum prior timestamps for causal warping, or 'all'",
    )
    parser.add_argument(
        "--hole-mode",
        choices=tuple(HOLE_PRESETS),
        help="Select the minimum gap size for cross-frame projection",
    )


def configuration(parser, args):
    if getattr(args, "input_dir", None):
        check_fixed_projection(parser, args)
        return {"prepared_inputs": args.input_dir}
    cfg = yaml.safe_load(args.config.read_text())
    if "prepared_inputs" in cfg:
        if not hasattr(args, "input_dir"):
            parser.error("Use prepared inputs with python -m realityview.inference")
        check_fixed_projection(parser, args)
        folders = prepared_inputs(parser, args, cfg["prepared_inputs"])
        return {"prepared_inputs": folders}
    if not args.scene:
        parser.error("Specify --scene, --input-dir or --example")
    cfg.setdefault("dataset", "pandaset")
    cfg.setdefault("align_lidar", True)
    cfg["trajectory"] = args.trajectory or cfg.get("trajectory", "orbit")
    if cfg["trajectory"] not in CASE_TYPES:
        parser.error("trajectory must be orbit or follow")
    for key in (
        "align_lidar",
        "hole_mode",
        "temporal_mode",
        "history_frames",
        "num_frames",
    ):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    try:
        args.scene = resolve_scenes(cfg, args.scene)
        ground_height(cfg)
        input_root(cfg)  # Also validates frame count, history and projection settings.
    except ValueError as exc:
        parser.error(str(exc))
    return cfg


def check_fixed_projection(parser, args):
    settings = (
        args.trajectory,
        args.num_frames,
        args.align_lidar,
        args.temporal_mode,
        args.history_frames,
        args.hole_mode,
    )
    if any(value is not None for value in settings):
        parser.error(
            "Prepared inputs have fixed projections. Use realityview.streaming with "
            "source data to change the trajectory or --max-frames to shorten a clip."
        )


def prepared_inputs(parser, args, paths):
    """Select precomputed projections without resolving dataset IDs or raw paths."""
    if not isinstance(paths, dict) or not paths or not all(
        isinstance(key, str) and isinstance(value, str) and value.strip()
        for key, value in paths.items()
    ):
        parser.error("prepared_inputs must map quoted scene IDs to directories")
    folders = []
    for scene in args.scene or paths:
        if scene not in paths:
            parser.error(f"Unknown scene {scene}. Choose from {', '.join(paths)}")
        folder = (args.config.parent / paths[scene]).resolve()
        if not folder.is_dir():
            parser.error(f"Missing scene {folder}. Check paths in {args.config}.")
        folders.append(folder)
    return folders


def resolve_scenes(cfg, scenes):
    """Normalize CLI arguments once so scene directories use canonical IDs."""
    validate_dataset(cfg)
    if cfg.get("dataset") == "argoverse2":
        from preprocess.argoverse import resolve_log_id

        scenes = [resolve_log_id(s) for s in scenes]
    if not all(valid_scene_id(cfg, s) for s in scenes):
        kind = (
            "AV2 training indices or UUIDs"
            if cfg.get("dataset") == "argoverse2"
            else "three-digit scene IDs"
        )
        raise ValueError(f"Expected {kind}")
    if len(set(scenes)) != len(scenes):
        raise ValueError("Duplicate scenes after resolving scene IDs")
    return scenes


def valid_scene_id(cfg, scene):
    if cfg.get("dataset") == "argoverse2":
        return (
            re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", scene)
            is not None
        )
    if len(scene) != 3 or not scene.isascii() or not scene.isdecimal():
        return False
    return cfg.get("dataset") != "nuscenes" or int(scene) < 150

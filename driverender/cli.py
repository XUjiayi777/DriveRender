"""Command-line inference for DriveRender shifts and RealityView trajectories."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import yaml

from .dataset import REALITYVIEW_TYPES, inspect_input, load_sample

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
DEFAULT_MODEL_CONFIG = CONFIG_DIR / "driverender.yaml"
MODELS = json.loads((CONFIG_DIR / "models.json").read_text())["models"]
CHECKPOINTS = {
    filename.lower(): (name, int(steps))
    for name, spec in MODELS.items()
    for steps, filename in spec["checkpoints"].items()
}


def add_generation_options(parser):
    """Options shared by prepared inputs and RealityView streaming."""
    parser.add_argument(
        "--model",
        "--model-size",
        type=str.lower,
        choices=tuple(MODELS),
        help="Student size (inferred from the checkpoint filename, otherwise 14b)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        required=True,
        choices=sorted({steps for _, steps in CHECKPOINTS.values()}),
        help="Required denoising step count. Must match the checkpoint.",
    )
    parser.add_argument(
        "--sampler",
        choices=("dmd", "euler"),
        help="Override the default sampler for a custom checkpoint",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Override the DriveRender checkpoint path",
    )
    parser.add_argument(
        "--wan-dir", type=Path, help="Directory with T5, tokenizer and VAE"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output root (default: outputs/driverender/<model>_<steps>step)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--attention-backend", choices=("sdpa", "fa2", "fa3", "auto"), default="sdpa"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing output files"
    )


def parse_generation_args(parser, argv):
    args = parser.parse_args(argv)
    try:
        resolve_model(args)
    except ValueError as error:
        parser.error(str(error))
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in the range [0, 2**32)")
    return args


def resolve_model(args):
    """Infer only the model size. The caller always chooses the step count."""
    size = args.model
    if args.checkpoint:
        match = CHECKPOINTS.get(args.checkpoint.name.lower())
        if match:
            checkpoint_model, checkpoint_steps = match
            if (size and size != checkpoint_model) or args.steps != checkpoint_steps:
                raise ValueError(
                    f"Model or step count conflicts with {args.checkpoint.name}"
                )
            size = checkpoint_model
        elif size is None:
            raise ValueError("Specify --model for a custom checkpoint filename")
    args.model = size or "14b"
    model = MODELS[args.model]
    filename = model["checkpoints"].get(str(args.steps))
    if not filename:
        raise ValueError(f"No {args.steps}-step checkpoint for {args.model}")
    args.sampler = args.sampler or model["sampler"]
    if args.output is None:
        args.output = Path("outputs/driverender") / f"{args.model}_{args.steps}step"
    args.checkpoint = args.checkpoint or Path("checkpoints") / filename
    args.wan_dir = (
        args.wan_dir or Path("checkpoints") / f"Wan2.1-T2V-{args.model.upper()}"
    )


def add_prepared_options(parser):
    """Shared generation options for pre-rendered inputs."""
    add_generation_options(parser.add_argument_group("DriveRender generation"))
    parser.add_argument("--data-root", type=Path, default=Path("data/waymo_shifts"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="0: full clip; 17: one-window smoke run",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate data on CPU without loading weights",
    )


def main(argv=None, *, cases=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    if cases is None:
        parser.add_argument(
            "--cases",
            type=Path,
            required=True,
            help="JSON case manifest for shifts or legacy RealityView inputs",
        )
    parser.add_argument("--scene", nargs="+", help="Optional scene IDs, e.g. 001 025")
    parser.add_argument("--config", type=Path, default=DEFAULT_MODEL_CONFIG)
    add_prepared_options(parser)
    args = parse_generation_args(parser, argv)
    if cases is None:
        cases = json.loads(args.cases.read_text())["cases"]
    if args.scene:
        missing = set(args.scene) - {str(c["scene"]) for c in cases}
        if missing:
            parser.error(f"Scenes absent from the selected manifest: {sorted(missing)}")
        cases = [c for c in cases if str(c["scene"]) in args.scene]
    run_cases(parser, args, cases, model_config=args.config)


def run_cases(parser, args, cases, *, model_config=DEFAULT_MODEL_CONFIG):
    """Validate and generate prepared cases using the DriveRender model config."""
    print(f"DriveRender {args.model.upper()} / {args.steps} step(s) / {args.sampler}")
    if args.max_frames != 0 and args.max_frames < 17:
        parser.error("--max-frames must be 0 or at least 17")
    if not cases:
        parser.error("No cases selected")
    if len({case["id"] for case in cases}) != len(cases):
        parser.error("Case IDs must be unique")
    infos = []
    for case in cases:
        case_id = case["id"]
        if not case_id or Path(case_id).name != case_id or case_id in {".", ".."}:
            raise ValueError(f"Invalid case ID: {case['id']}")
        info = inspect_input(args.data_root / case["input_dir"], args.max_frames)
        case_type = case.get("type")
        input_type = info["meta"].get("type")
        if case_type in REALITYVIEW_TYPES or input_type in REALITYVIEW_TYPES:
            if (
                case_type not in REALITYVIEW_TYPES
                or input_type not in REALITYVIEW_TYPES
            ):
                raise ValueError(f"Expected a RealityView case and input: {case_id}")
            if case_type != "realityview" and (
                input_type not in ("realityview", case_type)
                or str(info["meta"]["scene"]) != str(case["scene"])
            ):
                raise ValueError(
                    f"RealityView input does not match the case: {case_id}"
                )
            if (
                "num_frames" in case
                and info["meta"]["num_frames"] != case["num_frames"]
            ):
                raise ValueError(f"Unexpected frame count for {case_id}")
        elif not np.isclose(float(info["meta"]["shift_x"]), float(case["shift_m"])):
            raise ValueError(
                f"Input shift does not match the case manifest: {case['id']}"
            )
        infos.append(info)
        print(f"Validated {case['id']}: {info['num_frames']} frames at 480x832")
    if args.dry_run:
        print(
            f"DriveRender dry-run passed: {len(cases)} case(s). Weights and CUDA were not loaded."
        )
        return
    import imageio.v2 as imageio
    import torch

    from .loading import load_pipeline
    from .rollout import generate

    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError(
            "DriveRender inference requires a working NVIDIA CUDA GPU. See README.md."
        )
    if args.device == "cuda":
        args.device = f"cuda:{torch.cuda.current_device()}"
    torch.cuda.set_device(args.device)
    if not torch.cuda.is_bf16_supported() or "ppu" in torch.__version__.lower():
        raise RuntimeError(
            "Use NVIDIA PyTorch and a GPU supporting BF16; see README.md."
        )
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {args.checkpoint}")
    config = yaml.safe_load(model_config.read_text())
    for case in cases:
        dest = args.output / case["id"]
        if not args.overwrite and any(
            (dest / p).exists() for p in ("generated.mp4", "run.json")
        ):
            raise FileExistsError(
                f"Output exists: {dest}; use --overwrite to replace it"
            )
    pipe = load_pipeline(
        args.checkpoint,
        args.wan_dir,
        config,
        device=args.device,
        attention_backend=args.attention_backend,
        model_size=args.model,
    )
    for case, info in zip(cases, infos):
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        dest = args.output / case["id"]
        dest.mkdir(parents=True, exist_ok=True)
        video = dest / "generated.partial.mp4"
        with imageio.get_writer(
            str(video), fps=10, quality=9, macro_block_size=1
        ) as writer:
            result = generate(
                pipe,
                load_sample(info),
                info["prompt"],
                args.steps,
                args.sampler,
                args.seed,
                writer,
            )
        video.replace(dest / "generated.mp4")
        print(f"Saved {dest / 'generated.mp4'}", flush=True)
        if case.get("type") in REALITYVIEW_TYPES:
            continue
        result.update(
            project="DriveRender",
            model=f"DriveRender-{args.model.upper()}-{args.steps}step",
            case=case,
            prompt=info["prompt"],
            steps=args.steps,
            sampler=args.sampler,
            seed=args.seed,
            fps=10,
            height=480,
            width=832,
            checkpoint=str(args.checkpoint.resolve()),
            wan_dir=str(args.wan_dir.resolve()),
            config=config,
            attention_backend=args.attention_backend,
        )
        (dest / "run.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

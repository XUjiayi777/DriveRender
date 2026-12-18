"""Connect the Pi3X worker to the DriveRender generator or replay a complete cache."""

import multiprocessing as mp
from contextlib import contextmanager
from pathlib import Path
from queue import Empty
from tempfile import TemporaryDirectory

import yaml

from driverender.cli import DEFAULT_MODEL_CONFIG, load_generation_pipeline
from .. import PROMPT
from .cache import read_window


class ProjectedWindows:
    """Wait for each cache file to be published before loading it."""

    def __init__(self, plan, queue=None, worker=None):
        self.plan = plan
        self.queue, self.worker = queue, worker

    def receive(self, start):
        while True:
            try:
                return self.queue.get(timeout=1)
            except Empty:
                if self.worker.exitcode is not None:
                    raise RuntimeError(
                        f"Reconstruction exited with code {self.worker.exitcode} "
                        f"before frame {start}"
                    )

    def __call__(self, start, stop):
        window = self.plan.projections[start]
        if start in self.plan.missing and self.receive(start) != start:
            raise RuntimeError(f"Out of order cache notification at {start}")
        return read_window(window.path, start, stop, self.plan.count)


def validate_runtime(args, cfg, needs_reconstruction):
    import torch
    from driverender.loading import model_assets

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Streaming requires CUDA. Use --dry-run for the CPU schedule."
        )
    devices = [args.generation_device]
    if needs_reconstruction:
        devices.insert(0, args.reconstruction_device)
    for device in devices:
        if torch.device(device).type != "cuda":
            raise ValueError(f"Expected a CUDA device, got {device}")
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(f"{device} does not support BF16")
    config = yaml.safe_load(DEFAULT_MODEL_CONFIG.read_text())
    model_assets(
        args.wan_dir,
        vae_backend=args.vae,
        light_vae_path=args.light_vae_path,
        use_text=not config["dit"].get("disable_text_cross_attn", False),
    )
    paths = [args.checkpoint]
    if needs_reconstruction:
        paths.extend(
            (Path(cfg["vehicle"]), Path(cfg["pi3x_model"]) / "model.safetensors")
        )
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return config


@contextmanager
def window_source(args, cfg, plan):
    """Only missing windows need a worker notification before they can be read."""
    if not plan.missing:
        yield ProjectedWindows(plan)
        return

    from .reconstruction import reconstruct

    plan.folder.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    queue = ctx.Queue(maxsize=2)
    worker = ctx.Process(
        target=reconstruct,
        args=(
            cfg,
            args.scene[0],
            tuple(plan.missing.values()),
            args.reconstruction_device,
            args.projection_workers,
            queue,
        ),
    )
    try:
        worker.start()
        yield ProjectedWindows(plan, queue, worker)
        worker.join()
        if worker.exitcode:
            raise RuntimeError(f"Reconstruction failed with code {worker.exitcode}")
    finally:
        if worker.is_alive():
            worker.terminate()
            worker.join()
        queue.close()


def generate(args, config, plan, source, movie):
    import imageio.v2 as imageio
    import torch

    from driverender.rollout import generate_windows

    pipe = load_generation_pipeline(
        args, config, args.generation_device, fixed_prompt=PROMPT
    )
    with torch.inference_mode():
        context = pipe.encode_prompt(PROMPT)
    with imageio.get_writer(
        str(movie), fps=10, quality=9, macro_block_size=1
    ) as writer:
        generate_windows(
            pipe,
            plan.count,
            plan.windows,
            source,
            context,
            args.steps,
            args.sampler,
            args.seed,
            writer,
            # Live reconstruction already has its own queue and worker.
            prefetch=not plan.missing,
            point_paths=[window.path for window in plan.projections.values()],
        )


def run(args, cfg, plan):
    import torch

    config = validate_runtime(args, cfg, needs_reconstruction=bool(plan.missing))
    torch.manual_seed(args.seed)
    dest = plan.output
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Publish the video only after both the encoder and worker have succeeded.
    with TemporaryDirectory(dir=dest.parent) as tmp:
        movie = Path(tmp) / dest.name
        with window_source(args, cfg, plan) as source:
            generate(args, config, plan, source, movie)
        movie.replace(dest)
    print(f"Saved {dest}", flush=True)

"""Connect the Pi3X worker to the DriveRender generator or replay a complete cache."""

import multiprocessing as mp
from contextlib import contextmanager
from pathlib import Path
from queue import Empty
from tempfile import TemporaryDirectory
from time import monotonic

import yaml

from driverender.cli import DEFAULT_MODEL_CONFIG
from .. import PROMPT
from . import log
from .cache import read_window


class ProjectedWindows:
    """Wait for each cache file to be published before loading it."""

    def __init__(self, plan, epoch, queue=None, worker=None):
        self.plan = plan
        self.queue, self.worker = queue, worker
        self.epoch = epoch
        self.waits = []
        self.started = None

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
        requested = monotonic()
        window = self.plan.projections[start]
        if start in self.plan.missing and self.receive(start) != start:
            raise RuntimeError(f"Out of order cache notification at {start}")
        self.waits.append(monotonic() - requested)
        if self.started is None:
            self.started = requested
        log(
            self.epoch,
            f"Generate [{start},{window.stop}) waited {self.waits[-1]:.2f}s",
        )
        return read_window(window.path, start, stop, self.plan.count)

    def log_timings(self):
        if self.started is None:
            return
        runtime = monotonic() - self.started - sum(self.waits)
        log(
            self.epoch,
            f"Generation including cache reads and encoding {runtime:.2f}s, "
            f"startup wait {self.waits[0]:.2f}s, subsequent wait {sum(self.waits[1:]):.2f}s",
        )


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
        args.wan_dir, use_text=not config["dit"].get("disable_text_cross_attn", False)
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
def window_source(args, cfg, plan, epoch):
    """Only missing windows need a worker notification before they can be read."""
    if not plan.missing:
        yield ProjectedWindows(plan, epoch)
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
            epoch,
        ),
    )
    try:
        worker.start()
        yield ProjectedWindows(plan, epoch, queue, worker)
        worker.join()
        if worker.exitcode:
            raise RuntimeError(f"Reconstruction failed with code {worker.exitcode}")
    finally:
        if worker.is_alive():
            worker.terminate()
            worker.join()
        queue.close()


def generate(args, config, plan, source, movie, epoch):
    import imageio.v2 as imageio
    import torch

    from driverender.loading import load_pipeline
    from driverender.rollout import generate_windows

    pipe = load_pipeline(
        args.checkpoint,
        args.wan_dir,
        config,
        device=args.generation_device,
        attention_backend=args.attention_backend,
        model_size=args.model,
    )
    with torch.inference_mode():
        context = pipe.encode_prompt(PROMPT)
    log(epoch, f"{args.generation_device} DriveRender ready")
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
        )
    source.log_timings()


def run(args, cfg, plan):
    import torch

    config = validate_runtime(args, cfg, needs_reconstruction=bool(plan.missing))
    torch.manual_seed(args.seed)
    epoch = monotonic()
    dest = plan.output
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Publish the video only after both the encoder and worker have succeeded.
    with TemporaryDirectory(dir=dest.parent) as tmp:
        movie = Path(tmp) / dest.name
        with window_source(args, cfg, plan, epoch) as source:
            generate(args, config, plan, source, movie, epoch)
        movie.replace(dest)
    log(epoch, f"Saved {dest}")

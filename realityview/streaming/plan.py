"""Resolve the generator schedule and its on-disk projections before starting CUDA."""

from pathlib import Path
from typing import NamedTuple

from ..config import frame_count
from .cache import cache_folder, filename


class Projection(NamedTuple):
    """A half-open range of real frames. Padding is only applied at read time."""

    start: int
    stop: int
    path: Path


class StreamPlan:
    def __init__(self, args, cfg, scene_label):
        from driverender.rollout import window_plan

        self.count = frame_count(cfg)
        self.windows = window_plan(self.count, pad_last_window=args.sampler == "euler")
        # Keep the user's AV2 index in the video path, but share caches by log UUID.
        dataset = cfg["dataset"]
        case = f"{cfg['trajectory']}_f{self.count}_single_rope_graph"
        self.output = (
            args.output / "streaming" / dataset / scene_label / case / "generated.mp4"
        )
        self.folder = cache_folder(args.cache_dir, cfg, args.scene[0])
        self.projections = {}
        for _, _, start, end in self.windows:
            stop = min(end, self.count)
            self.projections[start] = Projection(
                start, stop, filename(self.folder, start, stop)
            )
        self.missing = {
            start: projection
            for start, projection in self.projections.items()
            if not projection.path.is_file()
        }

    def describe(self, args):
        total = len(self.windows)
        print(
            f"Streaming {args.model}, {args.steps} step(s), {args.sampler}, "
            f"{self.count} frames -> {self.output}\n"
            f"Projection cache {total - len(self.missing)}/{total} windows in {self.folder}",
            flush=True,
        )
        if not self.missing:
            print("Replaying cached projections. Skipping Pi3X.")
        if args.dry_run:
            for _, _, start, end in self.windows:
                action = "reconstruct" if start in self.missing else "reuse"
                stop = self.projections[start].stop
                print(f"Generate [{start},{stop}) pad={end - stop} ({action})")

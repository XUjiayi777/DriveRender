"""Reconstruct one timestamp at a time and publish complete projections in order."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from ..config import min_confidence
from ..prepare import projection_stream
from ..preprocessing import cameras, depth, exposure, pi3x
from . import log
from .cache import write_window


def load_model(cfg, device, epoch):
    from .graph import GraphPi3X
    from .rope import cache_rope

    model = pi3x.load_model(cfg["pi3x_model"], device)
    backend = "cached Triton" if cache_rope(model, pi3x.DEPTH_SIZE) else "native"
    log(epoch, f"{device} Pi3X with {backend} RoPE2D and CUDA Graph")
    return GraphPi3X(model)


def predict_frames(model, path, maps, poses, start, stop, readers):
    """Decode the next camera rig while Pi3X processes the current one."""

    def read(t, c):
        return readers.submit(cameras.read_rgb, path, t, c, maps[c])

    pending = [read(start, c) for c in range(len(maps))]

    def image_at(scene, t, c, camera):
        image = pending[c]
        if t + 1 < stop:
            pending[c] = read(t + 1, c)
        return image.result()

    plan = ((t, t + 1, t + 1) for t in range(start, stop))
    yield from depth.predict_windows(
        model, path, maps, poses, plan, independent=True, read_rgb=image_at
    )


class Projector:
    """Project the current views and mark only the visible ego vehicle as moving."""

    def __init__(self, cfg, inputs):
        self.scene, _, self.poses, _, maps = inputs
        shape = (len(self.poses), len(maps), *pi3x.DEPTH_SIZE[::-1])
        motion = np.broadcast_to(False, shape)
        self.maps = [
            dict(m, motion_frames=motion, min_depth_confidence=min_confidence(cfg))
            for m in maps
        ]
        self.depths = {}
        self.gains = {} if cfg.get("match_exposure") else None
        targets, intrinsics, self.render = projection_stream(
            cfg, (*inputs[:-1], self.maps), self.depths, self.gains, independent=True
        )
        self.targets = (np.linalg.inv(targets[0]) @ targets).astype(np.float32)
        self.intrinsics = intrinsics.astype(np.float32)

    def project(self, t, data):
        # Each CPU task owns exactly one timestamp in the projection buffers.
        self.depths[t] = data
        try:
            if self.gains is not None:
                self.gains[t] = exposure.estimate(
                    self.depths, self.scene, self.maps, self.poses, start=t, stop=t + 1
                )[0]
            return self.render(t)
        finally:
            del self.depths[t]
            if self.gains is not None:
                self.gains.pop(t, None)


def reconstruct(cfg, scene, missing, device, workers, output, epoch):
    import torch

    torch.cuda.set_device(device)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    cv2.setNumThreads(1)
    inputs = cameras.scene_cameras(cfg, scene, cfg["align_lidar"])
    path, _, poses, _, maps = inputs
    projector = Projector(cfg, inputs)
    model = load_model(cfg, device, epoch)

    def publish(window, tasks):
        start, stop, dest = window
        frames = [task.result() for task in tasks]
        write_window(
            dest,
            frames,
            projector.intrinsics[start:stop],
            projector.targets[start:stop],
        )
        log(epoch, f"Cached [{start},{stop})")
        output.put(start)

    # A single writer preserves notification order even when projections finish
    # out of order. Limit outstanding work to two windows.
    pending = deque()
    with (
        ThreadPoolExecutor(max_workers=6) as readers,
        ThreadPoolExecutor(max_workers=workers) as pool,
        ThreadPoolExecutor(max_workers=1) as writer,
    ):
        for window in missing:
            if len(pending) == 2:
                pending.popleft().result()
            tasks = [
                pool.submit(projector.project, t, data)
                for t, data in predict_frames(
                    model, path, maps, poses, window.start, window.stop, readers
                )
            ]
            pending.append(writer.submit(publish, window, tasks))
        for job in pending:
            job.result()

"""Prepare the projected frames, cameras and masks used by DriveRender."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from . import (
    add_options,
    configuration,
    depth_root,
    ground_height,
    history_limit,
    hole_filter,
    input_root,
    trajectory,
)
from .config import frame_count
from .preprocessing.cloud import build_cloud, scene_inputs


def projection_stream(cfg, inputs, cache, gains, *, independent=False):
    """Return target calibration and either an ordered stream or a per-frame renderer."""
    from .render import composite, project
    from .vehicle import layer, load_black_car

    scene, rig, poses, lidar, maps = inputs
    dataset = cfg.get("dataset", "pandaset")
    filter_flying_points = cfg.get("filter_flying_points", False)
    thresholds = hole_filter(cfg)
    coverage_warping = thresholds is not None
    count = len(poses)
    ground = ground_height(cfg)
    road_frames = None
    if cfg.get("reduce_road_cast", False):
        road_frames = rig @ np.linalg.inv(poses[:, 0])
    history = history_limit(cfg) if coverage_warping else 0
    if cfg["trajectory"] == "follow":
        cams, ks, _ = trajectory.follow(ground, count)
    else:
        cams, ks, _ = trajectory.orbit(rig, ground, maps[0]["k"], count)
    target = poses[:, 0] @ np.linalg.inv(rig) @ cams
    intr = ks[:, [0, 1, 0, 1], [0, 1, 2, 2]]
    car = load_black_car(cfg["vehicle"])

    def build(t):
        cloud, _ = build_cloud(
            cache,
            scene,
            t,
            maps,
            poses[t],
            lidar[t],
            cfg["align_lidar"],
            dataset,
            filter_flying_points,
            None if gains is None else gains[t],
            None if road_frames is None else (road_frames[t], ground),
        )
        return cloud

    def warp(t, clouds):
        projected, _ = project(
            clouds,
            t,
            target[t],
            ks[t],
            coverage_warping=coverage_warping,
            hole_thresholds=thresholds,
            history_frames=history,
        )
        return projected

    if independent:
        # The follow camera is fixed in ego coordinates. Workers can share the
        # vehicle layer because composite computes occlusion per scene frame.
        fixed = (
            layer(car, cams[0], intr[0], ground)
            if cfg["trajectory"] == "follow"
            else None
        )

        def single(t):
            vehicle = (
                fixed if fixed is not None else layer(car, cams[t], intr[t], ground)
            )
            return composite(warp(t, {t: build(t)}), vehicle)

        return target, intr, single

    def projections():
        if history is not None:
            recent = {}
            for t in range(count):
                if t > history:
                    del recent[t - history - 1]
                recent[t] = build(t)
                yield warp(t, recent)
            return
        with ThreadPoolExecutor(max_workers=4) as pool:
            clouds = []
            for t, cloud in enumerate(pool.map(build, range(count))):
                clouds.append(cloud)
                if t % 10 == 9:
                    print(f"{scene.name} clouds: {t + 1}/{count}", flush=True)
            yield from pool.map(lambda t: warp(t, clouds), range(count))

    def frames():
        for t, projected in enumerate(projections()):
            if t == 0 or not np.allclose(cams[t], cams[t - 1], atol=1e-8):
                vehicle = layer(car, cams[t], intr[t], ground)
            yield composite(projected, vehicle)

    return target, intr, frames()


def render_scene(cfg, s, cache, folder):
    inputs = scene_inputs(cfg, s, cache, cfg["align_lidar"])
    scene, _, poses, _, maps = inputs
    count = len(poses)
    gains = None
    if cfg.get("match_exposure", False):
        from .preprocessing.exposure import estimate

        gains = estimate(cache, scene, maps, poses)

    target, intr, projections = projection_stream(cfg, inputs, cache, gains)
    frames = folder / "frames_pc"
    frames.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / "camera_pose.npz",
        cam_c2w_world=target,
        intrinsics=intr,
    )
    masks = []
    motions = []

    for t, (rgb, mask, motion) in enumerate(projections):
        masks.append(mask)
        motions.append(motion)
        if not cv2.imwrite(
            str(frames / f"{t:04d}.png"),
            rgb[:, :, ::-1],
            [cv2.IMWRITE_PNG_COMPRESSION, 2],
        ):
            raise OSError(f"Could not write frame {t}")
        if t % 10 == 9:
            print(f"{s} projections: {t + 1}/{count}", flush=True)
    np.savez_compressed(
        folder / "masks.npz",
        alpha=np.packbits(masks),
        dynamic=np.packbits(motions),
        shape=np.shape(masks),
    )


def prepare_scene(cfg, scene, depth_cache=None, depth_only=False):
    folder = input_root(cfg) / scene
    if not depth_only and folder.exists():
        raise FileExistsError(f"Use a fresh output_root or move {folder}")

    # Reuse existing caches, but keep new intermediates out of the scene.
    cache = depth_cache or depth_root(cfg) / scene
    output = Path(cfg["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        work = Path(tmp)
        if not (cache / "complete.json").is_file():
            if depth_cache:
                raise FileNotFoundError(cache / "complete.json")
            from .preprocessing.depth import estimate

            if not depth_only:
                cache = work / "depth"
            estimate(cfg, scene, cache)
            if not depth_only:
                import torch

                torch.cuda.empty_cache()
        if depth_only:
            print(f"Saved {cache}")
            return

        if not (output / "gmos_s" / str(frame_count(cfg)) / scene).exists():
            cfg = dict(cfg, output_root=work)
        partial = work / "scene"
        render_scene(cfg, scene, cache, partial)
        folder.parent.mkdir(parents=True, exist_ok=True)
        partial.rename(folder)
    print(f"Saved {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument(
        "--depth-cache",
        type=Path,
        help="Existing uncorrected depth cache for one scene",
    )
    parser.add_argument("--depth-only", action="store_true")
    args = parser.parse_args()
    cfg = configuration(parser, args)
    if args.depth_cache and (len(args.scene) != 1 or args.depth_only):
        parser.error(
            "--depth-cache takes one scene and cannot be used with --depth-only"
        )
    cv2.setNumThreads(1)
    for scene in args.scene:
        prepare_scene(cfg, scene, args.depth_cache, args.depth_only)


if __name__ == "__main__":
    main()

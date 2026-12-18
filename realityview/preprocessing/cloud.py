"""Construct calibrated source clouds for current and historical projections."""

import json
from pathlib import Path

import numpy as np

from ..config import DEPTH_MODEL, frame_count, min_confidence
from . import alignment, cameras, gmos
from .depth import load_depth


def read_frame(
    cache,
    scene,
    t,
    maps,
    poses,
    lidar_pose,
    align,
    dataset="pandaset",
):
    z, valid, k = load_depth(cache, t, maps, poses)
    dynamic = np.stack(
        [cameras.dynamic_mask(t, c, m, z.shape[1:]) for c, m in enumerate(maps)]
    )
    stats = []
    if align:
        z, stats = alignment.correct(
            z,
            valid,
            dynamic,
            k,
            poses,
            lidar_pose,
            scene / "lidar" / f"{t:03d}.bin",
            dataset,
        )
    return dict(
        depth=z,
        valid=valid,
        intrinsics=k,
        camera_to_world=poses,
        moving=dynamic,
        stats=stats,
    )


def scene_inputs(cfg, s, cache, align):
    dataset = cfg.get("dataset", "pandaset")
    info = json.loads((cache / "complete.json").read_text())
    count = frame_count(cfg)
    if (
        info.get("lidar_alignment") is not False
        or info.get("depth_model") != DEPTH_MODEL
        or info.get("pose_scale_aligned") is not True
        or Path(info["scene"]).name != s
        or info["frames"] != count
        or info.get("dataset", "pandaset") != dataset
        or info.get("split") != cfg.get("split")
        or info["camera_ids"] != list(range(cameras.camera_count(dataset)))
    ):
        raise ValueError(
            f"Expected uncorrected {count}-frame {DEPTH_MODEL} cache for {s} with calibrated scale, confidence and the expected camera order"
        )
    scene, rig, poses, scans, maps = cameras.scene_cameras(cfg, s, align)
    folder = gmos.motion_masks(cfg, scene, count, len(maps))
    for camera in maps:
        camera["motion_dir"] = folder
        camera["min_depth_confidence"] = min_confidence(cfg)
    return scene, rig, poses, scans, maps


def build_cloud(
    cache,
    scene,
    t,
    maps,
    poses,
    lidar_pose,
    align,
    dataset,
    filter_flying_points=False,
    gains=None,
    road_frame=None,
):
    from ..render import unproject

    data = read_frame(cache, scene, t, maps, poses, lidar_pose, align, dataset)
    images = [cameras.frame_rgb(cache, scene, t, c, m) for c, m in enumerate(maps)]
    xyz, colors, valid = unproject(
        data, images, filter_flying_points=filter_flying_points
    )
    if gains is not None:
        from .exposure import apply

        apply(colors, gains)
    cloud = xyz[valid], colors[valid], data["moving"][valid]
    if road_frame is not None:
        from .exposure import reduce_road_cast

        reduce_road_cast(*cloud, *road_frame)
    return cloud, data["stats"]

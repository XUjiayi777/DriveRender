"""Multi-camera preprocessing and exposure-time calibration."""

import json
from pathlib import Path

import cv2
import numpy as np

from ..config import HERE, frame_count, validate_dataset
from .datasets import adapter, nuscenes


def camera_maps(scene, cam, frame):
    image = cv2.imread(str(scene / "images" / f"{frame:03d}_{cam}.jpg"))
    if image is None:
        raise FileNotFoundError(f"Missing RGB: {scene}, {frame}, {cam}")
    ih, iw = image.shape[:2]
    raw = np.loadtxt(scene / "intrinsics" / f"{cam}.txt").reshape(-1)
    fx, fy, cx, cy = raw[:4]
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
    scale = max(832 / iw, 480 / ih)
    ox, oy = (iw * scale - 832) / 2, (ih * scale - 480) / 2
    ko = np.array(
        [[fx * scale, 0, cx * scale - ox], [0, fy * scale, cy * scale - oy], [0, 0, 1]],
        np.float64,
    )
    distortion = raw[4:9] if raw.size >= 9 else np.zeros(5)
    mx, my = cv2.initUndistortRectifyMap(
        k, distortion, np.eye(3), ko, (832, 480), cv2.CV_32FC1
    )
    return {
        "mapx": mx,
        "mapy": my,
        "k": ko,
        "raw_size": (iw, ih),
        "raw_fx": fx,
        "valid": (mx >= 0) & (my >= 0) & (mx <= iw - 1) & (my <= ih - 1),
    }


def read_rgb(scene, t, c, m):
    path = scene / "images" / f"{t:03d}_{c}.jpg"
    rgb = cv2.imread(str(path))
    if rgb is None or rgb.shape[1::-1] != m["raw_size"]:
        raise ValueError(f"Missing or inconsistent image {path}")
    return cv2.remap(rgb, m["mapx"], m["mapy"], cv2.INTER_LINEAR)[:, :, ::-1].copy()


def frame_rgb(cache, scene, t, c, m):
    if isinstance(cache, dict) and "images" in cache[t]:
        return cache[t]["images"][c]
    return read_rgb(scene, t, c, m)


def read_mask(path, m, shape):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    return remap_mask(mask, m, shape)


def remap_mask(mask, m, shape):
    if mask.shape[1::-1] != m["raw_size"]:
        mask = cv2.resize(mask, m["raw_size"], interpolation=cv2.INTER_NEAREST)
    mask = cv2.remap(mask, m["mapx"], m["mapy"], cv2.INTER_NEAREST)
    return cv2.resize(mask, shape[::-1], interpolation=cv2.INTER_NEAREST) > 128


def dynamic_mask(t, c, m, shape):
    if "motion_frames" in m:
        return m["motion_frames"][t][c]
    return read_mask(m["motion_dir"] / f"{t:03d}_{c}.png", m, shape)


def camera_count(dataset):
    return adapter(dataset).CAMERA_COUNT


def calibration(scene, raw, count, dataset="pandaset", align=True):
    return adapter(dataset).calibration(scene, raw, count, align)


def scene_cameras(cfg, scene_id, align):
    """Use the same pose and pixel conventions for depth and projection."""
    validate_dataset(cfg)
    dataset = cfg.get("dataset", "pandaset")
    scene = Path(cfg["processed_root"]) / scene_id
    raw = Path(cfg["raw_root"])
    if dataset == "pandaset":
        raw /= scene_id
    rig, poses, scans = calibration(scene, raw, frame_count(cfg), dataset, align)
    maps = setup_maps(scene, HERE / "rear_mask.json", dataset)
    return scene, rig, poses, scans, maps


def setup_maps(scene, mask_path, dataset="pandaset"):
    maps = [camera_maps(scene, c, 0) for c in range(camera_count(dataset))]
    spec = json.loads(mask_path.read_text()).get(dataset)
    if spec is None:
        return maps
    if dataset == "nuscenes":
        polygons = {nuscenes.BACK: nuscenes.rear_polygon(maps, spec)}
    else:
        polygons = spec["polygons"]
    for index, polygon in polygons.items():
        mask_body(maps[int(index)], spec, polygon)
    return maps


def mask_body(rear, spec, polygon):
    if list(rear["raw_size"]) != spec["raw_size"]:
        raise ValueError("Rear mask requires native RGB resolution")
    mask = np.zeros(rear["raw_size"][::-1], np.uint8)
    cv2.fillPoly(mask, [np.array(polygon, np.int32)], 1)
    size = 2 * spec["margin_raw_px"] + 1
    mask = cv2.dilate(mask, np.ones((size, size), np.uint8))
    rear["valid"] &= cv2.remap(mask, rear["mapx"], rear["mapy"], cv2.INTER_NEAREST) == 0


def valid_pixels(camera, shape):
    """Resample the current camera mask on the depth grid."""
    return cv2.resize(
        camera["valid"].astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST
    ).astype(bool)

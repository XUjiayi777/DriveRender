"""Load pre-rendered DriveRender inputs, with strict alignment checks."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from realityview import CASE_TYPES
from realityview import PROMPT as REALITYVIEW_PROMPT

REALITYVIEW_TYPES = frozenset((*CASE_TYPES.values(), "realityview"))


class FrameSequence(Sequence):
    """Lazy RGB frames for prepared clips."""

    def __init__(self, paths):
        self.paths = list(paths)
        if not self.paths:
            raise ValueError("An input frame sequence cannot be empty.")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        with Image.open(self.paths[index]) as image:
            return image.convert("RGB")


def frame_paths(folder):
    paths = [
        p
        for p in Path(folder).iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if all(p.stem.isdecimal() for p in paths):
        return sorted(paths, key=lambda p: int(p.stem))
    return sorted(paths)


def inspect_input(folder, max_frames=0):
    """Validate a prepared case without loading any model or requiring CUDA."""
    folder = Path(folder).resolve()
    meta_path = folder / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else None
    mask_path = meta.get("masks", "masks.npz") if meta is not None else "masks.npz"
    with np.load(folder / mask_path, allow_pickle=False) as masks:
        shape = tuple(int(v) for v in masks["shape"])
        if meta is None:
            # RealityView needs only the dimensions stored with the packed masks.
            count, height, width = shape
            meta = dict(
                type="realityview",
                scene=folder.name,
                num_frames=count,
                height=height,
                width=width,
            )
        else:
            count, height, width = (
                int(meta[k]) for k in ("num_frames", "height", "width")
            )
        if count < 17 or (height, width) != (480, 832):
            raise ValueError(f"Expected >=17 frames at 480x832: {folder}")
        if shape != (count, height, width):
            raise ValueError(f"Mask shape {shape} disagrees with metadata in {folder}")
        packed_size = (int(np.prod(shape)) + 7) // 8
        for key in ("alpha", "dynamic"):
            packed = masks[key]
            if packed.dtype != np.uint8 or packed.size != packed_size:
                raise ValueError(f"Invalid packed {key} mask in {folder}")
    frames = {}
    timestamps = None
    realityview = meta.get("type") in REALITYVIEW_TYPES
    for key in ("frames_pc",) if realityview else ("frames_src", "frames_pc"):
        paths = frame_paths(folder / meta.get(key, key))
        if len(paths) != count:
            raise ValueError(
                f"{key}: expected {count} frames, found {len(paths)} in {folder}"
            )
        ids = [int(p.stem) if p.stem.isdecimal() else p.stem for p in paths]
        if meta.get("type") == "realityview" and ids != list(range(count)):
            raise ValueError(
                f"Expected consecutive RealityView frames starting at 0: {folder}"
            )
        if len(set(ids)) != count or (timestamps is not None and ids != timestamps):
            raise ValueError(f"Duplicate or mismatched frame timestamps in {folder}")
        timestamps = ids
        for p in paths:
            with Image.open(p) as image:
                if image.size != (width, height):
                    raise ValueError(f"Incorrect image resolution: {p}: {image.size}")
        frames[key] = paths
    with np.load(
        folder / meta.get("cameras", "camera_pose.npz"), allow_pickle=False
    ) as cameras:
        keys = (
            ("cam_c2w_world",)
            if realityview
            else ("cam_c2w_world", "cam_c2w_src_world")
        )
        for key in keys:
            poses = cameras[key]
            if poses.shape != (count, 4, 4) or not np.isfinite(poses).all():
                raise ValueError(f"Invalid {key} in {folder}")
            if not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-5):
                raise ValueError(f"Invalid homogeneous poses: {key} in {folder}")
            if key == "cam_c2w_world":
                # Catch a singular target anchor during dry-run.
                np.linalg.inv(poses[0].astype(np.float64))
        intrinsics = cameras["intrinsics"]
        if (
            intrinsics.shape != (count, 4)
            or not np.isfinite(intrinsics).all()
            or not (intrinsics[:, :2] > 0).all()
        ):
            raise ValueError(f"Expected finite intrinsics [F, fx/fy/cx/cy] in {folder}")
    if realityview:
        # Cached inputs may still contain a trajectory-specific prompt.
        prompt = REALITYVIEW_PROMPT
    else:
        prompts = meta.get("prompts") or [meta.get("prompt", "")]
        prompt = prompts if isinstance(prompts, str) else prompts[0]
        if not isinstance(prompt, str):
            raise ValueError(f"Expected a text prompt in {folder}")
    return dict(
        folder=folder,
        meta=meta,
        paths=frames,
        num_frames=min(count, max_frames) if max_frames else count,
        prompt=prompt,
    )


def validate_case(case, meta):
    """Check that a manifest entry describes the prepared inputs on disk."""
    case_id = case["id"]
    case_type, input_type = case.get("type"), meta.get("type")
    if (case_type in REALITYVIEW_TYPES) != (input_type in REALITYVIEW_TYPES):
        raise ValueError(f"Expected a RealityView case and input: {case_id}")
    if case_type in REALITYVIEW_TYPES:
        if case_type != "realityview" and (
            input_type not in ("realityview", case_type)
            or str(meta["scene"]) != str(case["scene"])
        ):
            raise ValueError(f"RealityView input does not match the case: {case_id}")
        if "num_frames" in case and meta["num_frames"] != case["num_frames"]:
            raise ValueError(f"Unexpected frame count for {case_id}")
        return
    if not np.isclose(float(meta["shift_x"]), float(case["shift_m"])):
        raise ValueError(f"Input shift does not match the case manifest: {case_id}")
    for key in ("scene", "camera"):
        if key in meta and key in case and str(meta[key]) != str(case[key]):
            raise ValueError(f"Input {key} does not match the case manifest: {case_id}")


def load_sample(info):
    folder, count, meta = info["folder"], info["num_frames"], info["meta"]
    with np.load(
        folder / meta.get("cameras", "camera_pose.npz"), allow_pickle=False
    ) as cameras:
        target = np.asarray(cameras["cam_c2w_world"][:count], dtype=np.float64)
        realityview = meta.get("type") in REALITYVIEW_TYPES
        source = (
            None
            if realityview
            else np.asarray(cameras["cam_c2w_src_world"][:count], dtype=np.float64)
        )
        anchor_inverse = np.linalg.inv(target[0])
        target = (anchor_inverse @ target).astype(np.float32)
        if source is not None:
            source = (anchor_inverse @ source).astype(np.float32)
        intrinsics = cameras["intrinsics"][:count].astype(np.float32)
    with np.load(folder / meta.get("masks", "masks.npz"), allow_pickle=False) as masks:
        shape = (count, int(meta["height"]), int(meta["width"]))
        pixels = int(np.prod(shape))
        alpha, dynamic = (
            np.unpackbits(masks[k], count=pixels).reshape(shape).view(bool)
            for k in ("alpha", "dynamic")
        )
    return dict(
        history_video=None
        if realityview
        else FrameSequence(info["paths"]["frames_src"][:count]),
        point_cloud_video=FrameSequence(info["paths"]["frames_pc"][:count]),
        point_cloud_alpha_mask=alpha,
        point_cloud_motion_mask=dynamic,
        target_cam_c2w=target,
        source_cam_c2w=source,
        target_intrinsics=intrinsics,
    )

"""Persistent generation inputs, keyed by reconstruction settings and real frame range."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
import yaml


DEFAULT_ROOT = Path("outputs/realityview/streaming_cache")
# These do not affect an independently reconstructed frame.
IGNORED_SETTINGS = {
    "output_root",
    "depth_window",
    "depth_overlap",
    "motion_source",
    "projection_workers",
}


def cache_folder(root, cfg, scene):
    settings = {
        key: value
        for key, value in cfg.items()
        if not key.startswith("gmos_") and key not in IGNORED_SETTINGS
    }
    signature = hashlib.sha256(
        yaml.safe_dump(settings, sort_keys=True).encode()
    ).hexdigest()[:16]
    # v1 windows lack the visible ego mask and cannot reproduce occlusions.
    return root / cfg["dataset"] / scene / f"single_v2_{cfg['trajectory']}_{signature}"


def filename(folder, start, stop):
    return folder / f"{start:06d}-{stop:06d}.npz"


def read_window(path, start, stop, count):
    """Only the rollout tail may extend beyond the number of real frames."""
    length = min(stop, count) - start
    if not 0 <= start < min(stop, count):
        raise ValueError(
            f"Invalid projection range [{start},{stop}) for {count} frames"
        )
    try:
        with np.load(path, allow_pickle=False) as f:
            rgb, coverage, dynamic, intr, targets = (
                f[k] for k in ("rgb", "alpha", "dynamic", "intrinsics", "poses")
            )
    except (BadZipFile, KeyError, ValueError, EOFError) as exc:
        raise ValueError(f"Invalid projection cache {path}: {exc}") from exc
    if (
        rgb.shape != (length, 480, 832, 3)
        or rgb.dtype != np.uint8
        or any(
            mask.shape != (length * 480 * 832 // 8,) or mask.dtype != np.uint8
            for mask in (coverage, dynamic)
        )
        or intr.shape != (length, 4)
        or targets.shape != (length, 4, 4)
        or not np.issubdtype(intr.dtype, np.floating)
        or not np.issubdtype(targets.dtype, np.floating)
        or not np.isfinite(intr).all()
        or not np.isfinite(targets).all()
    ):
        raise ValueError(f"Invalid projection cache {path}")
    if np.any(dynamic & ~coverage):
        raise ValueError(f"Motion mask outside projection coverage in {path}")
    alpha, motion = (
        np.unpackbits(mask).reshape(rgb.shape[:-1]).view(bool)
        for mask in (coverage, dynamic)
    )
    arrays = (rgb, alpha, motion, intr, targets)
    if stop > count:
        idx = np.minimum(np.arange(stop - start), length - 1)
        return tuple(a[idx] for a in arrays)
    return arrays


def write_window(dest, frames, intrinsics, targets):
    """Publish all arrays together so a reader never sees a partial window."""
    rgb, alpha, motion = zip(*frames)
    fields = dict(
        rgb=np.stack(rgb),
        alpha=np.packbits(alpha),
        dynamic=np.packbits(motion),
        intrinsics=intrinsics,
        poses=targets,
    )
    with TemporaryDirectory(dir=dest.parent) as tmp:
        tmpfile = Path(tmp) / dest.name
        np.savez(tmpfile, **fields)
        tmpfile.replace(dest)

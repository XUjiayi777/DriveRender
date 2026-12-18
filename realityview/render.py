"""Project colored depth maps into a moving camera with occlusion tests."""

import cv2
import numpy as np
from numba import njit

from .config import HOLE_PRESETS
from .preprocessing.filtering import point_mask


@njit(cache=True, nogil=True)
def splat(points, colors, moving, k):
    """Two passes over four bilinear fragments. The nearest depth wins across all cameras."""
    h, w = 480, 832
    zbuf = np.full((h, w), np.inf, np.float32)
    rgb = np.zeros((h, w, 3), np.float32)
    weights = np.zeros((h, w), np.float32)
    motion = np.zeros((h, w), np.float32)
    for stage in range(2):
        for i in range(len(points)):
            x, y, z = points[i]
            if z <= 1.0e-5:
                continue
            u = k[0, 0] * x / z + k[0, 2]
            v = k[1, 1] * y / z + k[1, 2]
            if u <= -1 or v <= -1 or u >= w or v >= h:
                continue
            left, top = int(np.floor(u)), int(np.floor(v))
            for row in range(max(0, top), min(h, top + 2)):
                for col in range(max(0, left), min(w, left + 2)):
                    weight = (1 - abs(u - col)) * (1 - abs(v - row))
                    if weight <= 0:
                        continue
                    if stage == 0:
                        zbuf[row, col] = min(z, zbuf[row, col])
                    elif z + 1 <= (zbuf[row, col] + 1) * 1.02020134:
                        weight *= max(max(z, 0.1) ** -10, 1.0e-10)
                        weights[row, col] += weight
                        if moving[i]:
                            motion[row, col] += weight
                        for a in range(3):
                            rgb[row, col, a] += weight * colors[i, a]
    return rgb, zbuf, weights, motion


def unproject(data, images, *, filter_flying_points=False):
    """Unproject once per timestamp, in the shared scene coordinate system."""
    depth = data["depth"]
    _, h, w = depth.shape
    y, x = np.mgrid[:h, :w]
    pixels = np.stack([x, y, np.ones_like(y)], axis=-1).astype(np.float32)
    transforms = data["camera_to_world"]
    rays = transforms[:, :3, :3] @ np.linalg.inv(data["intrinsics"])
    xyz = np.einsum("cij,hwj->chwi", rays.astype(np.float32), pixels) * depth[
        ..., None
    ] + transforms[:, None, None, :3, 3].astype(np.float32)
    colors = np.stack(
        [cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA) for image in images]
    )
    valid = point_mask(data, filter_flying_points=filter_flying_points)
    return xyz, colors, valid


@njit(inline="always")
def _transform_axis(row, x, y, z):
    return row[0] * x + row[1] * y + row[2] * z + row[3]


@njit(cache=True, nogil=True)
def fill_static(points, colors, moving, view, k, source, owner, rgb, zbuf):
    """Depth-test within one source only. Earlier sources own their pixels."""
    h, w = owner.shape
    for i in range(len(points)):
        if moving[i]:
            continue
        x, y, z = points[i]
        depth = _transform_axis(view[2], x, y, z)
        if depth <= 1.0e-5:
            continue
        u = k[0, 0] * _transform_axis(view[0], x, y, z) / depth + k[0, 2]
        if u <= -1 or u >= w:
            continue
        v = k[1, 1] * _transform_axis(view[1], x, y, z) / depth + k[1, 2]
        if v <= -1 or v >= h:
            continue
        # Same four-pixel footprint as splat, skipping zero-weight fragments.
        for row in range(max(0, int(np.floor(v))), min(h, int(np.ceil(v)) + 1)):
            for col in range(max(0, int(np.floor(u))), min(w, int(np.ceil(u)) + 1)):
                previous = owner[row, col]
                if previous == -1 or (previous == source and depth < zbuf[row, col]):
                    owner[row, col] = source
                    zbuf[row, col] = depth
                    for channel in range(3):
                        rgb[row, col, channel] = colors[i, channel]


def eligible_holes(seen, min_area, diameter):
    """Remove narrow branches before measuring connected gaps in the validity mask."""
    missing = (~seen).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    opened = cv2.morphologyEx(
        missing, cv2.MORPH_OPEN, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return keep[labels] & ~seen


def source_indices(t, count, history_frames):
    """Use absolute timestamps even when only a rolling history is resident."""
    if history_frames is not None:
        return reversed(range(max(0, t - history_frames), t))
    return sorted((j for j in range(count) if j != t), key=lambda j: abs(j - t))


def project(
    clouds,
    t,
    target,
    k,
    *,
    coverage_warping=True,
    hole_thresholds=HOLE_PRESETS["large"],
    history_frames=None,
):
    """Apply the mask update from Eq. 2 with optional time and gap limits."""
    view = np.linalg.inv(target).astype(np.float32)
    points, colors, moving = clouds[t]
    camera = np.einsum("ij,nj->ni", view[:3, :3], points) + view[:3, 3]
    rgb, z, weight, motion = splat(camera, colors, moving, k)
    seen = weight > 0
    np.divide(rgb, weight[..., None], out=rgb, where=seen[..., None])
    rgb = np.uint8(np.clip(np.rint(rgb), 0, 255))
    before = int(seen.sum())
    coverage = dict(frame=t, current_pixels=before)
    if coverage_warping:
        # Freeze eligibility before visiting other timestamps. A large hole can
        # shrink into smaller pieces as it fills, which should remain eligible.
        eligible = eligible_holes(seen, *hole_thresholds)
        coverage["eligible_pixels"] = int(eligible.sum())
        # -2 remains missing for the model, -1 can receive a static point.
        owner = np.full(seen.shape, -2, dtype=np.int16)
        owner[eligible] = -1
        owner[seen] = t
        if eligible.any():
            for j in source_indices(t, len(clouds), history_frames):
                fill_static(*clouds[j], view, k, j, owner, rgb, z)
        seen = owner >= 0
    coverage["covered_pixels"] = int(seen.sum())
    return (rgb, z, seen, motion > weight * 0.5), coverage


def composite(point_view, vehicle):
    rgb, z, ok, dynamic = point_view
    mesh, alpha, cz, shadow = vehicle
    opacity = alpha * ((~ok) | (cz <= z + 0.1))
    rgb = (
        rgb * (1 - shadow[..., None] * ok[..., None]) * (1 - opacity[..., None])
        + mesh * opacity[..., None]
    )
    visible = opacity > 0.05
    return np.uint8(np.clip(rgb, 0, 255)), ok | visible, (dynamic & ok) | visible

"""Align calibrated camera depths to sparse same-frame measurements."""

import cv2
import numpy as np

from .datasets import adapter


def edges(depth, valid):
    # Mark both sides of an occlusion in inverse depth, following MoGe.
    result = np.zeros_like(valid)
    for z, mask, out in zip(depth, valid, result):
        inv = np.divide(1.0, z, out=np.zeros_like(z), where=mask)

        def box(a):
            return cv2.boxFilter(
                a, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
            )

        count = box(mask.astype(np.float32))
        mean = np.divide(box(inv), count, out=np.zeros_like(z), where=count > 0)

        def expand(a):
            return cv2.dilate((mask & a).astype(np.uint8), None) > 0

        out[:] = mask & expand(inv > 1.04 * mean) & expand(mean > 1.04 * inv)
    return result


def lidar_points(path, dataset):
    return adapter(dataset).lidar_points(path)


def anchors(xyz, transform, k, mask):
    h, w = mask.shape
    cam = xyz @ transform[:3, :3].T + transform[:3, 3]
    cam = cam[cam[:, 2] > 0.01]
    uv = cam[:, :2] / cam[:, 2:] * k[[0, 1], [0, 1]] + k[:2, 2]
    u, v = np.rint(uv).astype(np.int64).T
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    nearest = np.full((h, w), np.inf)
    np.minimum.at(nearest, (v[inside], u[inside]), cam[inside, 2])
    y, x = np.nonzero(mask & (nearest > 2) & (nearest < 75))
    return x, y, nearest[y, x]


def knn_fit(depth, x, y, measured, valid, edge, *, queries=None):
    """Local disparity fits with a robust per-view fallback, inspired by Prior Depth Anything."""
    from scipy.spatial import cKDTree

    k = 12
    if not len(x):
        raise ValueError("No LiDAR anchors to estimate a global scale")
    ratios = measured / depth[y, x]
    scale = float(np.median(ratios))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid LiDAR scale {scale}")
    keep = (ratios > 0.65 * scale) & (ratios < 1.50 * scale)
    x, y, measured = x[keep], y[keep], measured[keep]
    result = depth * scale
    stats = dict(
        scale=scale,
        neighbors=k,
        inliers=len(x),
        local_pixels=0,
        valid_pixels=int(valid.sum()),
    )
    if len(x) < 4:
        return result, stats

    # Do not propagate corrections across disjoint surfaces or large depth jumps.
    surface = valid & ~edge & (depth > 1.0e-3)
    _, labels = cv2.connectedComponents(surface.astype(np.uint8), connectivity=4)
    if queries is None:
        sy, sx = np.nonzero(surface)
    else:
        sy, sx = queries
        eligible = surface[sy, sx]
        sy, sx = sy[eligible], sx[eligible]
    tree = cKDTree(np.column_stack((y, x)))
    pred = depth[y, x].astype(np.float64)
    observed = 1.0 / measured
    regions = labels[y, x]
    for start in range(0, len(sy), 16384):
        rows, cols = sy[start : start + 16384], sx[start : start + 16384]
        dist, ids = tree.query(
            np.column_stack((rows, cols)), k=min(k, len(x)), workers=3
        )
        query = depth[rows, cols, None]
        nearby = pred[ids]
        accept = (
            (dist <= 48)
            & (regions[ids] == labels[rows, cols, None])
            & (np.abs(nearby - query) <= 0.25 * query)
        )
        # Scaling each least-squares row by reciprocal distance squares its
        # weight in the normal equations. Bound the weight at coincident pixels.
        weights = accept / np.maximum(dist, 1.0) ** 2
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1.0e-12)
        a = 1.0 / nearby
        b = observed[ids]
        mean_a = np.sum(weights * a, axis=1)
        mean_b = np.sum(weights * b, axis=1)
        delta = a - mean_a[:, None]
        var = np.sum(weights * delta * delta, axis=1)
        cov = np.sum(weights * delta * b, axis=1)
        # Regularize the slope toward the per-view fit on nearly planar patches.
        ridge = (0.02 * mean_a) ** 2
        slope = (cov + ridge / scale) / np.maximum(var + ridge, 1.0e-14)
        shift = mean_b - slope * mean_a
        fitted = slope / query[:, 0] + shift
        fallback = result[rows, cols]
        ok = (
            (accept.sum(axis=1) >= 4) & (slope > 0) & (fitted > 0) & np.isfinite(fitted)
        )
        local = np.divide(1.0, fitted, out=fallback.astype(np.float64), where=ok)
        result[rows, cols] = np.clip(local, 0.65 * fallback, 1.50 * fallback)
        stats["local_pixels"] += int(ok.sum())
    return result, stats


def anchor_sets(depth, valid, dynamic, intrinsics, poses, lidar_pose, path, dataset):
    """Project and filter measurements identically for fitting and evaluation."""
    points = lidar_points(path, dataset)
    edge = edges(depth, valid)
    static = valid & ~edge
    for c, z in enumerate(depth):
        moving = cv2.dilate(dynamic[c].astype(np.uint8), np.ones((5, 5), np.uint8))
        mask = static[c] & (moving == 0) & (z > 1e-3)
        x, y, measured = anchors(
            points, np.linalg.inv(poses[c]) @ lidar_pose, intrinsics[c], mask
        )
        yield c, edge[c] | dynamic[c], x, y, measured


def correct(
    depth,
    valid,
    dynamic,
    intrinsics,
    poses,
    lidar_pose,
    path,
    dataset,
):
    out = np.empty_like(depth)
    stats = []
    for c, boundary, x, y, measured in anchor_sets(
        depth, valid, dynamic, intrinsics, poses, lidar_pose, path, dataset
    ):
        z = depth[c]
        if not len(x) and not (valid[c] & ~dynamic[c]).any():
            # Confidence or motion gating can remove every static pixel.
            out[c] = z
            stats.append(
                dict(
                    camera=c,
                    anchors=0,
                    scale=1.0,
                    inliers=0,
                    local_pixels=0,
                    valid_pixels=int(valid[c].sum()),
                    fallback="all_dynamic" if valid[c].any() else "no_valid_depth",
                    fit_absrel_before=None,
                    fit_absrel_after=None,
                )
            )
            continue
        out[c], fit = knn_fit(z, x, y, measured, valid[c], boundary)

        def error(d):
            return float(np.mean(abs(d[y, x] / measured - 1)))

        stats.append(
            dict(
                camera=c,
                anchors=len(x),
                **fit,
                fit_absrel_before=error(z),
                fit_absrel_after=error(out[c]),
            )
        )
    return out, stats

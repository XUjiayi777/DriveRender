"""Estimate RGB gains from static surfaces shared by calibrated cameras."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from . import cameras
from .depth import load_depth


def samples(cache, scene, maps, poses, t):
    """Keep a sparse set of rays and a dense depth map for visibility checks."""
    depth, valid, intr = load_depth(cache, t, maps, poses[t])
    h, w = depth.shape[1:]
    views = []
    for c, m in enumerate(maps):
        rgb = cameras.frame_rgb(cache, scene, t, c, m)
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        rgb = cv2.blur(rgb, (5, 5))
        mask = valid[c].copy()
        mask &= ~cameras.dynamic_mask(t, c, m, (h, w))
        # Ignore low signal, clipped highlights and depth boundaries.
        mask &= (rgb.min(axis=2) > 22) & (rgb.max(axis=2) < 241)
        z = depth[c]
        mask &= (z > 2) & (z < 65)
        mask &= cv2.dilate(z, None) - cv2.erode(z, None) < 0.08 * z
        y, x = np.nonzero(mask[2::5, 2::5])
        y, x = 5 * y + 2, 5 * x + 2
        rays = np.column_stack((x, y, np.ones_like(x))) @ np.linalg.inv(intr[c]).T
        pose = poses[t, c]
        xyz = (rays * z[y, x, None]) @ pose[:3, :3].T + pose[:3, 3]
        views.append((xyz, rgb[y, x], intr[c] @ np.linalg.inv(pose)[:3], z, mask, rgb))
    return views


def correspondences(source, target):
    xyz, colors = source[:2]
    proj, z, mask, rgb = target[2:]
    h, w = z.shape
    u, v, d = (xyz @ proj[:, :3].T + proj[:, 3]).T
    ids = np.flatnonzero(
        (d > 2) & (u > 0) & (u < (w - 1) * d) & (v > 0) & (v < (h - 1) * d)
    )
    x = np.rint(u[ids] / d[ids]).astype(int)
    y = np.rint(v[ids] / d[ids]).astype(int)
    ok = mask[y, x] & (np.abs(z[y, x] - d[ids]) < 0.1 * d[ids])
    return colors[ids[ok]], rgb[y[ok], x[ok]]


def solve(count, n, measurements, fixed=None):
    """Robust least squares on log gain differences, with temporal smoothing."""
    size = count * n
    if not measurements and fixed is None:
        return np.ones((count, n, 3))
    a, b, delta, weight = zip(*measurements) if measurements else ([], [], [], [])
    delta = np.asarray(delta).reshape(-1, 3)
    count_edges = len(a)
    i = np.arange(count_edges)
    incidence = sparse.csr_matrix(
        (
            np.r_[np.ones(count_edges), -np.ones(count_edges)],
            (np.r_[i, i], np.r_[a, b]),
        ),
        shape=(count_edges, size),
    )
    diff = sparse.eye(size, format="csr")[n:] - sparse.eye(size, format="csr")[:-n]
    prior = 0.025 * sparse.eye(size) + 0.35 * (diff.T @ diff)
    base_weights = np.asarray(weight)
    weights = base_weights
    # Gains already used for rendered frames are fixed boundary conditions.
    known = np.log(fixed).reshape(-1, 3) if fixed is not None else np.empty((0, 3))
    k = len(known)
    for _ in range(3):
        left = incidence.T @ sparse.diags(weights)
        system = (left @ incidence + prior).tocsc()
        rhs = (left @ delta)[k:] - system[k:, :k] @ known
        gain = np.vstack((known, spsolve(system[k:, k:], rhs)))
        residual = np.abs(incidence @ gain - delta).mean(axis=1)
        weights = base_weights / np.maximum(1, residual / 0.08)
    return np.exp(np.clip(gain.reshape(count, n, 3), -0.55, 0.55))


def estimate(cache, scene, maps, poses, *, start=0, stop=None, fixed=None):
    """Fit neighboring views at the same time and after a short baseline."""
    frames = range(start, len(poses) if stop is None else stop)
    count, n = len(frames), poses.shape[1]
    order = np.argsort(np.arctan2(poses[0, :, 1, 2], poses[0, :, 0, 2]))
    neighbors = list(zip(order, np.roll(order, -1)))
    edges = []

    def compare(i, j, a, b):
        x, y = correspondences(a, b)
        if len(x) < 30:
            return
        ratios = np.log(y.astype(np.float32) / x)
        delta = np.median(ratios, axis=0)
        spread = np.median(np.abs(ratios - delta))
        weight = min(1, len(x) / 220) / (1 + (spread / 0.10) ** 2)
        edges.append((i, j, delta, weight))

    def sample_frames():
        # Streaming already parallelizes timestamps in the projection pool.
        if count == 1:
            yield samples(cache, scene, maps, poses, start)
            return
        with ThreadPoolExecutor(4) as pool:
            yield from pool.map(lambda t: samples(cache, scene, maps, poses, t), frames)

    recent = {}
    for t, views in enumerate(sample_frames()):
        for a, b in neighbors:
            compare(t * n + a, t * n + b, views[a], views[b])
        if t >= 5:
            earlier = recent.pop(t - 5)
            for a, b in neighbors:
                compare(t * n + a, (t - 5) * n + b, views[a], earlier[b])
                compare(t * n + b, (t - 5) * n + a, views[b], earlier[a])
                compare(t * n + a, (t - 5) * n + a, views[a], earlier[a])
        recent[t] = views
    return solve(count, n, edges, fixed)


def apply(colors, gains):
    """Scale midtones, smoothly roll off brightening near white."""
    levels = np.arange(256, dtype=np.float32)[:, None]
    for image, gain in zip(colors, np.asarray(gains)):
        knee = 200.0 / np.maximum(1, gain)
        lut = levels * gain
        high = 200 + 55 * (levels - knee) / (255 - knee)
        lut = np.where((gain > 1) & (levels > knee), high, lut)
        cv2.LUT(image, np.uint8(np.rint(lut)).reshape(256, 1, 3), dst=image)


def reduce_road_cast(points, colors, moving, world_to_ego, ground):
    """Soften spurious low-saturation casts near the road, preserving luma."""
    z = points @ world_to_ego[2, :3].astype(np.float32) + world_to_ego[2, 3]
    height = np.abs(z - ground)
    idx = (height < 0.40) & ~moving
    rgb = colors[idx].astype(np.float32)
    hi = rgb.max(axis=1)
    saturation = (hi - rgb.min(axis=1)) / np.maximum(hi, 1)
    fade = np.clip((0.40 - height[idx]) / 0.20, 0, 1)
    # Correct magenta casts without desaturating green bike lanes.
    r, g, b = rgb.T
    magenta = np.clip((0.5 * (r + b) - g) / 12, 0, 1)
    blend = 0.88 * fade * magenta * np.clip((0.42 - saturation) / 0.14, 0, 1)
    gray = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    rgb += blend[:, None] * (gray[:, None] - rgb)
    colors[idx] = np.rint(rgb).astype(np.uint8)

"""Rasterize the metric sedan with a depth test and contact shadow."""

import cv2
import numpy as np
import trimesh
from numba import njit


@njit(cache=True)
def raster(vertices, colors, faces, K, height, width):
    depth = np.full((height, width), np.inf, np.float32)
    rgb = np.zeros((height, width, 3), np.float32)
    uv = np.empty((len(vertices), 2), np.float32)
    for i in range(len(vertices)):
        uv[i, 0] = vertices[i, 0] * K[0, 0] / vertices[i, 2] + K[0, 2]
        uv[i, 1] = vertices[i, 1] * K[1, 1] / vertices[i, 2] + K[1, 2]
    for face in faces:
        a, b, c = face
        za, zb, zc = vertices[a, 2], vertices[b, 2], vertices[c, 2]
        if min(za, zb, zc) < 0.05:
            continue
        ax, ay = uv[a]
        bx, by = uv[b]
        cx, cy = uv[c]
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-8:
            continue
        x0 = max(0, int(np.floor(min(ax, bx, cx))))
        x1 = min(width - 1, int(np.ceil(max(ax, bx, cx))))
        y0 = max(0, int(np.floor(min(ay, by, cy))))
        y1 = min(height - 1, int(np.ceil(max(ay, by, cy))))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                wa = ((by - cy) * (x + 0.5 - cx) + (cx - bx) * (y + 0.5 - cy)) / den
                wb = ((cy - ay) * (x + 0.5 - cx) + (ax - cx) * (y + 0.5 - cy)) / den
                wc = 1 - wa - wb
                if min(wa, wb, wc) < -1e-6:
                    continue
                iz = wa / za + wb / zb + wc / zc
                z = 1 / iz
                if z >= depth[y, x]:
                    continue
                depth[y, x] = z
                for k in range(3):
                    rgb[y, x, k] = (
                        wa * colors[a, k] / za
                        + wb * colors[b, k] / zb
                        + wc * colors[c, k] / zc
                    ) / iz
    return rgb, depth


def layer(car, camera_in_ego, intrinsics, ground=0.0, scale=2):
    v, n, base, faces, gloss = car
    v = v.copy()
    v[:, 2] += ground
    camera = camera_in_ego[:3, 3]
    view = camera[None] - v
    view /= np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1e-9)
    light = np.array([-0.35, 0.25, 1.0])
    light /= np.linalg.norm(light)
    diffuse = np.maximum(n @ light, 0)
    half = view + light
    half /= np.maximum(np.linalg.norm(half, axis=1, keepdims=True), 1e-9)
    spec = np.maximum(np.sum(n * half, axis=1), 0) ** 55
    facing = np.clip(np.sum(n * view, axis=1), 0, 1)
    fresnel = (1 - facing) ** 5
    color = base * (0.52 + 0.48 * diffuse[:, None])
    color += gloss[:, None] * (
        spec[:, None] * 0.65 + fresnel[:, None] * np.array([0.17, 0.20, 0.23])
    )
    points = (v - camera) @ camera_in_ego[:3, :3]
    fx, fy, cx, cy = intrinsics
    K = np.array(
        [[fx * scale, 0, cx * scale], [0, fy * scale, cy * scale], [0, 0, 1.0]]
    )
    rgb, depth = raster(
        points.astype(np.float32),
        np.clip(color, 0, 1).astype(np.float32),
        faces,
        K,
        480 * scale,
        832 * scale,
    )
    alpha = np.isfinite(depth).astype(np.float32)
    rgb = cv2.resize(rgb, (832, 480), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha, (832, 480), interpolation=cv2.INTER_AREA)
    rgb = rgb / np.maximum(alpha[:, :, None], 1e-6)
    depth = depth.reshape(480, scale, 832, scale).min(axis=(1, 3))
    # Soft contact shadow on the ego-local ground plane, using calibrated rays.
    yy, xx = np.mgrid[:480, :832]
    rays = (
        np.stack([(xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx)], axis=-1)
        @ camera_in_ego[:3, :3].T
    )
    distance = (ground - camera[2]) / np.minimum(rays[:, :, 2], -1e-6)
    hits = camera + rays * distance[:, :, None]
    shape = (hits[:, :, 0] / 2.30) ** 6 + (hits[:, :, 1] / 0.92) ** 6
    shadow = 0.42 * np.exp(-shape * 0.55)
    shadow[(rays[:, :, 2] >= 0) | (distance <= 0)] = 0
    return np.uint8(np.clip(rgb * 255, 0, 255)), alpha, depth, shadow.astype(np.float32)


def load_black_car(asset, paint_color=(0.035, 0.040, 0.050)):
    scene = trimesh.load(asset, force="scene")
    basis = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0.0]])
    vs, ns, cs, fs, gs = [], [], [], [], []
    offset = 0
    for node in scene.graph.nodes_geometry:
        t, name = scene.graph[node]
        mesh = scene.geometry[name]
        v = trimesh.transform_points(mesh.vertices, t) @ basis.T
        n = mesh.vertex_normals @ np.linalg.inv(t[:3, :3]) @ basis.T
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        material = mesh.visual.material
        name = str(material.name).lower()
        if getattr(material, "baseColorTexture", None) is not None:
            colors = mesh.visual.to_color().vertex_colors
        else:
            colors = getattr(material, "baseColorFactor", None)
        if colors is None:
            colors = np.array([128, 128, 128, 255])
        colors = np.asarray(colors)
        if colors.ndim == 1:
            colors = np.broadcast_to(colors, (len(v), len(colors)))
        c = colors[:, :3].astype(float) / 255
        if "paint" in name or name == "blue":
            c[:] = paint_color
        if "glass" in name:
            c[:] = [0.10, 0.13, 0.16]
        if any(k in name for k in ["tyre", "tire", "rubber", "tread", "sidewall"]):
            c[:] = [0.025, 0.026, 0.028]
        vs.append(v)
        ns.append(n)
        cs.append(c)
        fs.append(mesh.faces + offset)
        gs.append(
            np.full(
                len(v),
                float(
                    any(x in name for x in ["paint", "blue", "chrome", "glass", "lens"])
                ),
            )
        )
        offset += len(v)
    v = np.concatenate(vs)
    v[:, 2] -= v[:, 2].min()
    return (
        v,
        np.concatenate(ns),
        np.concatenate(cs),
        np.concatenate(fs),
        np.concatenate(gs),
    )

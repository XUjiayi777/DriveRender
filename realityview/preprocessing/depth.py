"""Pi3X depth inference with calibrated multi-camera windows and overlap blending."""

import json
from contextlib import nullcontext

import numpy as np

from ..config import DEPTH_MODEL
from . import cameras, pi3x


def windows(count, size, overlap):
    if not 0 <= overlap < size:
        raise ValueError("Expected 0 <= depth_overlap < depth_window")
    for start in range(0, count, size - overlap):
        end = min(start + size, count)
        yield start, end
        if end == count:
            break


def load_depth(cache, t, maps, poses):
    source = (
        nullcontext(cache[t])
        if isinstance(cache, dict)
        else np.load(cache / "depths" / f"{t:03d}.npz")
    )
    with source as f:
        z = f["depth"].astype(np.float32)
        conf = f["confidence"]
        k = f["intrinsics"]
        np.testing.assert_allclose(f["camera_to_world"], poses, atol=1e-5)
    if z.shape != conf.shape or z.shape[0] != len(maps) or k.shape != (len(maps), 3, 3):
        raise ValueError(f"Unexpected depth or calibration shape at {t}")
    valid = np.isfinite(z) & (z > 0) & np.isfinite(conf)
    for c, camera in enumerate(maps):
        valid[c] &= (conf[c] > camera["min_depth_confidence"]) & cameras.valid_pixels(
            camera, z.shape[1:]
        )
    return z, valid, k


def predict_windows(
    model,
    scene,
    maps,
    poses,
    plan,
    *,
    independent=False,
    read_rgb=None,
    size=pi3x.DEPTH_SIZE,
):
    """Blend every contributing view before releasing frames up to ready_end."""
    n = len(maps)
    read_rgb = read_rgb or cameras.read_rgb
    intr = np.stack([m["k"] for m in maps]).astype(np.float32)
    pending = {}
    for start, end, ready_end in plan:
        if not independent and end - start > 1:
            print(f"Pi3X frames [{start},{end})", flush=True)
        images = [
            read_rgb(scene, t, c, m)
            for t in range(start, end)
            for c, m in enumerate(maps)
        ]
        matrices = np.tile(intr, (end - start, 1, 1))
        depths, scores_out, ks = pi3x.predict(
            model,
            images,
            poses[start:end].reshape(-1, 4, 4),
            matrices,
            batch_size=end - start if independent else 1,
            size=size,
        )
        if scores_out is None or ks is None or depths.shape != scores_out.shape:
            raise ValueError(
                "Expected matching depth, confidence and intrinsics from Pi3X"
            )
        for t in range(start, end):
            group = slice((t - start) * n, (t - start + 1) * n)
            z = depths[group].astype(np.float32)
            conf = scores_out[group].astype(np.float32)
            k = ks[group]
            ok = np.isfinite(z) & (z > 0) & np.isfinite(conf) & (conf > 0)
            if independent:
                # No temporal weights for separate examples. Reuse decoded RGB
                # for exposure and unprojection until the CPU releases this frame.
                yield (
                    t,
                    dict(
                        depth=np.where(ok, z, 0).astype(np.float16),
                        intrinsics=k,
                        camera_to_world=poses[t],
                        confidence=np.where(ok, conf, 0),
                        images=images[group],
                    ),
                )
                continue
            # The sum of confidence-weighted support also normalizes depth.
            support = ok.astype(np.float32) * min(t - start + 1, end - t)
            score = np.where(ok, conf, 0)
            weight = score * support
            if t not in pending:
                pending[t] = (
                    np.zeros_like(z),
                    np.zeros_like(z),
                    np.zeros_like(z),
                    k.copy(),
                )
            num, weight_sum, supports, old_k = pending[t]
            np.testing.assert_allclose(k, old_k, atol=1.0e-4)
            num += np.where(ok, z, 0) * weight
            weight_sum += weight
            supports += support
            if t >= ready_end:
                continue
            depth = np.divide(
                num, weight_sum, where=weight_sum > 0, out=np.zeros_like(num)
            )
            confidence = np.divide(
                weight_sum, supports, where=supports > 0, out=np.zeros_like(weight_sum)
            )
            yield (
                t,
                dict(
                    depth=depth.astype(np.float16),
                    intrinsics=k,
                    camera_to_world=poses[t],
                    confidence=confidence,
                ),
            )
            del pending[t]
        del images, depths, scores_out, ks


def predict(model, scene, maps, poses, cache, size, overlap):
    plan = (
        (start, end, end if end == len(poses) else end - overlap)
        for start, end in windows(len(poses), size, overlap)
    )
    for t, data in predict_windows(model, scene, maps, poses, plan):
        np.savez(cache / "depths" / f"{t:03d}.npz", **data)


def estimate(cfg, s, cache):
    path = cfg.get("pi3x_model", "checkpoints/Pi3X")
    dataset = cfg.get("dataset", "pandaset")
    scene, _, poses, _, maps = cameras.scene_cameras(cfg, s, align=False)
    (cache / "depths").mkdir(parents=True, exist_ok=True)
    model = pi3x.load_model(path, "cuda")
    predict(model, scene, maps, poses, cache, cfg["depth_window"], cfg["depth_overlap"])
    info = dict(
        scene=s,
        frames=len(poses),
        dataset=dataset,
        split=cfg.get("split"),
        camera_ids=list(range(len(maps))),
        depth_model=DEPTH_MODEL,
        pose_scale_aligned=True,
        lidar_alignment=False,
        model=path,
        window=cfg["depth_window"],
        overlap=cfg["depth_overlap"],
    )
    (cache / "complete.json").write_text(json.dumps(info, indent=2))

"""Compare raw depth and KNN on one-fifth of the static anchors, held out before fitting."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from . import depth_root
from .config import DEFAULT_CONFIG, DEPTH_MODEL, min_confidence, resolve_scenes
from .preprocessing import alignment
from .preprocessing.cloud import read_frame, scene_inputs


def compare(cfg, scene_id, seed):
    dataset = cfg.get("dataset", "pandaset")
    cache = depth_root(cfg) / scene_id
    scene, _, poses, scans, maps = scene_inputs(cfg, scene_id, cache, True)
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(len(poses)):
        data = read_frame(cache, scene, t, maps, poses[t], scans[t], False, dataset)
        groups = alignment.anchor_sets(
            data["depth"],
            data["valid"],
            data["moving"],
            data["intrinsics"],
            poses[t],
            scans[t],
            scene / "lidar" / f"{t:03d}.bin",
            dataset,
        )
        for c, edge, x, y, z in groups:
            if len(x) < 5:
                continue  # No held-out pixel for this view.
            depth = data["depth"][c]
            test, train = np.split(rng.permutation(len(x)), [len(x) // 5])
            fit = (x[train], y[train], z[train])
            query = y[test], x[test]
            knn, stats = alignment.knn_fit(
                depth, *fit, data["valid"][c], edge, queries=query
            )

            def error(d):
                return float(np.mean(np.abs(d[query] / z[test] - 1)))

            rows.append(
                dict(
                    frame=t,
                    camera=c,
                    held_out=len(test),
                    local=stats["local_pixels"],
                    raw=error(depth),
                    knn=error(knn),
                )
            )
    if not rows:
        raise ValueError("No camera frame has enough LiDAR points for evaluation")
    counts = [r["held_out"] for r in rows]
    metrics = {
        m: float(np.average([r[m] for r in rows], weights=counts))
        for m in ("raw", "knn")
    }
    return dict(
        dataset=dataset,
        scene=scene_id,
        seed=seed,
        depth_model=DEPTH_MODEL,
        min_depth_confidence=min_confidence(cfg),
        n=sum(counts),
        absrel=metrics,
        local_fraction=sum(r["local"] for r in rows) / sum(counts),
        per_camera_frame=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--seed", type=int, default=772)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    try:
        (args.scene,) = resolve_scenes(cfg, [args.scene])
    except ValueError as exc:
        parser.error(str(exc))
    cv2.setNumThreads(1)
    result = compare(cfg, args.scene, args.seed)
    path = (
        Path(cfg["output_root"])
        / f"held_out_{args.scene}_{DEPTH_MODEL}_conf{min_confidence(cfg)}.json"
    )
    path.write_text(json.dumps(result, indent=2))
    print(path, result["absrel"], result["local_fraction"])


if __name__ == "__main__":
    main()

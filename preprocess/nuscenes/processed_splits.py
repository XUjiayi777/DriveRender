#!/usr/bin/env python3
"""Map official nuScenes splits onto the preprocessor's numeric scene IDs."""

import argparse
import json
from pathlib import Path


def select_processed_scenes(scene_records, processed_root, scene_names):
    """The converter writes nusc.scene[i] to <processed_root>/<i:03d>."""
    names = set(scene_names)
    available_names = [record["name"] for record in scene_records]
    if len(set(available_names)) != len(available_names):
        raise ValueError("scene.json contains duplicate scene names")
    missing_names = names - set(available_names)
    if missing_names:
        raise ValueError(f"Official split scenes missing from scene.json: {sorted(missing_names)[:5]}")
    selected = [f"{i:03d}" for i, record in enumerate(scene_records)
                if record["name"] in names]
    missing_dirs = [scene for scene in selected
                    if not (processed_root / scene / "images").is_dir()
                    or not (processed_root / scene / "lidar").is_dir()]
    if missing_dirs:
        raise ValueError(f"Processed split scenes missing images/lidar: {missing_dirs[:10]}")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val"], default="train")
    args = parser.parse_args()
    official = json.loads((Path(__file__).parent / "data_list/official_train_val_scenes.json").read_text())
    scene_json = args.data_root / "nuscenes/v1.0-trainval/scene.json"
    records = json.loads(scene_json.read_text())
    selected = select_processed_scenes(
        records, args.data_root / "nuscenes_processed_10Hz/trainval", official[args.split])
    print("\n".join(selected))


if __name__ == "__main__":
    main()

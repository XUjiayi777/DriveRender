"""Shared track IDs and annotation files for converted scenes."""

import json
from pathlib import Path


def remap_instances(instances, frames):
    """Assign contiguous IDs in insertion order, keeping original IDs in the records."""
    ids = {item["id"]: i for i, item in enumerate(instances.values())}
    records = {ids[item["id"]]: item for item in instances.values()}
    frame_ids = {frame: [ids[key] for key in keys] for frame, keys in frames.items()}
    return records, frame_ids


def write_instances(folder, instances, frames):
    for name, data in (("instances_info", instances), ("frame_instances", frames)):
        with (Path(folder) / f"{name}.json").open("w") as stream:
            json.dump(data, stream, indent=4)

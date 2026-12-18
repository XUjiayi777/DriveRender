"""Camera order and zero-based log indices shared with RealityView."""

from functools import cache
from pathlib import Path

from preprocess.utils.selection import read_scene_list

RING = (
    "ring_front_center",
    "ring_front_left",
    "ring_front_right",
    "ring_side_left",
    "ring_side_right",
    "ring_rear_left",
    "ring_rear_right",
)


@cache
def training_logs():
    return tuple(
        read_scene_list(Path(__file__).parent / "data_list/argoverse_train_list.txt")
    )


def resolve_log_id(scene):
    """Resolve a training index, preserving explicit log UUIDs."""
    value = str(scene)
    if not value.lstrip("-").isdigit():
        return value
    i = int(value)
    logs = training_logs()
    if not 0 <= i < len(logs):
        raise ValueError(f"AV2 training scene index out of range: {scene}")
    return logs[i]

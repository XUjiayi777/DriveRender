"""Camera mounts, exposure poses and local LiDAR formats for converted scenes."""

from . import argoverse2, nuscenes, pandaset

_DATASETS = {
    "argoverse2": argoverse2,
    "nuscenes": nuscenes,
    "pandaset": pandaset,
}


def adapter(name):
    if name not in _DATASETS:
        raise ValueError(f"Unknown RealityView dataset: {name}")
    return _DATASETS[name]

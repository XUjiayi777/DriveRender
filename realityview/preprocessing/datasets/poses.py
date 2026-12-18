"""Read pose files shared by the dataset converters."""

import numpy as np


def poses(folder, count):
    return np.stack([np.loadtxt(folder / f"{t:03d}.txt") for t in range(count)])


def camera_poses(scene, count, cameras):
    return np.stack(
        [
            [
                np.loadtxt(scene / "extrinsics" / f"{t:03d}_{c}.txt")
                for c in range(cameras)
            ]
            for t in range(count)
        ]
    )

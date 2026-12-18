"""Camera trajectories sampled at the original sensor timestamps."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def ease(x):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0, 1))


def axis(angle, pitch):
    a, p = np.deg2rad([angle, pitch])
    f = np.array([np.cos(a) * np.cos(p), np.sin(a) * np.cos(p), -np.sin(p)])
    r = np.array([np.sin(a), -np.cos(a), 0.0])
    return np.column_stack([r, np.cross(f, r), f])


RADIUS = 7.6
HEIGHT = 6.1
PITCH = 27
K = np.array([[488.0, 0.0, 416.0], [0.0, 488.0, 240.0], [0.0, 0.0, 1.0]])


def follow(ground, count=80):
    """Hold the rear chase pose in the vehicle frame for the entire clip."""
    pose = np.eye(4)
    pose[:3, :3] = axis(0, PITCH)
    pose[:3, 3] = [-RADIUS, 0, ground + HEIGHT]
    return np.tile(pose, (count, 1, 1)), np.tile(K, (count, 1, 1)), np.zeros(count)


def orbit(mount, ground, k0, count=80):
    turn = Slerp(
        [0.0, 1.0], Rotation.from_matrix(np.stack([mount[:3, :3], axis(0, PITCH)]))
    )
    cams = []
    focals = []
    yaw = []
    for i in np.arange(count) * 2:
        lift = ease((i - 5) / 20)
        a = float(sum(90 * ease((i - 32 - 32 * n) / 24) for n in range(4)))
        phase = np.deg2rad(a)
        center = np.array(
            [-RADIUS * np.cos(phase), -RADIUS * np.sin(phase), ground + HEIGHT]
        )
        pose = np.eye(4)
        pose[:3, 3] = (1 - lift) * mount[:3, 3] + lift * center
        pose[:3, :3] = turn(lift).as_matrix() if i < 25 else axis(a, PITCH)
        cams.append(pose)
        k = (1 - lift) * k0 + lift * K
        focals.append(k)
        yaw.append(a)
    return np.stack(cams), np.stack(focals), np.array(yaw)

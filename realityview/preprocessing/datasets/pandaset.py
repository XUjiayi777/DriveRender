"""Estimate the PandaSet mount from per-camera exposure timestamps."""

import json

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .poses import camera_poses, poses

CAMERA_COUNT = 6
# Columns are forward, left, up in PandaSet's right, forward, up frame.
EGO_TO_PANDA = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def load(path):
    return json.loads(path.read_text())


def camera_rig(ego, times, camera, exposure):
    """Estimate the fixed mount at camera exposure times. Avoid extrapolating at clip ends."""
    inside = (exposure >= times[0]) & (exposure <= times[-1])
    t = exposure[inside]
    aligned = np.tile(np.eye(4), (len(t), 1, 1))
    aligned[:, :3, :3] = Slerp(times, Rotation.from_matrix(ego[:, :3, :3]))(
        t
    ).as_matrix()
    for axis in range(3):
        aligned[:, axis, 3] = np.interp(t, times, ego[:, axis, 3])
    mounts = np.linalg.inv(aligned @ EGO_TO_PANDA) @ camera[inside]
    rig = np.eye(4)
    rig[:3, :3] = Rotation.from_matrix(mounts[:, :3, :3]).mean().as_matrix()
    rig[:3, 3] = np.median(mounts[:, :3, 3], axis=0)
    return rig


def calibration(scene, raw, count, align=True):
    lidar = poses(scene / "ego_pose", count)
    cameras = camera_poses(scene, count, CAMERA_COUNT)
    times = np.array(load(raw / "meta/timestamps.json"))[:count]
    front = np.array(load(raw / "camera" / "front_camera" / "timestamps.json"))[:count]
    rig = camera_rig(lidar, times, cameras[:, 0], front)
    origin = np.linalg.inv(cameras[0, 0] @ np.linalg.inv(rig))
    return rig, origin @ cameras, origin @ lidar


def lidar_points(path):
    # The converter stores [right, forward, up, intensity, sensor_id] in the local scan.
    xyz = np.fromfile(path, np.float32).reshape(-1, 5)[:, :3]
    right, forward, up = xyz.T
    body = (abs(right) < 1.1) & (forward > -2) & (forward < 3) & (up > -0.25) & (up < 2)
    return xyz[~body & np.isfinite(xyz).all(axis=1) & (xyz != 0).any(axis=1)]

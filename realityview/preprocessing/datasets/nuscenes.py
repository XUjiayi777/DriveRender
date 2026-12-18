"""nuScenes camera-to-world poses and local LiDAR sweeps at 10 Hz."""

import json

import numpy as np
from scipy.spatial.transform import Rotation

from preprocess.nuscenes import CAMERAS

from .poses import camera_poses, poses

CAMERA_COUNT = len(CAMERAS)
BACK = CAMERAS.index("CAM_BACK")


def front_mount(scene, raw):
    # A split can repeat the same calibrated rig across many logs.
    target = np.loadtxt(scene / "intrinsics/0.txt").reshape(-1)[:4]
    mounts = set()
    for calibration in json.loads((raw / "calibrated_sensor.json").read_text()):
        intr = np.asarray(calibration["camera_intrinsic"])
        if intr.shape != (3, 3):
            continue
        if np.allclose(intr[[0, 1, 0, 1], [0, 1, 2, 2]], target, rtol=0, atol=1.0e-6):
            mounts.add(tuple(calibration["translation"] + calibration["rotation"]))
    if len(mounts) != 1:
        raise ValueError(
            f"Expected one unique nuScenes front mount, found {len(mounts)}"
        )
    x, y, z, w, qx, qy, qz = mounts.pop()
    rig = np.eye(4)
    rig[:3, :3] = Rotation.from_quat([qx, qy, qz, w]).as_matrix()
    rig[:3, 3] = [x, y, z]
    return rig


def calibration(scene, raw, count, align=True):
    rig = front_mount(scene, raw)
    cameras = camera_poses(scene, count, CAMERA_COUNT)
    origin = rig @ np.linalg.inv(cameras[0, 0])
    lidar = origin @ poses(scene / "lidar_pose", count) if align else [None] * count
    return rig, origin @ cameras, lidar


def rear_polygon(maps, spec):
    fx = maps[BACK]["raw_fx"]
    for focal, polygon in spec["polygons_by_fx"].items():
        if abs(float(focal) - fx) < 0.01:
            return polygon
    raise ValueError(f"Unknown nuScenes CAM_BACK calibration fx={fx}")


def lidar_points(path):
    xyz = np.fromfile(path, np.float32).reshape(-1, 4)[:, :3]
    # Only keep returns outside the sensor platform.
    return xyz[
        np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz[:, :2], axis=1) > 1.6)
    ]

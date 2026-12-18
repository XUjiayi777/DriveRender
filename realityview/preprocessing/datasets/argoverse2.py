"""Recover AV2 camera exposure poses for the converted ring images."""

import numpy as np
from scipy.spatial.transform import Rotation

from preprocess.argoverse import RING

CAMERA_COUNT = len(RING)


def calibration(scene, raw, count, align=True):
    import pyarrow.feather as feather

    log = raw / scene.name
    table = feather.read_table(log / "city_SE3_egovehicle.feather")
    times = table["timestamp_ns"].to_numpy()
    poses = np.tile(np.eye(4), (len(times), 1, 1))
    quat = np.column_stack([table[k].to_numpy() for k in ("qx", "qy", "qz", "qw")])
    poses[:, :3, :3] = Rotation.from_quat(quat).as_matrix()
    poses[:, :3, 3] = np.column_stack(
        [table[k].to_numpy() for k in ("tx_m", "ty_m", "tz_m")]
    )
    index = {t: i for i, t in enumerate(times)}
    sensors = log / "sensors"
    sweeps = np.array(
        sorted(int(p.stem) for p in (sensors / "lidar").glob("*.feather"))
    )
    if not len(sweeps):
        raise FileNotFoundError(f"No LiDAR sweeps in {sensors}")
    # Match the AV2 loader's nearest exposure within half a 20 Hz frame.
    valid = np.isin(sweeps, times)
    exposures = []
    for name in RING:
        images = sorted(int(p.stem) for p in (sensors / "cameras" / name).glob("*.jpg"))
        if not images:
            raise FileNotFoundError(f"No images for {name} in {log}")
        delta = np.asarray(images) - sweeps[:, None]
        nearest = np.abs(delta).argmin(axis=1)
        exposure = np.asarray(images)[nearest]
        valid &= (abs(exposure - sweeps) <= 25_000_000) & np.isin(exposure, times)
        exposures.append(exposure)

    sweeps = sweeps[valid][:count]
    if len(sweeps) != count:
        raise ValueError(f"Only {len(sweeps)} synchronized AV2 sweeps for {scene.name}")
    lidar = poses[[index[t] for t in sweeps]]
    # Reject a different frame selection instead of silently offsetting the RGB.
    for i, pose in enumerate(lidar):
        expected = np.loadtxt(scene / "ego_pose" / f"{i:03d}.txt")
        np.testing.assert_allclose(pose, expected, atol=1e-7, rtol=0)
    mounts = np.stack(
        [np.loadtxt(scene / "extrinsics" / f"{c}.txt") for c in range(len(RING))]
    )
    rows = [[index[t] for t in ts[valid][:count]] for ts in exposures]
    cameras = poses[np.asarray(rows).T] @ mounts
    origin = np.linalg.inv(lidar[0])
    return mounts[0], origin @ cameras, origin @ lidar


def lidar_points(path):
    xyz = np.fromfile(path, np.float32).reshape(-1, 4)[:, :3]
    x, y, z = xyz.T
    body = (x > -1.2) & (x < 4.0) & (abs(y) < 1.15) & (z > -0.15) & (z < 2.5)
    return xyz[~body & np.isfinite(xyz).all(axis=1)]

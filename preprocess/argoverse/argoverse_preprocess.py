import os
from pathlib import Path
from typing import List

import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm

from av2.datasets.sensor.constants import RingCameras
from av2.datasets.sensor.sensor_dataloader import (
    SensorDataloader,
    SynchronizedSensorData,
)

from preprocess.argoverse import RING, resolve_log_id, training_logs
from preprocess.utils.instances import remap_instances, write_instances
from preprocess.utils.parallel import track_parallel_progress

AV2_NONRIGID_DYNAMIC_CLASSES = [
    "BICYCLIST", "DOG", "MOTORCYCLIST", "PEDESTRIAN", "STROLLER",
    "WHEELCHAIR", "WHEELED_DEVICE", "WHEELED_RIDER",
]

AV2_RIGID_DYNAMIC_CLASSES = [
    "ARTICULATED_BUS", "BOX_TRUCK", "BUS", "LARGE_VEHICLE",
    "MOTORCYCLE", "RAILED_VEHICLE", "REGULAR_VEHICLE", "SCHOOL_BUS",
    "TRUCK", "TRUCK_CAB", "VEHICULAR_TRAILER",
]

AV2_DYNAMIC_CLASSES = AV2_NONRIGID_DYNAMIC_CLASSES + AV2_RIGID_DYNAMIC_CLASSES


class ArgoVerseProcessor:
    """Process the Argoverse2 sensor dataset into the DriveRender processed layout.

    LiDAR runs at 10 Hz, cameras at 20 Hz and the two are not hardware-synced, so
    each LiDAR sweep is matched to its nearest camera frame; the processed data is
    therefore 10 Hz, aligned to the LiDAR.

    Args:
        load_dir: av2 sensor root, i.e. the directory that holds ``<split>/<log_id>``
            (e.g. ``/.../argoverse2/raw/sensor``).
        save_dir: output root; each scene is written to ``<save_dir>/<log_id>``.
        process_keys: which components to emit.
        process_id_list: scenes to process; each entry is either an integer index
            into ``argoverse_train_list.txt`` (also accepts numeric strings, as the
            split-file path yields) or a raw log-id (UUID) string, which is how the
            val / test splits are selected. ``None`` → the whole train list.
        workers: number of parallel workers.
    """

    CAM_LIST = RING

    def __init__(
        self,
        load_dir,
        save_dir,
        process_keys=(
            "images",
            "lidar",
            "calib",
            "pose",
            "dynamic_masks",
            "objects",
        ),
        process_id_list=None,
        workers=64,
    ):
        self.process_keys = process_keys
        print("will process keys: ", self.process_keys)

        self.load_dir = Path(load_dir)
        self.save_dir = str(save_dir)
        self.workers = int(workers)

        # Requiring annotations would exclude the unlabeled test split.
        self.needs_annotations = bool(
            {"dynamic_masks", "objects"}.intersection(self.process_keys)
        )

        # The SDK indexes all splits under the sensor root.
        self.av2loader = SensorDataloader(
            dataset_dir=self.load_dir,
            with_annotations=self.needs_annotations,
            with_cache=True,
            cam_names=tuple(RingCameras(name) for name in self.CAM_LIST),
        )

        self.process_id_list = (
            None if process_id_list is None
            else [resolve_log_id(x) for x in process_id_list]
        )

    def _id_list(self) -> List[str]:
        if self.process_id_list is not None:
            return self.process_id_list
        return list(training_logs())

    def __len__(self):
        return len(self._id_list())

    def convert(self):
        """Convert every requested scene (optionally in parallel)."""
        print("Start converting ...")
        track_parallel_progress(self.convert_one, self._id_list(), self.workers)
        print("\nFinished ...")

    def get_lidar_indices(self, log_id: str):
        sensor_cache = self.av2loader.sensor_cache
        lidar_indices = sensor_cache.xs(key="lidar", level=2).index
        lidar_indices_mask = lidar_indices.get_level_values("log_id") == log_id
        return np.nonzero(lidar_indices_mask)[0]

    def filter_lidar_indices(self, lidar_indices):
        """Skip sweeps without poses for the LiDAR and all synchronized cameras."""
        valid = []
        for idx in lidar_indices:
            datum = self.av2loader[idx]
            poses = datum.timestamp_city_SE3_ego_dict
            if datum.sweep.timestamp_ns not in poses:
                continue
            cameras = datum.synchronized_imagery.values()
            if sum(cam.timestamp_ns in poses for cam in cameras) == len(self.CAM_LIST):
                valid.append(idx)
        print(f"INFO: {len(lidar_indices) - len(valid)} lidar indices filtered")
        return valid

    def convert_one(self, scene_id):
        """Convert a single scene, identified by index or UUID."""
        log_id = resolve_log_id(scene_id)
        self._make_dirs(log_id)

        lidar_indices = self.get_lidar_indices(log_id)
        if len(lidar_indices) == 0:
            raise RuntimeError(
                f"No lidar sweeps indexed for log {log_id}. Either the log is not "
                f"under {self.load_dir}, or ~/.cache/av2/sensor_cache.feather is "
                f"stale -- delete it and rerun to rebuild the index."
            )
        lidar_indices = self.filter_lidar_indices(lidar_indices)
        if len(lidar_indices) == 0:
            raise RuntimeError(f"No synchronized LiDAR/camera frames remain for log {log_id}")

        num_frames = len(lidar_indices)
        for frame_idx, lidar_idx in tqdm(
            enumerate(lidar_indices), desc=f"Scene {log_id}",
            total=num_frames, dynamic_ncols=True,
        ):
            datum = self.av2loader[lidar_idx]
            if frame_idx == 0 and self.needs_annotations and datum.annotations is None:
                raise RuntimeError(
                    f"Log {log_id} has no annotations (the test split ships none), "
                    f"so 'dynamic_masks' / 'objects' cannot be produced for it; "
                    f"drop them from --process_keys."
                )
            if "images" in self.process_keys:
                self.save_image(datum, log_id, frame_idx)
            if "calib" in self.process_keys:
                self.save_calib(datum, log_id, frame_idx)
            if "lidar" in self.process_keys:
                self.save_lidar(datum, log_id, frame_idx)
            if "pose" in self.process_keys:
                self.save_pose(datum, log_id, frame_idx)
            if "dynamic_masks" in self.process_keys:
                for group in ("all", "human", "vehicle"):
                    self.save_dynamic_mask(datum, log_id, frame_idx, class_valid=group)

        if "objects" in self.process_keys:
            instances_info, frame_instances = self.save_objects(lidar_indices, log_id)
            object_info_dir = f"{self.save_dir}/{log_id}/instances"
            write_instances(object_info_dir, instances_info, frame_instances)
            print(f"Processed instances info for {log_id}")

    def save_image(self, datum: SynchronizedSensorData, log_id, frame_idx):
        synchronized_imagery = datum.synchronized_imagery
        for cam_name, cam in synchronized_imagery.items():
            idx = self.CAM_LIST.index(cam_name)
            img_path = (
                f"{self.save_dir}/{log_id}/images/"
                f"{str(frame_idx).zfill(3)}_{idx}.jpg"
            )
            image = Image.fromarray(cam.img[:, :, [2, 1, 0]])  # BGR → RGB
            image.save(img_path)

    def save_calib(self, datum: SynchronizedSensorData, log_id, frame_idx):
        """Save cam→ego extrinsics and pinhole intrinsics (constant per log).

        Argoverse's ``ego_SE3_cam`` is already in the OpenCV camera frame
        (x-right, y-down, z-forward), so no coordinate conversion is applied.
        """
        synchronized_imagery = datum.synchronized_imagery
        for idx, cam_name in enumerate(self.CAM_LIST):
            cam = synchronized_imagery[cam_name]
            c2v = cam.camera_model.ego_SE3_cam.transform_matrix
            K = cam.camera_model.intrinsics
            intrinsics = [K.fx_px, K.fy_px, K.cx_px, K.cy_px, 0.0, 0.0, 0.0, 0.0, 0.0]

            np.savetxt(f"{self.save_dir}/{log_id}/extrinsics/{idx}.txt", c2v)
            np.savetxt(f"{self.save_dir}/{log_id}/intrinsics/{idx}.txt", intrinsics)

    def save_lidar(self, datum: SynchronizedSensorData, log_id, frame_idx):
        """Save the sweep as ``(M,4) = [x, y, z, intensity]`` in the ego frame."""
        sweep = datum.sweep
        point_cloud = np.column_stack((sweep.xyz, sweep.intensity))
        pc_path = f"{self.save_dir}/{log_id}/lidar/{str(frame_idx).zfill(3)}.bin"
        point_cloud.astype(np.float32).tofile(pc_path)

    def save_pose(self, datum: SynchronizedSensorData, log_id, frame_idx):
        """Save ego→world (city_SE3_ego) at the LiDAR timestamp."""
        sweep = datum.sweep
        timestamp_city_SE3_ego_dict = datum.timestamp_city_SE3_ego_dict
        ego_pose_t_lidar = timestamp_city_SE3_ego_dict[sweep.timestamp_ns]
        np.savetxt(
            f"{self.save_dir}/{log_id}/ego_pose/{str(frame_idx).zfill(3)}.txt",
            ego_pose_t_lidar.transform_matrix,
        )

    def save_dynamic_mask(self, datum: SynchronizedSensorData, log_id, frame_idx,
                          class_valid="all"):
        """Rasterize dynamic-object 2D boxes into a binary mask per camera."""
        assert class_valid in ("all", "human", "vehicle"), "Invalid class_valid"
        if class_valid == "all":
            VALID_CLASSES = AV2_DYNAMIC_CLASSES
        elif class_valid == "human":
            VALID_CLASSES = AV2_NONRIGID_DYNAMIC_CLASSES
        else:
            VALID_CLASSES = AV2_RIGID_DYNAMIC_CLASSES
        mask_dir = f"{self.save_dir}/{log_id}/dynamic_masks/{class_valid}"
        os.makedirs(mask_dir, exist_ok=True)

        annotations = datum.annotations
        synchronized_imagery = datum.synchronized_imagery
        for cam_idx, cam_name in enumerate(self.CAM_LIST):
            cam = synchronized_imagery[cam_name]
            H, W = cam.img.shape[:2]
            dynamic_mask = np.zeros((H, W), dtype=np.uint8)

            for cuboid_idx in range(len(annotations)):
                cuboid = annotations[cuboid_idx]
                if cuboid.category not in VALID_CLASSES:
                    continue
                uv, _, ok = cam.camera_model.project_ego_to_img(cuboid.vertices_m)
                # Strict: skip a box if any corner failed to project.
                if not all(ok):
                    continue
                u = np.clip(uv[:, 0].astype(np.int32), 0, W - 1)
                v = np.clip(uv[:, 1].astype(np.int32), 0, H - 1)
                dynamic_mask[v.min():v.max(), u.min():u.max()] = 255

            mask_path = os.path.join(mask_dir, f"{str(frame_idx).zfill(3)}_{cam_idx}.png")
            Image.fromarray(dynamic_mask).save(mask_path)

    def save_objects(self, lidar_indices: List[int], log_id: str):
        """Collect per-instance / per-frame dynamic object annotations."""
        # Upstream av2 Cuboid drops track_uuid. Read IDs from the same feather
        # rows used by CuboidList.from_feather, without patching the SDK.
        paths = list(self.load_dir.glob(f"*/{log_id}/annotations.feather"))
        if len(paths) != 1:
            raise ValueError(f"Expected one annotations.feather for {log_id}, found {len(paths)}")
        table = pd.read_feather(paths[0])
        tracks_by_time = {
            int(timestamp): rows["track_uuid"].astype(str).tolist()
            for timestamp, rows in table.groupby("timestamp_ns", sort=False)
        }
        instances_info, frame_instances = {}, {}
        for frame_idx, lidar_idx in enumerate(lidar_indices):
            datum = self.av2loader[lidar_idx]
            annotations = datum.annotations
            sweep = datum.sweep
            timestamp_city_SE3_ego_dict = datum.timestamp_city_SE3_ego_dict

            track_ids = tracks_by_time.get(int(sweep.timestamp_ns), [])
            if len(track_ids) != len(annotations):
                raise ValueError("AV2 annotation rows and cuboids do not align")
            frame_instances[frame_idx] = []
            for cuboid_idx in range(len(annotations)):
                cuboid = annotations[cuboid_idx]
                track_id, label = track_ids[cuboid_idx], cuboid.category
                if label not in AV2_DYNAMIC_CLASSES:
                    continue
                if track_id not in instances_info:
                    instances_info[track_id] = dict(
                        id=track_id,
                        class_name=label,
                        frame_annotations={
                            "frame_idx": [],
                            "obj_to_world": [],
                            "box_size": [],
                        },
                    )
                o2v = cuboid.dst_SE3_object.transform_matrix
                v2w = timestamp_city_SE3_ego_dict[sweep.timestamp_ns].transform_matrix
                o2w = v2w @ o2v
                dimension = [cuboid.length_m, cuboid.width_m, cuboid.height_m]

                ann = instances_info[track_id]["frame_annotations"]
                ann["frame_idx"].append(frame_idx)
                ann["obj_to_world"].append(o2w.tolist())
                ann["box_size"].append(dimension)
                frame_instances[frame_idx].append(track_id)

        return remap_instances(instances_info, frame_instances)

    def _make_dirs(self, log_id: str):
        base = f"{self.save_dir}/{log_id}"
        if "images" in self.process_keys:
            os.makedirs(f"{base}/images", exist_ok=True)
        if "calib" in self.process_keys:
            os.makedirs(f"{base}/extrinsics", exist_ok=True)
            os.makedirs(f"{base}/intrinsics", exist_ok=True)
        if "pose" in self.process_keys:
            os.makedirs(f"{base}/ego_pose", exist_ok=True)
        if "lidar" in self.process_keys:
            os.makedirs(f"{base}/lidar", exist_ok=True)
        if "dynamic_masks" in self.process_keys:
            os.makedirs(f"{base}/dynamic_masks", exist_ok=True)
        if "objects" in self.process_keys:
            os.makedirs(f"{base}/instances", exist_ok=True)

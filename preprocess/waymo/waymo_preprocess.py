# Acknowledgement:
#   1. https://github.com/open-mmlab/mmdetection3d/blob/main/tools/dataset_converters/waymo_converter.py
#   2. https://github.com/leolyj/DCA-SRSFE/blob/main/data_preprocess/Waymo/generate_flow.py
try:
    from waymo_open_dataset import dataset_pb2
except ImportError:
    raise ImportError(
        "Install the Waymo SDK in a separate preprocessing environment; "
        "see preprocess/preprocessing.md."
    )

import json
import math
import os
from pathlib import Path
from preprocess.utils.selection import read_scene_list

import numpy as np
import tensorflow as tf
from PIL import Image
from tqdm import tqdm
from waymo_open_dataset import label_pb2
from waymo_open_dataset.utils import box_utils
from waymo_open_dataset.utils.frame_utils import parse_range_image_and_camera_projection

from preprocess.utils.instances import remap_instances, write_instances
from preprocess.utils.parallel import track_parallel_progress
from .waymo_utils import (
    parse_range_image_flow_and_camera_projection,
    convert_range_image_to_point_cloud_flow,
    project_vehicle_to_image,
    get_ground_np
)

WAYMO_CLASSES = ['unknown', 'Vehicle', 'Pedestrian', 'Sign', 'Cyclist']
WAYMO_DYNAMIC_CLASSES = ['Vehicle', 'Pedestrian', 'Cyclist']
WAYMO_HUMAN_CLASSES = ['Pedestrian', 'Cyclist']
WAYMO_VEHICLE_CLASSES = ['Vehicle']

class WaymoProcessor:
    """Convert Waymo sensor frames and annotations from TFRecords."""

    def __init__(
        self,
        load_dir,
        save_dir,
        prefix,
        split_file=None,
        process_keys=(
            "images",
            "lidar",
            "calib",
            "pose",
            "dynamic_masks",
            "objects"
        ),
        process_id_list=None,
        workers=64,
    ):
        self.selected_waymo_locations = None
        self.process_id_list = process_id_list
        self.process_keys = process_keys
        print("will process keys: ", self.process_keys)

        # turn on eager execution for older tensorflow versions
        if int(tf.__version__.split(".")[0]) < 2:
            tf.enable_eager_execution()

        # keep the order defined by the official protocol
        self.cam_list = [
            "_FRONT",
            "_FRONT_LEFT",
            "_FRONT_RIGHT",
            "_SIDE_LEFT",
            "_SIDE_RIGHT",
        ]

        self.load_dir = load_dir
        self.save_dir = f"{save_dir}/{prefix}"
        self.workers = int(workers)
        if split_file is None:
            split_file = Path(__file__).parent / "data_list/waymo_train_list.txt"
        training_files = read_scene_list(split_file)
        self.tfrecord_pathnames = [
            f"{self.load_dir}/{f}.tfrecord" for f in training_files
        ]
        if self.process_id_list is not None and any(i < 0 or i >= len(self) for i in self.process_id_list):
            raise ValueError("Waymo scene index outside the TFRecord list")
        self.create_folder()

    def convert(self):
        print("Start converting ...")
        if self.process_id_list is None:
            id_list = range(len(self))
        else:
            id_list = self.process_id_list
        track_parallel_progress(self.convert_one, id_list, self.workers)
        print("\nFinished ...")

    def convert_one(self, file_idx):
        pathname = self.tfrecord_pathnames[file_idx]
        dataset = tf.data.TFRecordDataset(pathname, compression_type="")
        num_frames = sum(1 for _ in dataset)
        for frame_idx, data in enumerate(
            tqdm(dataset, desc=f"File {file_idx}", total=num_frames, dynamic_ncols=True)
        ):
            frame = dataset_pb2.Frame()
            frame.ParseFromString(bytearray(data.numpy()))
            if (
                self.selected_waymo_locations is not None
                and frame.context.stats.location not in self.selected_waymo_locations
            ):
                continue
            if "images" in self.process_keys:
                self.save_image(frame, file_idx, frame_idx)
            if "calib" in self.process_keys:
                self.save_calib(frame, file_idx, frame_idx)
            if "lidar" in self.process_keys:
                self.save_lidar(frame, file_idx, frame_idx)
            if "pose" in self.process_keys:
                self.save_pose(frame, file_idx, frame_idx)
            if "dynamic_masks" in self.process_keys:
                for group in ('all', 'human', 'vehicle'):
                    self.save_dynamic_mask(frame, file_idx, frame_idx, class_valid=group)
            if frame_idx == 0:
                self.save_interested_labels(frame, file_idx)
        if "objects" in self.process_keys:
            instances_info, frame_instances = self.save_objects(dataset)

            object_info_dir = f"{self.save_dir}/{str(file_idx).zfill(3)}/instances"
            write_instances(object_info_dir, instances_info, frame_instances)

    def __len__(self):
        return len(self.tfrecord_pathnames)

    def save_interested_labels(self, frame, file_idx):
        frame_data = {
            "time_of_day": frame.context.stats.time_of_day,
            "location": frame.context.stats.location,
            "weather": frame.context.stats.weather,
        }
        object_counts = {
            label_pb2.Label.Type.Name(x.type): x.count
            for x in frame.context.stats.camera_object_counts
        }
        frame_data.update(object_counts)
        with open(
            f"{self.save_dir}/{str(file_idx).zfill(3)}/frame_info.json",
            "w",
        ) as fp:
            json.dump(frame_data, fp)

    def save_image(self, frame, file_idx, frame_idx):
        for img in frame.images:
            img_path = (
                f"{self.save_dir}/{str(file_idx).zfill(3)}/images/"
                + f"{str(frame_idx).zfill(3)}_{str(img.name - 1)}.jpg"
            )
            with open(img_path, "wb") as fp:
                fp.write(img.image)

    def save_calib(self, frame, file_idx, frame_idx):
        # Bind calibration to the camera enum, not the repeated-field order.
        for camera in frame.context.camera_calibrations:
            camera_idx = int(camera.name) - 1
            if camera_idx not in range(len(self.cam_list)):
                raise ValueError(f"Unknown Waymo camera calibration ID: {camera.name}")
            extrinsic = np.array(camera.extrinsic.transform).reshape(4, 4)
            intrinsic = list(camera.intrinsic)
            np.savetxt(
                f"{self.save_dir}/{str(file_idx).zfill(3)}/extrinsics/"
                + f"{camera_idx}.txt",
                extrinsic,
            )
            np.savetxt(
                f"{self.save_dir}/{str(file_idx).zfill(3)}/intrinsics/"
                + f"{camera_idx}.txt",
                intrinsic,
            )

    def save_lidar(self, frame, file_idx, frame_idx):
        """Store origins, xyz, flow and labels, intensity, elongation and laser IDs."""
        (
            range_images,
            camera_projections,
            _,
            range_image_top_pose,
        ) = parse_range_image_and_camera_projection(frame)

        # https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/protos/segmentation.proto
        if range_image_top_pose is None:
            # the camera only split doesn't contain lidar points.
            return

        # collect first return only
        range_images_flow, _, _ = parse_range_image_flow_and_camera_projection(frame)
        (
            origins,
            points,
            flows,
            cp_points,
            intensity,
            elongation,
            laser_ids,
        ) = convert_range_image_to_point_cloud_flow(
            frame,
            range_images,
            range_images_flow,
            camera_projections,
            range_image_top_pose,
            ri_index=0,
        )
        origins = np.concatenate(origins, axis=0)
        points = np.concatenate(points, axis=0)
        ground_label = get_ground_np(points)
        intensity = np.concatenate(intensity, axis=0)
        elongation = np.concatenate(elongation, axis=0)
        laser_ids = np.concatenate(laser_ids, axis=0)

        # Flow classes: -1 missing, 0 background, 1 vehicle, 2 pedestrian, 3 sign, 4 cyclist.
        flows = np.concatenate(flows, axis=0)

        point_cloud = np.column_stack(
            (
                origins,
                points,
                flows,
                ground_label,
                intensity,
                elongation,
                laser_ids,
            )
        )
        pc_path = (
            f"{self.save_dir}/"
            + f"{str(file_idx).zfill(3)}/lidar/{str(frame_idx).zfill(3)}.bin"
        )
        point_cloud.astype(np.float32).tofile(pc_path)

    def save_pose(self, frame, file_idx, frame_idx):
        """Save the vehicle-to-world transform."""
        pose = np.array(frame.pose.transform).reshape(4, 4)
        np.savetxt(
            f"{self.save_dir}/{str(file_idx).zfill(3)}/ego_pose/"
            + f"{str(frame_idx).zfill(3)}.txt",
            pose,
        )

    def save_dynamic_mask(self, frame, file_idx, frame_idx, class_valid='all'):
        assert class_valid in ['all', 'human', 'vehicle'], "Invalid class valid"
        if class_valid == 'all':
            VALID_CLASSES = WAYMO_DYNAMIC_CLASSES
        elif class_valid == 'human':
            VALID_CLASSES = WAYMO_HUMAN_CLASSES
        elif class_valid == 'vehicle':
            VALID_CLASSES = WAYMO_VEHICLE_CLASSES
        mask_dir = f"{self.save_dir}/{str(file_idx).zfill(3)}/dynamic_masks/{class_valid}"
        if not os.path.exists(mask_dir):
            os.makedirs(mask_dir)

        for img in frame.images:
            img_path = (
                f"{self.save_dir}/{str(file_idx).zfill(3)}/images/"
                + f"{str(frame_idx).zfill(3)}_{str(img.name - 1)}.jpg"
            )
            img_shape = np.array(Image.open(img_path))
            dynamic_mask = np.zeros_like(img_shape, dtype=np.float32)[..., 0]

            filter_available = any(
                [label.num_top_lidar_points_in_box > 0 for label in frame.laser_labels]
            )
            calibration = next(
                cc for cc in frame.context.camera_calibrations if cc.name == img.name
            )
            for label in frame.laser_labels:

                class_name = WAYMO_CLASSES[label.type]
                if class_name not in VALID_CLASSES:
                    continue

                box = label.box
                meta = label.metadata
                speed = np.linalg.norm([meta.speed_x, meta.speed_y])
                if not box.ByteSize():
                    continue  # Filter out labels that do not have a camera_synced_box.
                if (filter_available and not label.num_top_lidar_points_in_box) or (
                    not filter_available and not label.num_lidar_points_in_box
                ):
                    continue  # Filter out likely occluded objects.

                box_coords = np.array(
                    [
                        [
                            box.center_x,
                            box.center_y,
                            box.center_z,
                            box.length,
                            box.width,
                            box.height,
                            box.heading,
                        ]
                    ]
                )
                corners = box_utils.get_upright_3d_box_corners(box_coords)[
                    0
                ].numpy()  # [8, 3]

                projected_corners = project_vehicle_to_image(
                    frame.pose, calibration, corners
                )
                u, v, ok = projected_corners.transpose()
                ok = ok.astype(bool)

                # Keep only boxes with eight valid projected corners.
                if not all(ok):
                    continue

                u = np.clip(u, 0, calibration.width)
                v = np.clip(v, 0, calibration.height)

                if u.max() - u.min() == 0 or v.max() - v.min() == 0:
                    continue

                region = dynamic_mask[int(v.min()):int(v.max()), int(u.min()):int(u.max())]
                np.maximum(region, speed, out=region)

            dynamic_mask = np.clip((dynamic_mask > 1.0) * 255, 0, 255).astype(np.uint8)
            dynamic_mask = Image.fromarray(dynamic_mask, "L")
            dynamic_mask_path = os.path.join(mask_dir, f"{str(frame_idx).zfill(3)}_{str(img.name - 1)}.png")
            dynamic_mask.save(dynamic_mask_path)

    def save_objects(self, dataset):
        instances_info, frame_instances = {}, {}

        for frame_idx, data in enumerate(dataset):
            frame = dataset_pb2.Frame()
            frame.ParseFromString(bytearray(data.numpy()))

            frame_instances[frame_idx] = []
            frame_pose = np.array(frame.pose.transform).reshape(4, 4)
            for label in frame.laser_labels:
                str_id = str(label.id)
                if WAYMO_CLASSES[label.type] not in WAYMO_DYNAMIC_CLASSES:
                    continue

                frame_instances[frame_idx].append(str_id)

                if str_id not in instances_info:
                    instances_info[str_id] = dict(
                        id=label.id,
                        class_name=WAYMO_CLASSES[label.type],
                        frame_annotations={
                            "frame_idx": [],
                            "obj_to_world": [],
                            "box_size": [],
                        }
                    )

                # https://github.com/waymo-research/waymo-open-dataset/blob/master/waymo_open_dataset/label.proto
                box = label.box

                tx, ty, tz = box.center_x, box.center_y, box.center_z

                c = math.cos(box.heading)
                s = math.sin(box.heading)

                # https://github.com/gdlg/simple-waymo-open-dataset-reader/blob/d488196b3ded6574c32fad391467863b948dfd8e/simple_waymo_open_dataset_reader/utils.py#L32
                o2v = np.array([
                    [ c, -s,  0, tx],
                    [ s,  c,  0, ty],
                    [ 0,  0,  1, tz],
                    [ 0,  0,  0,  1]])

                pose = frame_pose @ o2v

                dimension = [box.length, box.width, box.height]

                instances_info[str_id]['frame_annotations']['frame_idx'].append(frame_idx)
                instances_info[str_id]['frame_annotations']['obj_to_world'].append(pose.tolist())
                instances_info[str_id]['frame_annotations']['box_size'].append(dimension)

        return remap_instances(instances_info, frame_instances)

    def create_folder(self):
        if self.process_id_list is None:
            id_list = range(len(self))
        else:
            id_list = self.process_id_list
        for i in id_list:
            if "images" in self.process_keys:
                os.makedirs(f"{self.save_dir}/{str(i).zfill(3)}/images", exist_ok=True)
            if "calib" in self.process_keys:
                os.makedirs(f"{self.save_dir}/{str(i).zfill(3)}/extrinsics", exist_ok=True)
                os.makedirs(f"{self.save_dir}/{str(i).zfill(3)}/intrinsics", exist_ok=True)
            if "pose" in self.process_keys:
                os.makedirs(f"{self.save_dir}/{str(i).zfill(3)}/ego_pose", exist_ok=True)
            if "lidar" in self.process_keys:
                os.makedirs(f"{self.save_dir}/{str(i).zfill(3)}/lidar", exist_ok=True)
            if "dynamic_masks" in self.process_keys:
                os.makedirs(f"{self.save_dir}/{str(i).zfill(3)}/dynamic_masks", exist_ok=True)
            if "objects" in self.process_keys:
                os.makedirs(f"{self.save_dir}/{str(i).zfill(3)}/instances", exist_ok=True)

import math
import os
from glob import glob
import numpy as np
from PIL import Image
from tqdm import tqdm

from pandaset import DataSet as PandaSet, geometry
from pandaset.sequence import Sequence

from preprocess.utils.instances import remap_instances, write_instances
from preprocess.utils.parallel import track_parallel_progress
from preprocess.utils.visualization import color_mapper, dump_3d_bbox_on_image

PANDA_NONRIGID_DYNAMIC_CLASSES = [
    'Pedestrian', 'Pedestrian with Object', 'Bicycle', 'Animals - Other'
]

PANDA_RIGID_DYNAMIC_CLASSES = [
    'Bus', 'Car', 'Emergency Vehicle', 'Medium-sized Truck',
    'Motorcycle', 'Motorized Scooter', 'Other Vehicle - Construction Vehicle', 'Other Vehicle - Pedicab',
    'Other Vehicle - Uncommon', 'Personal Mobility Device', 'Pickup Truck',
    'Semi-truck', 'Train', 'Tram / Subway'
]

PANDA_DYNAMIC_CLASSES = PANDA_NONRIGID_DYNAMIC_CLASSES + PANDA_RIGID_DYNAMIC_CLASSES

class PandaSetProcessor:
    """Convert PandaSet camera views, LiDAR and object annotations."""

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
            "objects"
        ),
        process_id_list=None,
        workers=64,
    ):
        self.process_id_list = process_id_list
        self.process_keys = process_keys
        print("will process keys: ", self.process_keys)

        self.cam_list = (
            "front_camera", "front_left_camera", "front_right_camera",
            "left_camera", "right_camera", "back_camera",
        )

        self.load_dir = load_dir
        self.save_dir = f"{save_dir}"
        self.workers = int(workers)
        available = set(PandaSet(load_dir).sequences())
        if self.process_id_list is None:
            self.process_id_list = sorted(available)
        else:
            self.process_id_list = [str(scene_id).zfill(3) for scene_id in self.process_id_list]
        if not self.process_id_list:
            raise ValueError(f"No PandaSet scenes selected under {load_dir}")
        missing = set(self.process_id_list) - available
        if missing:
            raise ValueError(f"PandaSet scenes not found under {load_dir}: {sorted(missing)}")
        self.create_folder()

    def convert(self):
        print("Start converting ...")
        track_parallel_progress(self.convert_one, self.process_id_list, self.workers)
        print("\nFinished ...")

    def convert_one(self, scene_idx):
        # Keep loaded arrays local to this conversion; the SDK's DataSet cache
        # otherwise retains every completed scene during serial conversion.
        scene_idx = str(scene_idx).zfill(3)
        scene_data = Sequence(os.path.join(self.load_dir, scene_idx))
        # PandaSet SDK versions look for different pickle suffixes.
        for stream in (scene_data.lidar, scene_data.cuboids, scene_data.semseg):
            if stream is not None and not stream._data_structure:
                pattern = os.path.join(stream._directory, "*.pkl")
                stream._data_structure = sorted(glob(pattern) or glob(pattern + ".gz"))
        scene_data.load()
        num_frames = sum(1 for _ in scene_data.timestamps)
        for frame_idx in tqdm(range(num_frames), desc=f"File {scene_idx}", total=num_frames, dynamic_ncols=True):
            if "images" in self.process_keys:
                self.save_image(scene_data, scene_idx, frame_idx)
            if "calib" in self.process_keys:
                self.save_calib(scene_data, scene_idx, frame_idx)
            if "lidar" in self.process_keys:
                self.save_lidar(scene_data, scene_idx, frame_idx)
            if "pose" in self.process_keys:
                self.save_pose(scene_data, scene_idx, frame_idx)
            if "3dbox_vis" in self.process_keys:
                self.visualize_3dbox(scene_data, scene_idx, frame_idx)
            if "dynamic_masks" in self.process_keys:
                for group in ('all', 'human', 'vehicle'):
                    self.save_dynamic_mask(scene_data, scene_idx, frame_idx, class_valid=group)

        if "objects" in self.process_keys:
            instances_info = self.save_objects(scene_data, num_frames)

            # Dual LiDARs may report the same object. Keep the longer track.
            for item in list(instances_info.values()):
                a, b = item["id"], item["sibling_id"]
                if b == '-' or a not in instances_info or b not in instances_info:
                    continue
                left = instances_info[a]["frame_annotations"]["frame_idx"]
                right = instances_info[b]["frame_annotations"]["frame_idx"]
                instances_info.pop(b if len(left) > len(right) else a)

            static_ids = [
                obj["id"] for obj in instances_info.values()
                if all(obj["frame_annotations"]["stationary"])
            ]
            print(f"INFO: {len(static_ids)} static objects removed")
            for static_id in static_ids:
                instances_info.pop(static_id)
            print(f"INFO: Final number of objects: {len(instances_info)}")

            frame_instances = {i: [] for i in range(num_frames)}
            for item in instances_info.values():
                for frame in set(item["frame_annotations"]["frame_idx"]):
                    frame_instances[frame].append(item["id"])

            if "objects_vis" in self.process_keys:
                self.visualize_dynamic_objects(
                    scene_data, scene_idx,
                    instances_info=instances_info,
                    frame_instances=frame_instances
                )

            instances_dir = f"{self.save_dir}/{scene_idx}/instances"
            write_instances(instances_dir, *remap_instances(instances_info, frame_instances))

    def __len__(self):
        return len(self.process_id_list)

    def save_image(self, scene_data: Sequence, scene_idx, frame_idx):
        for idx, cam in enumerate(self.cam_list):
            img_path = (
                f"{self.save_dir}/{str(scene_idx).zfill(3)}/images/"
                + f"{str(frame_idx).zfill(3)}_{str(idx)}.jpg"
            )
            image = scene_data.camera[cam][frame_idx]
            image.save(img_path)

    def save_calib(self, scene_data: Sequence, scene_idx, frame_idx):
        for idx, cam in enumerate(self.cam_list):
            camera = scene_data.camera[cam]
            poses = camera.poses[frame_idx]
            c2w = geometry._heading_position_to_mat(poses['heading'], poses['position'])
            K = camera.intrinsics
            intrinsics = [K.fx, K.fy, K.cx, K.cy, 0.0, 0.0, 0.0, 0.0, 0.0]

            np.savetxt(
                f"{self.save_dir}/{str(scene_idx).zfill(3)}/extrinsics/"
                + f"{str(frame_idx).zfill(3)}_{str(idx)}.txt",
                c2w,
            )
            np.savetxt(
                f"{self.save_dir}/{str(scene_idx).zfill(3)}/intrinsics/"
                + f"{str(idx)}.txt",
                intrinsics,
            )

    def save_lidar(self, scene_data: Sequence, scene_idx, frame_idx):
        """Store ego-frame xyz, intensity and the original LiDAR sensor ID."""
        points = scene_data.lidar[frame_idx].to_numpy()
        pose = scene_data.lidar.poses[frame_idx]
        xyz = geometry.lidar_points_to_ego(points[:, :3], pose)
        cloud = np.column_stack((xyz, points[:, 3], points[:, 5]))
        path = f"{self.save_dir}/{str(scene_idx).zfill(3)}/lidar/{frame_idx:03d}.bin"
        cloud.astype(np.float32).tofile(path)

    def save_pose(self, scene_data: Sequence, scene_idx, frame_idx):
        """Use the LiDAR pose as the ego pose."""
        lidar_poses = scene_data.lidar.poses[frame_idx]
        lidar_to_world = geometry._heading_position_to_mat(lidar_poses['heading'], lidar_poses['position'])

        np.savetxt(
            f"{self.save_dir}/{str(scene_idx).zfill(3)}/ego_pose/"
            + f"{str(frame_idx).zfill(3)}.txt",
            lidar_to_world,
        )

    def visualize_3dbox(self, scene_data: Sequence, scene_idx, frame_idx):
        """Draw all boxes in the same color."""
        for idx, cam in enumerate(self.cam_list):
            img_path = (
                f"{self.save_dir}/{str(scene_idx).zfill(3)}/images/"
                + f"{str(frame_idx).zfill(3)}_{str(idx)}.jpg"
            )
            canvas = np.array(Image.open(img_path))

            camera = scene_data.camera[cam]
            cuboids = scene_data.cuboids[frame_idx]

            lstProj2d = []
            recorded_id = set()
            for _, row in cuboids.iterrows():
                if row["label"] not in PANDA_DYNAMIC_CLASSES or row["stationary"]:
                    continue
                if row["cuboids.sensor_id"] != -1:
                    if row["cuboids.sibling_id"] in recorded_id:
                        continue
                recorded_id.add(row["uuid"])
                box = [
                        row[  "position.x"], row[  "position.y"], row[  "position.z"],
                        row["dimensions.x"], row["dimensions.y"], row["dimensions.z"],
                        row["yaw"]
                    ]
                corners = geometry.center_box_to_corners(box)

                projected_points2d, _, _ = geometry.projection(
                    lidar_points=corners,
                    camera_data=camera[frame_idx],
                    camera_pose=camera.poses[frame_idx],
                    camera_intrinsics=camera.intrinsics,
                    filter_outliers=True
                )
                projected_points2d = projected_points2d.tolist()
                if len(projected_points2d) == 8:
                    lstProj2d.append(projected_points2d)

            lstProj2d = np.asarray(lstProj2d)

            img_plotted = dump_3d_bbox_on_image(coords=lstProj2d, img=canvas, color=(255,0,0))

            img_path = (
                f"{self.save_dir}/{str(scene_idx).zfill(3)}/3dbox_vis/"
                + f"{str(frame_idx).zfill(3)}_{str(idx)}.jpg"
            )
            Image.fromarray(img_plotted).save(img_path)

    def visualize_dynamic_objects(
        self, scene_data: Sequence, scene_idx,
        instances_info: dict, frame_instances: dict
    ):
        """Color boxes by track ID."""
        output_path = f"{self.save_dir}/{str(scene_idx).zfill(3)}/instances/debug_vis"

        num_frames = sum(1 for _ in scene_data.timestamps)
        for frame_idx in range(num_frames):
            for idx, cam in enumerate(self.cam_list):
                img_path = (
                    f"{self.save_dir}/{str(scene_idx).zfill(3)}/images/"
                    + f"{str(frame_idx).zfill(3)}_{str(idx)}.jpg"
                )
                canvas = np.array(Image.open(img_path))

                camera = scene_data.camera[cam]
                if frame_idx in frame_instances:
                    objects = frame_instances[frame_idx]

                    lstProj2d = []
                    color_list = []
                    for obj_id in objects:
                        idx_in_obj = instances_info[obj_id]['frame_annotations']['frame_idx'].index(frame_idx)
                        o2w = instances_info[obj_id]['frame_annotations']['obj_to_world'][idx_in_obj]
                        o2w = np.array(o2w)
                        length, width, height = instances_info[obj_id]['frame_annotations']['box_size'][idx_in_obj]
                        half_dim_x, half_dim_y, half_dim_z = length/2.0, width/2.0, height/2.0
                        corners = np.array(
                            [[half_dim_x, half_dim_y, -half_dim_z],
                             [half_dim_x, -half_dim_y, -half_dim_z],
                             [-half_dim_x, -half_dim_y, -half_dim_z],
                             [-half_dim_x, half_dim_y, -half_dim_z],
                             [half_dim_x, half_dim_y, half_dim_z],
                             [half_dim_x, -half_dim_y, half_dim_z],
                             [-half_dim_x, -half_dim_y, half_dim_z],
                             [-half_dim_x, half_dim_y, half_dim_z]]
                        )
                        corners = (o2w[:3, :3] @ corners.T + o2w[:3, [3]]).T

                        projected_points2d, _, _ = geometry.projection(
                            lidar_points=corners,
                            camera_data=camera[frame_idx],
                            camera_pose=camera.poses[frame_idx],
                            camera_intrinsics=camera.intrinsics,
                            filter_outliers=True
                        )
                        projected_points2d = projected_points2d.tolist()
                        if len(projected_points2d) == 8:
                            lstProj2d.append(projected_points2d)
                            color_list.append(color_mapper(obj_id))

                    lstProj2d = np.asarray(lstProj2d)
                    img_plotted = dump_3d_bbox_on_image(coords=lstProj2d, img=canvas, color=color_list)

                img_path = (
                    f"{output_path}/"
                    + f"{str(frame_idx).zfill(3)}_{str(idx)}.jpg"
                )
                Image.fromarray(img_plotted).save(img_path)

    def save_dynamic_mask(self, scene_data: Sequence, scene_idx, frame_idx, class_valid='all'):
        assert class_valid in ['all', 'human', 'vehicle'], "Invalid class valid"
        if class_valid == 'all':
            VALID_CLASSES = PANDA_DYNAMIC_CLASSES
        elif class_valid == 'human':
            VALID_CLASSES = PANDA_NONRIGID_DYNAMIC_CLASSES
        elif class_valid == 'vehicle':
            VALID_CLASSES = PANDA_RIGID_DYNAMIC_CLASSES
        mask_dir = f"{self.save_dir}/{str(scene_idx).zfill(3)}/dynamic_masks/{class_valid}"
        os.makedirs(mask_dir, exist_ok=True)
        cuboids = scene_data.cuboids[frame_idx]
        for idx, cam in enumerate(self.cam_list):
            camera = scene_data.camera[cam]
            width, height = camera[frame_idx].size
            dynamic_mask = np.zeros((height, width), dtype=np.uint8)
            recorded_id = set()
            for _, row in cuboids.iterrows():
                if row["label"] not in VALID_CLASSES or row["stationary"]:
                    continue
                if row["cuboids.sensor_id"] != -1:
                    if row["cuboids.sibling_id"] in recorded_id:
                        continue
                recorded_id.add(row["uuid"])

                box = [
                        row[  "position.x"], row[  "position.y"], row[  "position.z"],
                        row["dimensions.x"], row["dimensions.y"], row["dimensions.z"],
                        row["yaw"]
                    ]
                corners = geometry.center_box_to_corners(box)

                projected_points2d, _, _ = geometry.projection(
                    lidar_points=corners,
                    camera_data=camera[frame_idx],
                    camera_pose=camera.poses[frame_idx],
                    camera_intrinsics=camera.intrinsics,
                    filter_outliers=True
                )
                # Keep only boxes with eight valid projected corners.
                if len(projected_points2d) != 8:
                    continue
                u, v = projected_points2d[:, :2].astype(np.int32).T
                u = np.clip(u, 0, width)
                v = np.clip(v, 0, height)
                dynamic_mask[v.min():v.max(), u.min():u.max()] = 255
            dynamic_mask_path = os.path.join(mask_dir, f"{str(frame_idx).zfill(3)}_{str(idx)}.png")
            Image.fromarray(dynamic_mask).save(dynamic_mask_path)

    def save_objects(self, scene_data: Sequence, num_frames):
        instances_info = {}

        for frame_idx in range(num_frames):
            cuboids = scene_data.cuboids[frame_idx]
            for _, row in cuboids.iterrows():
                str_id = row["uuid"]
                label = row["label"]
                if label not in PANDA_DYNAMIC_CLASSES:
                    continue

                if str_id not in instances_info:
                    instances_info[str_id] = dict(
                        id=str_id,
                        class_name=row["label"],
                        sibling_id=row["cuboids.sibling_id"],
                        frame_annotations={
                            "frame_idx": [],
                            "obj_to_world": [],
                            "box_size": [],
                            "stationary": [],
                        }
                    )

                tx, ty, tz = row["position.x"], row["position.y"], row["position.z"]

                c = math.cos(row["yaw"])
                s = math.sin(row["yaw"])

                o2w = np.array([
                    [ c, -s,  0, tx],
                    [ s,  c,  0, ty],
                    [ 0,  0,  1, tz],
                    [ 0,  0,  0,  1]])

                dimension = [row["dimensions.x"], row["dimensions.y"], row["dimensions.z"]]

                instances_info[str_id]['frame_annotations']['frame_idx'].append(frame_idx)
                instances_info[str_id]['frame_annotations']['obj_to_world'].append(o2w.tolist())
                instances_info[str_id]['frame_annotations']['box_size'].append(dimension)
                instances_info[str_id]['frame_annotations']['stationary'].append(row["stationary"])

        return instances_info

    def create_folder(self):
        for i in self.process_id_list:
            if "images" in self.process_keys:
                os.makedirs(f"{self.save_dir}/{str(i).zfill(3)}/images", exist_ok=True)
            if "calib" in self.process_keys:
                os.makedirs(f"{self.save_dir}/{str(i).zfill(3)}/extrinsics", exist_ok=True)
                os.makedirs(f"{self.save_dir}/{str(i).zfill(3)}/intrinsics", exist_ok=True)
            if "pose" in self.process_keys:
                os.makedirs(f"{self.save_dir}/{str(i).zfill(3)}/ego_pose", exist_ok=True)
            if "lidar" in self.process_keys:
                os.makedirs(f"{self.save_dir}/{str(i).zfill(3)}/lidar", exist_ok=True)
            if "3dbox_vis" in self.process_keys:
                os.makedirs(f"{self.save_dir}/{str(i).zfill(3)}/3dbox_vis", exist_ok=True)
            if "dynamic_masks" in self.process_keys:
                os.makedirs(f"{self.save_dir}/{str(i).zfill(3)}/dynamic_masks", exist_ok=True)
            if "objects" in self.process_keys:
                os.makedirs(f"{self.save_dir}/{str(i).zfill(3)}/instances", exist_ok=True)
            if "objects_vis" in self.process_keys:
                os.makedirs(f"{self.save_dir}/{str(i).zfill(3)}/instances/debug_vis", exist_ok=True)

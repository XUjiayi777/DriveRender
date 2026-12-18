import os
import shutil
from typing import List

import numpy as np
from PIL import Image
from pyquaternion import Quaternion

from nuscenes.nuscenes import LidarPointCloud, NuScenes
from nuscenes.utils.data_classes import Box
from nuscenes.utils.geometry_utils import view_points

from preprocess.nuscenes import CAMERAS
from preprocess.utils.instances import remap_instances, write_instances
from preprocess.utils.parallel import track_parallel_progress
from preprocess.utils.geometry import get_corners
from preprocess.utils.visualization import color_mapper, dump_3d_bbox_on_image

NUSCENES_NONRIGID_DYNAMIC_CLASSES = [
    'animal',
    'human.pedestrian.adult',
    'human.pedestrian.child',
    'human.pedestrian.construction_worker',
    'human.pedestrian.personal_mobility',
    'human.pedestrian.police_officer',
    'human.pedestrian.stroller',
    'human.pedestrian.wheelchair',
    'vehicle.bicycle',
    'vehicle.motorcycle',
]

NUSCENES_RIGID_DYNAMIC_CLASSES = [
    'vehicle.bus.bendy',
    'vehicle.bus.rigid',
    'vehicle.car',
    'vehicle.construction',
    'vehicle.emergency.ambulance',
    'vehicle.emergency.police',
    'vehicle.trailer',
    'vehicle.truck'
]

NUSCENES_DYNAMIC_CLASSES = NUSCENES_NONRIGID_DYNAMIC_CLASSES + NUSCENES_RIGID_DYNAMIC_CLASSES

MASK_CLASSES = {
    'all': NUSCENES_DYNAMIC_CLASSES,
    'human': NUSCENES_NONRIGID_DYNAMIC_CLASSES,
    'vehicle': NUSCENES_RIGID_DYNAMIC_CLASSES,
}


class NuScenesProcessor:
    """Export 2 Hz keyframes or match nearby sensor samples to denser timestamps."""

    def __init__(
        self,
        load_dir,
        save_dir,
        split='v1.0-mini',
        interpolate_N=0,
        process_keys=(
            "images",
            "lidar",
            "calib",
            "dynamic_masks",
            "objects"
        ),
        process_id_list=None,
        workers=64,
    ):
        self.process_id_list = process_id_list
        self.process_keys = process_keys
        print("will process keys: ", self.process_keys)
        self.interpolate_N = interpolate_N
        if not 0 <= self.interpolate_N <= 4:
            raise ValueError("interpolate_N must be between 0 and 4")
        if self.interpolate_N:
            print(f"We will interpolate {self.interpolate_N} frames between keyframes.")

        self.cam_list = CAMERAS
        self.lidar_list = ['LIDAR_TOP']

        post_fix = f"_{(interpolate_N+1)*2}Hz" if interpolate_N > 0 else ""
        save_dir = save_dir.rstrip(os.sep) + post_fix
        self.save_dir = os.path.join(save_dir, split.split('-')[-1])
        self.workers = int(workers)
        self.nusc = NuScenes(
            version=split, dataroot=load_dir, verbose=True
        )
        if self.process_id_list is None:
            self.process_id_list = list(range(len(self.nusc.scene)))
        if any(i < 0 or i >= len(self.nusc.scene) for i in self.process_id_list):
            raise ValueError("nuScenes scene index outside this SDK version")
        self.create_folder()

    def convert(self):
        print("Start converting ...")
        if self.interpolate_N > 0:
            convert_fn = self.convert_one_interpolated
        else:
            convert_fn = self.convert_one
        track_parallel_progress(convert_fn, self.process_id_list, self.workers)
        print("\nFinished ...")

    def convert_one(self, scene_idx):
        self._convert_scene(scene_idx, self.nusc.scene[scene_idx], None)

    def convert_one_interpolated(self, scene_idx):
        scene = self.nusc.scene[scene_idx]
        times = self.get_keyframe_timestamps(scene)
        timestamps = self.get_interpolated_timestamps(times, self.interpolate_N)
        self._convert_scene(scene_idx, scene, np.asarray(timestamps, dtype=np.int64))

    def _convert_scene(self, scene_idx, scene, timestamps):
        for key, save in (('images', self.save_image), ('calib', self.save_calib), ('lidar', self.save_lidar)):
            if key in self.process_keys:
                save(scene, scene_idx, timestamps)
                print(f"Processed {key} for scene {scene_idx:03d}")

        instances = None
        if 'objects' in self.process_keys:
            instances, frames = self.save_objects(scene)
            if timestamps is not None:
                instances, frames = self.interpolate_boxes(instances)
            write_instances(f"{self.save_dir}/{scene_idx:03d}/instances", instances, frames)
            if 'objects_vis' in self.process_keys:
                self.visualize_dynamic_objects(scene, scene_idx, instances, frames, timestamps)

        if 'dynamic_masks' in self.process_keys:
            for group in MASK_CLASSES:
                if timestamps is None:
                    self.save_dynamic_mask(scene, scene_idx, group)
                elif instances is not None:
                    self.save_dynamic_mask_interpolated(scene, scene_idx, timestamps, instances, group)

    def __len__(self):
        return len(self.process_id_list)

    def _keyframes(self, scene_data):
        token = scene_data['first_sample_token']
        while token:
            sample = self.nusc.get('sample', token)
            yield sample
            if token == scene_data['last_sample_token']:
                break
            token = sample['next']

    def get_keyframe_timestamps(self, scene_data):
        return [sample['timestamp'] for sample in self._keyframes(scene_data)]

    def get_interpolated_timestamps(self, keyframe_timestamps: List[int], N):
        timestamps = []
        for start, end in zip(keyframe_timestamps, keyframe_timestamps[1:]):
            step = (end - start) / (N + 1)
            timestamps.append(start)
            timestamps.extend(int(start + j * step) for j in range(1, N + 1))
        timestamps.append(keyframe_timestamps[-1])
        return timestamps

    def _sensor_tokens(self, scene_data, channel, timestamps):
        samples = self._keyframes(scene_data)
        if timestamps is None:
            return [sample['data'][channel] for sample in samples]

        token = next(samples)['data'][channel]
        times, tokens = [], []
        while token:
            data = self.nusc.get('sample_data', token)
            times.append(data['timestamp'])
            tokens.append(data['token'])
            token = data['next']
        times = np.asarray(times, dtype=np.int64)
        return [tokens[np.argmin(np.abs(times - t))] for t in timestamps]

    def find_cloest_lidar_tokens(self, scene_data, timestamps):
        return self._sensor_tokens(scene_data, self.lidar_list[0], timestamps)

    def find_closest_img_tokens(self, scene_data, timestamps, cam_name):
        return self._sensor_tokens(scene_data, cam_name, timestamps)

    def _camera_frames(self, scene_data, timestamps):
        tokens = [
            self.find_closest_img_tokens(scene_data, timestamps, camera)
            for camera in self.cam_list
        ]
        for frame_idx, frame in enumerate(zip(*tokens)):
            for cam_idx, token in enumerate(frame):
                yield frame_idx, cam_idx, self.nusc.get('sample_data', token)

    @staticmethod
    def _transform(record):
        matrix = np.eye(4)
        matrix[:3, :3] = Quaternion(record['rotation']).rotation_matrix
        matrix[:3, 3] = record['translation']
        return matrix

    def _sensor_pose(self, data):
        calib = self.nusc.get('calibrated_sensor', data['calibrated_sensor_token'])
        ego = self.nusc.get('ego_pose', data['ego_pose_token'])
        return self._transform(ego) @ self._transform(calib), calib

    def save_image(self, scene_data, scene_idx, timestamps=None):
        root = f"{self.save_dir}/{str(scene_idx).zfill(3)}/images"
        for frame, cam, data in self._camera_frames(scene_data, timestamps):
            source = os.path.join(self.nusc.dataroot, data['filename'])
            shutil.copyfile(source, f"{root}/{frame:03d}_{cam}.jpg")

    def save_image_interpolated(self, scene_data, scene_idx, timestamps):
        self.save_image(scene_data, scene_idx, timestamps)

    def save_calib(self, scene_data, scene_idx, timestamps=None):
        root = f"{self.save_dir}/{str(scene_idx).zfill(3)}"
        for frame, cam, data in self._camera_frames(scene_data, timestamps):
            pose, calib = self._sensor_pose(data)
            np.savetxt(f"{root}/extrinsics/{frame:03d}_{cam}.txt", pose)
            k = np.asarray(calib['camera_intrinsic'])
            params = [k[0, 0], k[1, 1], k[0, 2], k[1, 2], 0., 0., 0., 0., 0.]
            np.savetxt(f"{root}/intrinsics/{cam}.txt", params)

    def save_calib_interpolated(self, scene_data, scene_idx, timestamps):
        self.save_calib(scene_data, scene_idx, timestamps)

    def save_lidar(self, scene_data, scene_idx, timestamps=None):
        root = f"{self.save_dir}/{str(scene_idx).zfill(3)}"
        tokens = self.find_cloest_lidar_tokens(scene_data, timestamps)
        for frame, token in enumerate(tokens):
            data = self.nusc.get('sample_data', token)
            cloud = LidarPointCloud.from_file(os.path.join(self.nusc.dataroot, data['filename']))
            # Keep points in the sensor frame and store the world transform separately.
            cloud.points.T.astype(np.float32).tofile(f"{root}/lidar/{frame:03d}.bin")
            pose, _ = self._sensor_pose(data)
            np.savetxt(f"{root}/lidar_pose/{frame:03d}.txt", pose)

    def save_lidar_interpolated(self, scene_data, scene_idx, timestamps):
        self.save_lidar(scene_data, scene_idx, timestamps)

    def save_dynamic_mask(self, scene_data, scene_idx, class_valid='all'):
        classes = MASK_CLASSES[class_valid]
        for frame, sample in enumerate(self._keyframes(scene_data)):
            annotations = [self.nusc.get('sample_annotation', token) for token in sample['anns']]
            boxes = [
                Box(ann['translation'], ann['size'], Quaternion(ann['rotation']))
                for ann in annotations if ann['category_name'] in classes
            ]
            for cam, name in enumerate(self.cam_list):
                data = self.nusc.get('sample_data', sample['data'][name])
                self._write_mask(scene_idx, frame, cam, data, boxes, class_valid)

    def save_dynamic_mask_interpolated(self, scene_data, scene_idx, timestamps, instances_info, class_valid='all'):
        classes = MASK_CLASSES[class_valid]
        by_frame = {}
        for obj in instances_info.values():
            if obj['class_name'] not in classes:
                continue
            ann = obj['frame_annotations']
            for frame, pose, size in zip(ann['frame_idx'], ann['obj_to_world'], ann['box_size']):
                matrix = np.asarray(pose)
                length, width, height = size
                box = Box(matrix[:3, 3], [width, length, height], Quaternion(matrix=matrix[:3, :3]))
                by_frame.setdefault(frame, []).append(box)
        for frame, cam, data in self._camera_frames(scene_data, timestamps):
            self._write_mask(scene_idx, frame, cam, data, by_frame.get(frame, ()), class_valid)

    def _write_mask(self, scene_idx, frame, cam, data, boxes, group):
        root = f"{self.save_dir}/{scene_idx:03d}"
        with Image.open(f"{root}/images/{frame:03d}_{cam}.jpg") as image:
            width, height = image.size
        mask = np.zeros((height, width), dtype=np.uint8)
        calib = self.nusc.get('calibrated_sensor', data['calibrated_sensor_token'])
        ego = self.nusc.get('ego_pose', data['ego_pose_token'])
        intrinsic = np.asarray(calib['camera_intrinsic'])
        for world_box in boxes:
            # The SDK transforms boxes in place. Each camera needs the original world pose.
            box = world_box.copy()
            for record in (ego, calib):
                box.translate(-np.array(record['translation']))
                box.rotate(Quaternion(record['rotation']).inverse)
            corners = box.corners()
            if not np.all(corners[2] > 0.1):
                continue
            pixels = view_points(corners, intrinsic, normalize=True)[:2].astype(np.int32)
            u = np.clip(pixels[0], 0, width - 1)
            v = np.clip(pixels[1], 0, height - 1)
            mask[v.min():v.max(), u.min():u.max()] = 255
        Image.fromarray(mask).save(f"{root}/dynamic_masks/{group}/{frame:03d}_{cam}.png")

    def save_objects(self, scene_data):
        instances, frames = {}, {}
        for i, sample in enumerate(self._keyframes(scene_data)):
            frames[i] = []
            for token in sample['anns']:
                ann = self.nusc.get('sample_annotation', token)
                if ann['category_name'] not in NUSCENES_DYNAMIC_CLASSES:
                    continue
                key = ann['instance_token']
                frames[i].append(key)
                if key not in instances:
                    instances[key] = {
                        'id': key,
                        'class_name': ann['category_name'],
                        'frame_annotations': {'frame_idx': [], 'obj_to_world': [], 'box_size': []},
                    }
                track = instances[key]['frame_annotations']
                track['frame_idx'].append(i * (self.interpolate_N + 1))
                track['obj_to_world'].append(self._transform(ann).tolist())
                width, length, height = ann['size']
                track['box_size'].append([length, width, height])
        return remap_instances(instances, frames)

    def interpolate_boxes(self, instances_info):
        """Interpolate object positions and sizes between keyframes."""
        new_instances_info = {}
        new_frame_instances = {}

        for obj_id, obj_info in instances_info.items():
            frame_annotations = obj_info['frame_annotations']
            keyframe_indices = frame_annotations['frame_idx']
            obj_to_world_list = frame_annotations['obj_to_world']
            box_size_list = frame_annotations['box_size']

            new_frame_idx = []
            new_obj_to_world = []
            new_box_size = []

            for i in range(len(keyframe_indices) - 1):
                start_frame = keyframe_indices[i]
                start_transform = np.array(obj_to_world_list[i])
                end_transform = np.array(obj_to_world_list[i + 1])
                start_quat = Quaternion(matrix=start_transform[:3, :3])
                end_quat = Quaternion(matrix=end_transform[:3, :3])
                start_size = np.array(box_size_list[i])
                end_size = np.array(box_size_list[i + 1])

                for j in range(self.interpolate_N + 1):
                    t = j / (self.interpolate_N + 1)
                    current_frame = start_frame + j

                    translation = (1 - t) * start_transform[:3, 3] + t * end_transform[:3, 3]

                    current_quat = Quaternion.slerp(start_quat, end_quat, t)

                    current_transform = np.eye(4)
                    current_transform[:3, :3] = current_quat.rotation_matrix
                    current_transform[:3, 3] = translation

                    current_size = (1 - t) * start_size + t * end_size

                    new_frame_idx.append(current_frame)
                    new_obj_to_world.append(current_transform.tolist())
                    new_box_size.append(current_size.tolist())

            new_frame_idx.append(keyframe_indices[-1])
            new_obj_to_world.append(obj_to_world_list[-1])
            new_box_size.append(box_size_list[-1])

            new_instances_info[obj_id] = {
                'id': obj_info['id'],
                'class_name': obj_info['class_name'],
                'frame_annotations': {
                    'frame_idx': new_frame_idx,
                    'obj_to_world': new_obj_to_world,
                    'box_size': new_box_size,
                }
            }

            for frame in new_frame_idx:
                if frame not in new_frame_instances:
                    new_frame_instances[frame] = []
                new_frame_instances[frame].append(obj_id)

        return new_instances_info, new_frame_instances

    def visualize_dynamic_objects_interpolated(self, scene_data, scene_idx, timestamps, instances_info, frame_instances):
        self.visualize_dynamic_objects(scene_data, scene_idx, instances_info, frame_instances, timestamps)

    def visualize_dynamic_objects(self, scene_data, scene_idx, instances_info, frame_instances, timestamps=None):
        root = f"{self.save_dir}/{scene_idx:03d}"
        for frame, cam, data in self._camera_frames(scene_data, timestamps):
            name = f"{frame:03d}_{cam}.jpg"
            with Image.open(f"{root}/images/{name}") as image:
                canvas = np.array(image)
            calib = self.nusc.get('calibrated_sensor', data['calibrated_sensor_token'])
            ego = self.nusc.get('ego_pose', data['ego_pose_token'])
            intrinsic = np.asarray(calib['camera_intrinsic'])
            boxes, colors = [], []
            for key in frame_instances.get(frame, []):
                track = instances_info[key]['frame_annotations']
                i = track['frame_idx'].index(frame)
                pose = np.asarray(track['obj_to_world'][i])
                corners = pose[:3, :3] @ get_corners(*track['box_size'][i]) + pose[:3, 3:4]
                for record in (ego, calib):
                    corners = corners - np.asarray(record['translation'])[:, None]
                    corners = Quaternion(record['rotation']).inverse.rotation_matrix @ corners
                if not np.all(corners[2] > 0.1):
                    continue
                xy = view_points(corners, intrinsic, normalize=True)[:2].T
                if np.all((xy >= 0) & (xy < canvas.shape[1::-1])):
                    boxes.append(xy)
                    colors.append(color_mapper(str(key)))
            if boxes:
                canvas = dump_3d_bbox_on_image(coords=np.asarray(boxes), img=canvas, color=colors)
            Image.fromarray(canvas).save(f"{root}/instances/debug_vis/{name}")

    def create_folder(self):
        folders = []
        if 'images' in self.process_keys:
            folders.append('images')
        if 'calib' in self.process_keys:
            folders.extend(('extrinsics', 'intrinsics'))
        if 'lidar' in self.process_keys:
            folders.extend(('lidar', 'lidar_pose'))
        if 'dynamic_masks' in self.process_keys:
            folders.extend(f"dynamic_masks/{group}" for group in MASK_CLASSES)
        if 'objects' in self.process_keys:
            folders.append('instances')
            if 'objects_vis' in self.process_keys:
                folders.append('instances/debug_vis')
        for i in self.process_id_list:
            for folder in folders:
                os.makedirs(f"{self.save_dir}/{i:03d}/{folder}", exist_ok=True)

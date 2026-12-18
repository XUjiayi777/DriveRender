"""Convert raw Waymo, nuScenes, Argoverse 2 and PandaSet sensor data."""
import argparse
from importlib import import_module
from pathlib import Path

from .utils.selection import LIST_ROOT, select_scene_ids

PROCESSORS = {
    'waymo': ('waymo.waymo_preprocess', 'WaymoProcessor'),
    'nuscenes': ('nuscenes.nuscenes_preprocess', 'NuScenesProcessor'),
    'argoverse': ('argoverse.argoverse_preprocess', 'ArgoVerseProcessor'),
    'pandaset': ('pandaset.pandaset_preprocess', 'PandaSetProcessor'),
}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=[*PROCESSORS, 'argoverse2'])
    parser.add_argument('--data_root', required=True, type=Path)
    parser.add_argument('--target_dir', required=True, type=Path)
    parser.add_argument('--split', help='Waymo output split or nuScenes SDK version')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--scene_ids', nargs='+', help='Numeric indices; AV2 also accepts log UUIDs')
    parser.add_argument('--split_file', type=Path, help='Scene list; for Waymo, TFRecord stem list')
    parser.add_argument('--start_idx', type=int, default=0)
    parser.add_argument('--num_scenes', type=int, help='Default: all scenes in the selected list/version')
    parser.add_argument('--interpolate_N', type=int, default=0, choices=range(5))
    parser.add_argument('--process_keys', nargs='+', default=[
        'images', 'lidar', 'calib', 'pose', 'objects', 'dynamic_masks'],
        choices=['images', 'lidar', 'calib', 'pose', 'objects', 'dynamic_masks',
                 'objects_vis', '3dbox_vis'])
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.dataset == 'argoverse2':
        args.dataset = 'argoverse'
    if args.workers < 1 or args.start_idx < 0 or (args.num_scenes is not None and args.num_scenes < 1):
        parser.error('workers/num_scenes must be positive; start_idx must be nonnegative')
    if args.interpolate_N and args.dataset != 'nuscenes':
        parser.error('--interpolate_N is only supported for nuScenes')
    if not args.data_root.is_dir():
        parser.error(f'Raw data directory does not exist: {args.data_root}')
    keys = set(args.process_keys)
    if '3dbox_vis' in keys and args.dataset != 'pandaset':
        parser.error('3dbox_vis is only supported for PandaSet')
    if 'objects_vis' in keys and args.dataset not in {'pandaset', 'nuscenes'}:
        parser.error('objects_vis is only supported for PandaSet and nuScenes')
    if keys & {'dynamic_masks', 'objects_vis', '3dbox_vis'} and 'images' not in keys:
        parser.error('Masks and visualizations require images in --process_keys')
    if 'objects_vis' in keys and 'objects' not in keys:
        parser.error('objects_vis requires objects in --process_keys')
    if args.dataset == 'nuscenes':
        if 'pose' in keys and not keys & {'calib', 'lidar'}:
            parser.error('nuScenes poses are exported with calib or lidar; include one in --process_keys')
        args.split = args.split or 'v1.0-trainval'
        if args.split not in {'v1.0-mini', 'v1.0-trainval', 'v1.0-test'}:
            parser.error('nuScenes --split must be v1.0-mini, v1.0-trainval or v1.0-test')
        if args.split == 'v1.0-test' and keys & {'objects', 'dynamic_masks', 'objects_vis'}:
            parser.error('nuScenes test has no annotations; use --process_keys images lidar calib pose')
        if args.interpolate_N and 'dynamic_masks' in keys and 'objects' not in keys:
            args.process_keys.append('objects')
    elif args.dataset == 'waymo':
        args.split = args.split or 'training'
        if args.split_file is None:
            name = 'waymo_val_list.txt' if args.split == 'validation' else 'waymo_train_list.txt'
            if args.split not in {'training', 'validation'}:
                parser.error('Provide --split_file for other Waymo splits')
            args.split_file = LIST_ROOT / 'waymo/data_list' / name
    try:
        ids = select_scene_ids(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    module_name, class_name = PROCESSORS[args.dataset]
    try:
        processor_type = getattr(import_module(f'preprocess.{module_name}'), class_name)
    except ImportError as error:
        parser.error(f'Cannot load {args.dataset} SDK: {error}. See preprocess/preprocessing.md for dependencies.')
    kwargs = dict(load_dir=str(args.data_root), save_dir=str(args.target_dir),
                  process_keys=args.process_keys, process_id_list=ids, workers=args.workers)
    if args.dataset == 'waymo':
        kwargs.update(prefix=args.split, split_file=args.split_file)
    elif args.dataset == 'nuscenes':
        kwargs.update(split=args.split, interpolate_N=args.interpolate_N)
    processor_type(**kwargs).convert()

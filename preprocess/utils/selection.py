"""Scene-list parsing shared by the command line and Waymo converter."""
from pathlib import Path

LIST_ROOT = Path(__file__).resolve().parents[1]


def read_scene_list(path):
    """Read plain IDs or first-column CSV IDs; ignore blank/comment/header lines."""
    entries = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        value = line.split(',')[0].strip()
        if value.lower() in {'scene_id', 'log_id', 'segment', 'seg_name'}:
            continue
        entries.append(value)
    if not entries:
        raise ValueError(f"No scenes found in {path}")
    if len(entries) != len(set(entries)):
        raise ValueError(f"Duplicate scene IDs in {path}")
    return entries


def select_scene_ids(args):
    if args.scene_ids is not None:
        selected = args.scene_ids
    else:
        # Waymo's split file maps indices to TFRecord stems, not scene IDs.
        selected = None
        if args.split_file and args.dataset != 'waymo':
            selected = read_scene_list(args.split_file)
        elif args.dataset == 'pandaset':
            # PandaSet starts at 001 and skips some sequence numbers.
            selected = read_scene_list(LIST_ROOT / 'pandaset/data_list/pandaset_scenes.txt')
        if args.start_idx and args.num_scenes is None:
            raise ValueError('--start_idx requires --num_scenes')
        if args.num_scenes is not None:
            end = args.start_idx + args.num_scenes
            selected = (list(range(args.start_idx, end)) if selected is None
                        else selected[args.start_idx:end])
    if selected is not None:
        if args.dataset == 'pandaset':
            selected = [str(int(x)).zfill(3) for x in selected]
        elif args.dataset in {'waymo', 'nuscenes'}:
            selected = [int(x) for x in selected]
        if any(str(x).startswith('-') for x in selected):
            raise ValueError('Scene indices must be nonnegative')
        if not selected or len(selected) != len(set(selected)):
            raise ValueError('Scene selection must be nonempty and contain no duplicates')
    return selected

"""Import the complete Waymo M4 videos displayed by Driving View Lab on port 8765."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np


CAPTIONS = {
    '001': 'Residential street',
    '025': 'Wide urban intersection',
    '074': 'Palm-lined junction',
    '087': 'Freeway traffic',
    '093': 'Sunlit boulevard',
    '123': 'Dusk intersection',
    '139': 'Palm-lined residential street',
    '155': 'Suburban bus stop',
    '178': 'Tree-lined boulevard',
    '183': 'Divided urban avenue',
}
ORIGINAL_IDS = ['view-1', 'view-2', 'view-3', 'view-waymo022-smooth', 'view-waymo050']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(lab, site, ffmpeg):
    # Keep the original examples and preserve the selected gallery order on export.
    scene_manifest = site / 'tools/driving-example-scenes.json'
    existing = json.loads(scene_manifest.read_text())
    order = [entry['id'] for entry in existing['examples']]
    by_id = {entry['id']: entry for entry in existing['examples']}
    originals = [by_id[key] for key in ORIGINAL_IDS]
    pose_file = site / 'assets/driving-waymo-poses.js'
    existing_poses = json.loads(pose_file.read_text().split('window.waymoDrivingPoses = ', 1)[1].strip().rstrip(';'))
    manifest_file = lab / 'experiments.json'
    manifest = json.loads(manifest_file.read_text())
    run = next(run for run in manifest['runs'] if run['id'] == 'm4')
    settings = json.loads((Path(run['root']) / 'settings.json').read_text())
    assert run['nfe'] == settings['num_inference_steps'] == 4
    assert run['sampler'] == settings['sampler'] == 'dmd'
    media = site / 'assets/driving-demos'
    media.mkdir(parents=True, exist_ok=True)
    entries = []
    routes = {key: existing_poses[key] for key in ORIGINAL_IDS if key in existing_poses}
    for sample in manifest['samples']:
        if sample['scene'] == '152':
            continue  # The original Palm-lined boulevard is retained at the front.
        assert abs(sample['shift']) in (3, 4) and sample['camera'] == 0
        scene, count = sample['scene'], sample['frames']
        direction = 'left' if sample['shift'] < 0 else 'right'
        example = f"view-m4-{scene}-{direction}{abs(sample['shift']):g}m"
        metadata_file = Path(sample['clips']['m4']['source']).parent / 'input_metadata.jsonl'
        records = [json.loads(line) for line in metadata_file.read_text().splitlines() if line.strip()]
        assert len(records) == 1
        record = records[0]
        assert record['scene'] == scene and record['type'] == 'lanechange'
        assert record['num_frames'] == count
        assert Path(record['frames_src']).resolve() == Path(sample['clips']['gt']['source']).resolve()
        cameras_file = Path(record['cameras_npz'])
        with np.load(cameras_file) as data:
            source = data['cam_c2w_src_world'].astype(float)
            target = data['cam_c2w_world'].astype(float)
        assert len(source) == len(target) == count
        separation = np.linalg.norm(target[:, :3, 3] - source[:, :3, 3], axis=1)
        assert np.allclose(separation, abs(sample['shift']), atol=.002)
        # These experiments use a fixed translation throughout the drive. Retain
        # the actual cameras rather than inventing a departure/return animation.
        forward = source[0, :3, 2].copy()
        forward[2] = 0
        forward /= np.linalg.norm(forward)
        up = np.array([0., 0., 1.])
        basis = np.stack([np.cross(forward, up), up, forward])
        origin = source[0, :3, 3]

        def samples(poses):
            return np.round(np.concatenate([(poses[:, :3, 3] - origin) @ basis.T,
                                            poses[:, :3, 2] @ basis.T], axis=1), 5).tolist()

        routes[example] = dict(seconds=sample['duration'], fps=manifest['fps'], units='meters',
                               length=float(np.linalg.norm(np.diff(source[:, :3, 3], axis=0), axis=1).sum()),
                               poses=dict(source=samples(source), ours=samples(target)))
        hashes, original_paths = {}, {}
        for track, method in [('ours', 'm4'), ('source', 'gt')]:
            clip = sample['clips'][method]
            assert clip['frames'] == count and clip['fps'] == 10
            assert clip['duration'] == sample['duration']
            original = lab / clip['url']
            destination = media / f'{example}-{track}.mp4'
            shutil.copy2(original, destination)
            hashes[track] = digest(destination)
            assert hashes[track] == digest(original)
            original_paths[track] = str(original)
        subprocess.run([str(ffmpeg), '-v', 'error', '-y', '-ss', '2',
                        '-i', str(media / f'{example}-ours.mp4'), '-frames:v', '1',
                        '-update', '1', str(media / f'{example}.jpg')], check=True)
        entries.append(dict(id=example, scene=scene, title=CAPTIONS[scene],
                            frames=count, fps=manifest['fps'], duration_s=sample['duration'],
                            shift_m=sample['shift'], sample_id=sample['id'],
                            media_source=original_paths, inference_source=sample['clips']['m4']['source'],
                            camera_poses=str(cameras_file), camera_poses_sha256=digest(cameras_file),
                            source_metadata=str(metadata_file), media_sha256=hashes,
                            trajectory_mode='fixed_lateral_translation'))
    (site / 'assets/driving-waymo-poses.js').write_text(
        '// Exact metric source/target cameras used by the Driving View Lab M4 renders.\n'
        '// Each sample: [x, y, z, forwardX, forwardY, forwardZ], at 10 fps.\n'
        'window.waymoDrivingPoses = ' + json.dumps(routes, separators=(',', ':')) + ';\n')
    by_id = {entry['id']: entry for entry in originals + entries}
    ordered = [by_id.pop(key) for key in order if key in by_id]
    ordered.extend(by_id.values())
    scene_manifest.write_text(json.dumps(
        dict(dataset='Waymo validation', section='viewpoints',
             source_gallery='http://localhost:8765/#experiment-section',
             source_manifest=str(manifest_file), source_manifest_sha256=digest(manifest_file),
             inference=dict(model='14B', num_inference_steps=4, sampler='dmd',
                            checkpoint=run['checkpoint'], seed=run['seed'], scope='Ten appended 8765 M4 examples'),
             ordering=existing['ordering'],
             continuity='Original five examples retained; appended M4/GT videos copied byte-for-byte from the 8765 gallery.',
             presentation='Each thumbnail has a short scene caption only.',
             examples=ordered), indent=2) + '\n')
    print(f'Imported {len(entries)} complete Waymo M4/GT pairs and their metric camera poses.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lab-root', type=Path, required=True, help='Driving View Lab dist directory')
    parser.add_argument('--site-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--ffmpeg-bin', type=Path, required=True)
    args = parser.parse_args()
    export(args.lab_root.resolve(), args.site_root.resolve(), args.ffmpeg_bin.resolve())

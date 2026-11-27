"""Add completed nuScenes lane-hold runs to the local long-horizon gallery.

Shows only completed lane-hold examples with titles and durations.
Usage: python tools/export_nuscenes_lanehold_examples.py RUN_ROOT
"""
import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import make_smoothing_spline

ROOT = Path(__file__).resolve().parents[1]
IDS = {
    'sunny_boulevard': ('long-nuscenes-sunny-lane-hold-m4', 'Sunny boulevard'),
    'urban_flyover': ('long-nuscenes-city-lane-hold-m4', 'City avenue beneath flyover'),
    'rainy_downtown': ('long-nuscenes-rainy-downtown-hold', 'Rainy downtown'),
}
RUN_OVERRIDES = {
    'rainy_downtown': ROOT.parent / 'Vista4Driving/results_infer/nuscenes_replacements_14b4_20261126/rainy_downtown',
}


def export(run_root):
    pose_file = ROOT / 'assets/driving-nuscenes-long-poses.js'
    routes = json.loads(pose_file.read_text().split('window.nuscenesLongDrivingPoses = ', 1)[1].rstrip(';\n'))
    manifest_file = ROOT / 'tools/long-horizon-scenes.json'
    manifest = json.loads(manifest_file.read_text())
    media = ROOT / 'assets/driving-demos'
    cards, entries = [], []
    for name, (example, title) in IDS.items():
        out = RUN_OVERRIDES.get(name, run_root / name)
        if not all((out / f'{track}.timing.json').exists() for track in ('source', 'ours')):
            continue
        settings = json.loads((out / 'settings.json').read_text())
        duration = round(settings['duration_s'], 6)
        time = np.array(settings['timestamps_s'])
        count = settings['frames']
        timing = {track: json.loads((out / f'{track}.timing.json').read_text()) for track in ('source', 'ours')}
        assert all(t['frames'] == count and abs(t['duration_s'] - duration) < .001 for t in timing.values())
        path_file = out / 'selected_hold_path.npz'
        if not path_file.exists():
            path_file = out / 'camera_path.npz'
        with np.load(path_file) as data:
            source, target = data['source_cam_c2w'].astype(float), data['cam_c2w'].astype(float)
            if 'timestamps_s' in data:
                assert np.allclose(time, data['timestamps_s'])
        with np.load(out / 'cache/cameras.npz') as data:
            assert str(data['units']) == 'meters'
            anchor = data['cam_c2w_world'][0].astype(float)
        source, target = anchor @ source, anchor @ target
        assert len(source) == len(target) == len(time) == count
        forward = source[0, :3, 2].copy()
        forward[2] = 0
        forward /= np.linalg.norm(forward)
        up = np.array([0., 0., 1.])
        basis = np.stack([np.cross(forward, up), up, forward])
        origin = source[0, :3, 3]

        def samples(poses):
            return np.round(np.concatenate([(poses[:, :3, 3] - origin) @ basis.T,
                                             poses[:, :3, 2] @ basis.T], axis=1), 5).tolist()

        display = source.copy()
        for axis in range(3):
            display[:, axis, 3] = make_smoothing_spline(time, source[:, axis, 3], lam=.1)(time)
            display[:, axis, 2] = make_smoothing_spline(time, source[:, axis, 2], lam=.1)(time)
        display[:, :3, 2] /= np.linalg.norm(display[:, :3, 2], axis=1)[:, None]
        routes[example] = dict(seconds=duration, fps=settings['fps'], timestamps=time.tolist(),
                               length=round(float(np.linalg.norm(np.diff(source[:, :3, 3], axis=0), axis=1).sum()), 3),
                               poses=dict(source=samples(source), ours=samples(target)),
                               displayPoses=dict(source=samples(display)), smoothInterpolation=True)
        hashes = {}
        for track in ('source', 'ours'):
            src = out / f'{track}.mp4'
            dst = media / f'{example}-{track}.mp4'
            digest = hashlib.sha256(src.read_bytes()).hexdigest()
            if not dst.exists() or hashlib.sha256(dst.read_bytes()).hexdigest() != digest:
                shutil.copyfile(src, dst)
            hashes[track] = digest
        thumbnail_index = int(np.argmin(abs(time - 3)))
        with Image.open(out / 'cache/frames_src' / f'{thumbnail_index:06d}.png') as frame:
            frame.convert('RGB').resize((416, 240)).save(media / f'{example}.jpg', quality=90)
        start, end = settings['lane_change_seconds']
        duration_label = f'{duration:.2f}'.rstrip('0').rstrip('.')
        cards.append(f'''        <button type="button" class="thumb" data-example="{example}" data-duration="{duration}" data-stop-at-end aria-pressed="false">
          <span class="thumb-img"><img src="assets/driving-demos/{example}.jpg" alt="" loading="lazy"><span class="thumb-duration">{duration_label} s</span></span>
          <span class="thumb-title">{title}</span>
        </button>
''')
        provenance = json.loads((out / 'input/provenance.json').read_text())
        entries.append(dict(id=example, title=title, dataset='nuScenes', run=os.path.relpath(out, ROOT),
                            frames=count, duration_s=duration, source_names=settings.get('source_names', provenance['source_names']),
                            source_scenes=settings['source_scenes'], lane_change_seconds=[start, end],
                            lateral_right_m=settings['lateral_right_m'], return_seconds=None,
                            trajectory_mode=settings['trajectory_mode'], checkpoint=settings['checkpoint'],
                            num_inference_steps=settings.get('num_inference_steps', 4),
                            confidence_filter_enabled=settings.get('confidence_filter_enabled'),
                            camera_trajectory_sha256=settings['trajectory_sha256'],
                            timing='VFR; one frame per native CAM_FRONT record, internal generation padding removed',
                            maximum_media_pts_error_s=max(t['maximum_pts_error_s'] for t in timing.values()),
                            media_sha256=hashes))
    if not entries:
        raise SystemExit('No completed, packaged examples yet')
    pose_file.write_text('// Actual metric source/target cameras; native per-frame timestamps.\n'
                         'window.nuscenesLongDrivingPoses = ' + json.dumps(routes, separators=(',', ':')) + ';\n')
    manifest['examples'] = entries
    manifest['dataset'] = 'nuScenes lane-change-and-hold sequences'
    manifest['continuity'] = 'Unique source frames retained at native speed and native CAM_FRONT timestamps.'
    manifest['inference'] = '14B DMD, 4 steps; checkpoint recorded per example; continuous drive with rolling self history; one lane change followed by holding the adjacent lane.'
    manifest_file.write_text(json.dumps(manifest, indent=2) + '\n')
    page = ROOT / 'index.html'
    html = page.read_text()
    html = html.replace('<!-- <a href="#long-horizon" data-sections="long-horizon">Long Horizon</a> -->',
                        '<a href="#long-horizon" data-sections="long-horizon">Long Horizon</a>')
    before, section = html.split('  <section class="rv-section driving-section" id="long-horizon"', 1)
    section, after = section.split('  </section>', 1)
    section = section.replace(' aria-labelledby="long-horizon-title" hidden>', ' aria-labelledby="long-horizon-title">')
    section = re.sub(r'<p class="case-caption">.*?</p>',
                     '<p class="case-caption">Compare the input video with DriveRender along extended driving trajectories that change once into an adjacent lane and stay there through the end.</p>', section, count=1)
    section = re.sub(r'        <button[^>]*data-example="[^"]+".*?</button>\n', '', section, flags=re.S)
    marker = 'aria-label="Choose a Long Horizon Video Generation example">\n'
    section = section.replace(marker, marker + ''.join(cards).replace('aria-pressed="false"', 'aria-pressed="true"', 1), 1)
    section = section.replace('<figcaption>Source view</figcaption>', '<figcaption>Input video</figcaption>')
    section = section.replace('aria-label="Source view"', 'aria-label="Input video"')
    section = re.sub(r'<span class="demo-time" aria-label="Playback time">.*?</span>',
                     f'<span class="demo-time" aria-label="Playback time"><input class="demo-jump" type="number" min="0" max="{entries[0]["duration_s"]:g}" step="0.1" value="0.0" inputmode="decimal" aria-label="Jump to time in seconds" title="Enter seconds and press Enter" disabled><span class="demo-total">/ {entries[0]["duration_s"]:g} s</span></span>', section, count=1) if 'class="demo-jump"' not in section else section
    html = before + '  <section class="rv-section driving-section" id="long-horizon"' + section + '  </section>' + after
    version = hashlib.sha256(pose_file.read_bytes()).hexdigest()[:12]
    html = re.sub(r'driving-nuscenes-long-poses.js\?v=[^"\s]+', 'driving-nuscenes-long-poses.js?v=' + version, html)
    page.write_text(html)
    print(json.dumps([dict(id=e['id'], frames=e['frames'], seconds=e['duration_s']) for e in entries], indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_root', type=Path)
    export(parser.parse_args().run_root.resolve())

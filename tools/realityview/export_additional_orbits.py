#!/usr/bin/env python3
"""Export matched-model Waymo orbits and five synchronized Waymo cameras."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from export_waymo152_orbit import CAMERAS, FRAMES, FPS, probe, poster

PAGE = Path(__file__).resolve().parents[2]
RUN = 'results_infer/realityview_two_orbits_cfg1_20261126'
RAW = Path('/mnt/public-data-a1/shared/public/data-gen/data/vista4d_driving/waymo_processed/validation')
MODELS = {'14b4': ('14b_m4', 4), '14b1': ('14b_m1', 1), '13b4': ('13b_m4', 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vista-root', type=Path, required=True)
    parser.add_argument('--ffmpeg-bin', required=True)
    parser.add_argument('--gt-only', action='store_true')
    parser.add_argument('--scenes', nargs='+', default=['001', '052'])
    parser.add_argument('--run-root', default=RUN)
    parser.add_argument('--models', nargs='+', choices=tuple(MODELS), default=list(MODELS))
    args = parser.parse_args()
    vista = args.vista_root.resolve()
    ffmpeg = args.ffmpeg_bin
    ffprobe = str(Path(ffmpeg).with_name('ffprobe'))
    out = PAGE / 'assets/realityview/orbit'
    font = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    for scene in args.scenes:
        source_root = vista / args.run_root / f'scene_{scene}'
        gt = out / f'waymo{scene}-gt-all.mp4'
        if not gt.exists():
            inputs, filters = [], []
            for i, (camera, label) in enumerate(CAMERAS):
                frames = RAW / scene / 'images'
                assert all((frames / f'{n:03d}_{camera}.jpg').is_file() for n in range(FRAMES))
                inputs += ['-threads', '2', '-framerate', str(FPS), '-start_number', '0', '-i', str(frames / f'%03d_{camera}.jpg')]
                filters.append(
                    f'[{i}:v]scale=416:240:force_original_aspect_ratio=increase:flags=lanczos,crop=416:240,setsar=1,'
                    f"drawtext=fontfile={font}:text='{label}':x=12:y=10:fontsize=27:fontcolor=white:box=1:boxcolor=black@0.68[v{i}]")
            filters += [
                f'color=c=0x172329:s=416x240:r={FPS}:d=19,'
                f"drawtext=fontfile={font}:text='Waymo {scene}':x=(w-text_w)/2:y=87:fontsize=30:fontcolor=white,"
                f"drawtext=fontfile={font}:text='5 source cameras':x=(w-text_w)/2:y=132:fontsize=20:fontcolor=0xC8D8DD[blank]",
                '[v0][v1]hstack=inputs=2[row0]', '[v2][v3]hstack=inputs=2[row1]',
                '[v4][blank]hstack=inputs=2[row2]', '[row0][row1][row2]vstack=inputs=3[out]',
            ]
            subprocess.run([ffmpeg, '-v', 'error', '-y', '-filter_complex_threads', '2', *inputs,
                            '-filter_complex', ';'.join(filters), '-map', '[out]', '-frames:v', str(FRAMES),
                            '-r', str(FPS), '-an', '-c:v', 'libx264', '-threads', '4', '-preset', 'medium',
                            '-crf', '23', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(gt)], check=True)
        probe(gt, 832, 720, ffprobe)
        poster(ffmpeg, gt, gt.with_suffix('.webp'))
        if args.gt_only:
            print('GT exported', scene, flush=True)
            continue
        preparation = json.loads((source_root / 'preparation_manifest.json').read_text())
        conditions = source_root / 'conditions' / scene / 'metadata.jsonl'
        manifest = dict(scene=scene, fps=FPS, frames=FRAMES, source_frame_start=0,
                        condition_metadata=str(conditions.relative_to(vista)),
                        gt=str(RAW / scene / 'images'), gt_video=gt.name,
                        gt_cameras=[dict(id=cam, label=label) for cam, label in CAMERAS],
                        camera_path={k: v for k, v in preparation.items() if k.startswith('camera_')}, models={})
        for key in ('point_cloud_policy', 'segmentation', 'static_point_timestamps_per_frame',
                    'static_temporal_fusion', 'dynamic_point_timestamps_per_frame',
                    'dynamic_temporal_fusion', 'dynamic_source_frames', 'dynamic_registration'):
            if key in preparation:
                manifest[key] = preparation[key]
        for slug in args.models:
            name, steps = MODELS[slug]
            source = source_root / name / 'generated.mp4'
            command = json.loads((source.parent / 'command.json').read_text())
            value = lambda flag: command[command.index(flag) + 1]
            assert Path(value('--metadata')) == conditions
            assert int(value('--num_inference_steps')) == steps
            assert value('--negative_prompt') == '' and float(value('--cfg_scale')) == 1
            dest = out / f'waymo{scene}-{slug}.mp4'
            shutil.copyfile(source, dest)
            probe(dest, 832, 480, ffprobe)
            poster(ffmpeg, dest, dest.with_suffix('.webp'))
            manifest['models'][dest.stem] = dict(generated=str(source.relative_to(vista)),
                checkpoint=str(Path(value('--checkpoint')).relative_to(vista)), steps=steps,
                prompt=value('--prompt'), negative_prompt='', cfg_scale=1, seed=int(value('--seed')), bytes=dest.stat().st_size)
        assert len({m['prompt'] for m in manifest['models'].values()}) == 1
        assert {m['seed'] for m in manifest['models'].values()} == {0}
        (out / f'source-{scene}.json').write_text(json.dumps(manifest, indent=2) + '\n')
        print('All models exported', scene, flush=True)


if __name__ == '__main__':
    main()

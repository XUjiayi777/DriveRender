#!/usr/bin/env python3
"""Add the native 14B one-step and 1.3B two-step results to current RealityView scenes."""
import argparse
import json
from pathlib import Path
import shutil
from export_waymo152_orbit import probe, poster

PAGE=Path(__file__).resolve().parents[2]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vista-root',type=Path,required=True)
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--ffmpeg-bin',required=True)
    args=parser.parse_args()
    vista=args.vista_root.resolve()
    run=args.run_root if args.run_root.is_absolute() else vista/args.run_root
    plan=json.loads((run/'plan.json').read_text())
    out=PAGE/'assets/realityview/orbit'
    manifests={s:json.loads((out/('source.json' if s=='152' else f'source-{s}.json')).read_text()) for s in plan['scenes']}
    for job in plan['jobs']:
        scene=job['scene'];manifest=manifests[scene]
        destroot=Path(job['command'][job['command'].index('--output_dir')+1])
        source=Path(job['reuse']) if job['reuse'] else destroot/'generated.mp4'
        assert source.is_file() and source.with_name('complete.json').is_file(),source
        cmd=json.loads(source.with_name('command.json').read_text())
        value=lambda flag:cmd[cmd.index(flag)+1]
        assert Path(value('--metadata'))==vista/manifest['condition_metadata']
        assert int(value('--num_inference_steps'))==job['steps']
        baseline=manifest['models'][f'waymo{scene}-14b4']
        assert value('--prompt')==baseline['prompt']
        assert value('--negative_prompt')=='' and float(value('--cfg_scale'))==1 and int(value('--seed'))==0
        slug=f'waymo{scene}-{job["slug"]}'
        dest=out/f'{slug}.mp4'
        shutil.copyfile(source,dest)
        probe(dest,832,480,str(Path(args.ffmpeg_bin).with_name('ffprobe')))
        poster(args.ffmpeg_bin,dest,dest.with_suffix('.webp'))
        record=dict(generated=str(source.relative_to(vista)),checkpoint=str(Path(value('--checkpoint')).relative_to(vista)),
                    steps=job['steps'],prompt=value('--prompt'),negative_prompt='',cfg_scale=1,seed=0,bytes=dest.stat().st_size,
                    inference_command=str(source.with_name('command.json').relative_to(vista)),reused_existing_run=bool(job['reuse']))
        if not job['reuse']:
            audit=json.loads(source.with_name('denoising_audit.json').read_text())
            assert audit['steps_per_window']==job['steps'] and audit['model_calls']==10*job['steps']
            record['denoising_audit']=dict(steps_per_window=audit['steps_per_window'],windows=audit['windows'],
                                         model_calls=audit['model_calls'],scheduler_timesteps=audit['scheduler_timesteps'][:job['steps']])
        manifest['models'][slug]=record
        print(slug,dest.stat().st_size,'reused' if job['reuse'] else 'new',flush=True)
    for scene,manifest in manifests.items():
        path=out/('source.json' if scene=='152' else f'source-{scene}.json')
        path.write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':main()

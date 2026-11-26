#!/usr/bin/env python3
"""Export matching Waymo 152 orbit results and synchronized five-camera GT."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess


PAGE = Path(__file__).resolve().parents[2]
FPS = 10
FRAMES = 190
CONDITIONS = "results_infer/waymo152_ego_10m_6m_pitch15_14b_4step_19s_20261125/conditions/152/metadata.jsonl"
GT_ROOT = "test_data/vis_data/waymo_validation_152_right4/152"
GT_TRAJECTORY = "traj_trans_x+4.0"
CAMERAS = ((1, "Front left"), (0, "Front"), (2, "Front right"),
           (3, "Side left"), (4, "Side right"))
MODELS = {
    "waymo152-14b4": {
        "generated": "results_infer/waymo152_orbit_prompt_refine_cfg1_20261126/14b_m4/generated.mp4",
        "model": "14B DMD, 4 steps, checkpoint step 400",
    },
    "waymo152-14b1": {
        "generated": "results_infer/waymo152_orbit_prompt_refine_cfg1_20261126/14b_m1/generated.mp4",
        "model": "14B DMD, 1 step, checkpoint step 400",
    },
    "waymo152-13b4": {
        "generated": "results_infer/waymo152_orbit_prompt_refine_cfg1_20261126/13b_m4/generated.mp4",
        "model": "1.3B DMD, 4 steps, checkpoint step 2000",
    },
}


def probe(path, width, height, ffprobe):
    result = subprocess.run([
        ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames",
        "-of", "json", str(path),
    ], check=True, capture_output=True, text=True)
    stream = json.loads(result.stdout)["streams"][0]
    actual = (stream["width"], stream["height"], stream["nb_read_frames"], stream["avg_frame_rate"])
    assert actual == (width, height, str(FRAMES), "10/1"), (path, actual)


def poster(ffmpeg, video, output):
    subprocess.run([
        ffmpeg, "-v", "error", "-y", "-i", str(video), "-frames:v", "1",
        "-c:v", "libwebp", "-quality", "80", str(output),
    ], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vista-root", type=Path, required=True)
    parser.add_argument("--ffmpeg-bin", default=shutil.which("ffmpeg") or "ffmpeg")
    parser.add_argument("--allow-missing", action="store_true", help="Export available models while inference runs")
    args = parser.parse_args()
    vista = args.vista_root.resolve()
    ffmpeg = args.ffmpeg_bin
    ffprobe = str(Path(ffmpeg).with_name("ffprobe")) if "/" in ffmpeg else "ffprobe"
    out = PAGE / "assets/realityview/orbit"
    out.mkdir(parents=True, exist_ok=True)
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

    inputs, filters = [], []
    for index, (camera, label) in enumerate(CAMERAS):
        frames = vista / GT_ROOT / f"cam_{camera}" / GT_TRAJECTORY / "frames_src"
        assert all((frames / f"{frame:04d}.jpg").is_file() for frame in range(FRAMES)), frames
        inputs += ["-framerate", str(FPS), "-start_number", "0", "-i", str(frames / "%04d.jpg")]
        filters.append(
            f"[{index}:v]scale=416:240:flags=lanczos,"
            f"drawtext=fontfile={font}:text='{label}':x=12:y=10:fontsize=27:"
            f"fontcolor=white:box=1:boxcolor=black@0.68[v{index}]"
        )
    filters += [
        f"color=c=0x172329:s=416x240:r={FPS}:d=19,"
        f"drawtext=fontfile={font}:text='Waymo 152':x=(w-text_w)/2:y=87:fontsize=30:fontcolor=white,"
        f"drawtext=fontfile={font}:text='5 source cameras':x=(w-text_w)/2:y=132:fontsize=20:fontcolor=0xC8D8DD[blank]",
        "[v0][v1]hstack=inputs=2[row0]",
        "[v2][v3]hstack=inputs=2[row1]",
        "[v4][blank]hstack=inputs=2[row2]",
        "[row0][row1][row2]vstack=inputs=3[out]",
    ]
    gt = out / "waymo152-gt-all.mp4"
    subprocess.run([
        ffmpeg, "-v", "error", "-y", *inputs, "-filter_complex", ";".join(filters),
        "-map", "[out]", "-frames:v", str(FRAMES), "-r", str(FPS), "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(gt),
    ], check=True)
    probe(gt, 832, 720, ffprobe)
    poster(ffmpeg, gt, out / "waymo152-gt-all.webp")

    manifest = {"scene": "152", "fps": FPS, "frames": FRAMES, "source_frame_start": 0,
                "condition_metadata": CONDITIONS, "gt": GT_ROOT, "trajectory": GT_TRAJECTORY,
                "gt_cameras": [{"id": cam, "label": label} for cam, label in CAMERAS],
                "gt_video": gt.name, "models": {}}
    for slug, model in MODELS.items():
        source = vista / model["generated"]
        if not source.is_file() and args.allow_missing:
            print("Missing while inference runs:", source, flush=True)
            continue
        assert source.is_file(), source
        generated = out / f"{slug}.mp4"
        shutil.copyfile(source, generated)
        probe(generated, 832, 480, ffprobe)
        poster(ffmpeg, generated, out / f"{slug}.webp")
        command = json.loads((source.parent / "command.json").read_text())
        metadata = json.loads(Path(command[command.index('--metadata') + 1]).read_text().splitlines()[0])
        canonical = json.loads((vista / CONDITIONS).read_text().splitlines()[0])
        for field in ("frames_pc", "frames_src", "cameras_npz", "masks_npz", "num_frames"):
            assert metadata[field] == canonical[field], (slug, field)
        manifest["models"][slug] = {
            **model, "bytes": generated.stat().st_size,
            "checkpoint": str(Path(command[command.index('--checkpoint') + 1]).relative_to(vista)),
            "steps": int(command[command.index('--num_inference_steps') + 1]),
            "prompt": command[command.index('--prompt') + 1],
            "negative_prompt": command[command.index('--negative_prompt') + 1],
            "cfg_scale": float(command[command.index('--cfg_scale') + 1]),
            "seed": int(command[command.index('--seed') + 1]),
        }
        print(slug, generated.stat().st_size, flush=True)
    records = list(manifest["models"].values())
    assert all(record["cfg_scale"] == 1 and record["negative_prompt"] == "" for record in records)
    assert len({record["prompt"] for record in records}) <= 1, "Models must share the same positive prompt"
    (out / "source.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

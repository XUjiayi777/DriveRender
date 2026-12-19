#!/usr/bin/env python3
"""Encode the generated Waymo views for the RealityView gallery."""

import hashlib
import json
from pathlib import Path
import subprocess


ORBIT = Path(__file__).resolve().parents[2] / "assets/realityview/orbit"


def timestamps(path):
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height:frame=pts_time", "-of", "json", path,
    ])
    info = json.loads(result)
    stream = info["streams"][0]
    if (stream["width"], stream["height"]) != (832, 480):
        raise ValueError(f"Unexpected dimensions for {path}")
    return [float(frame["pts_time"]) for frame in info["frames"]]


def pack(record):
    scene = record["scene"]
    night = scene == "122"
    generated = ORBIT / (f"waymo{scene}-14b4" + ("-left-16s" if night else "") + ".mp4")
    output = ORBIT / f"waymo{scene}-preview.mp4"
    expected = [i / 10 for i in range(record["frames"])]
    if timestamps(generated) != expected:
        raise ValueError(f"Unexpected input timestamps for {scene}")

    subprocess.run([
        "ffmpeg", "-loglevel", "error", "-y", "-i", generated,
        "-map", "0:v:0", "-an", "-c:v", "libx264",
        "-threads", "6", "-preset", "slow", "-crf", "18", "-maxrate", "1800k",
        "-bufsize", "1800k", "-g", "10", "-pix_fmt", "yuv420p", "-movflags", "+faststart", output,
    ], check=True)
    if timestamps(output) != expected:
        raise ValueError(f"Unexpected output timestamps for {scene}")
    record["source_sha256"] = hashlib.sha256(generated.read_bytes()).hexdigest()
    record["preview_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    print(output.name, output.stat().st_size, flush=True)


if __name__ == "__main__":
    manifest = Path(__file__).with_name("gallery.json")
    records = json.loads(manifest.read_text())
    for record in records:
        if record["dataset"] == "Waymo":
            pack(record)
    manifest.write_text(json.dumps(records, indent=2) + "\n")

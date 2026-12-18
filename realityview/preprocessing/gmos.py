import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


def binary_mask(source, size):
    with Image.open(source) as image:
        if image.size != size or image.mode not in ("P", "L"):
            raise ValueError(f"Unexpected indexed mask format in {source}")
        labels = np.asarray(image)
        if labels.max() > 1:
            raise ValueError(f"Expected binary GMOS-S labels in {source}")
        return Image.fromarray(labels * np.uint8(255))


def motion_masks(cfg, scene, count, cameras):
    """Return a complete clip cache, keyed by dataset, split, length and scene."""
    state = dict(
        dataset=cfg.get("dataset", "pandaset"),
        split=cfg.get("split"),
        scene=scene.name,
        frames=count,
        cameras=cameras,
        source="gmos_s",
        stride=1,
        images=str((scene / "images").resolve()),
    )
    root = Path(cfg["output_root"]) / "gmos_s" / str(count)
    dest = root / scene.name
    if dest.exists():
        if json.loads((dest / "complete.json").read_text()) != state:
            raise ValueError(
                f"GMOS-S inputs changed. Use a fresh output_root for {dest}"
            )
        return dest
    script = Path(cfg.get("gmos_repo", "3rdparty/gmos")) / "inference_gmos_s.py"
    ckpt = Path(cfg.get("gmos_weights", "checkpoints/gmos"))
    weights = {
        "--pi3_ckpt": ckpt / "model.safetensors",
        "--sam2_ckpt": ckpt / "sam2.1_hiera_large.pt",
        "--gmos_s_ckpt": ckpt / "gmos-s.pth",
    }
    for path in (script, *weights.values()):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. See 3rdparty/README.md for GMOS-S setup."
            )
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temp:
        work = Path(temp)
        inputs = []
        for c in range(cameras):
            camera = work / f"cam_{c}"
            camera.mkdir()
            inputs.append(camera)
            for t in range(count):
                image = scene / "images" / f"{t:03d}_{c}.jpg"
                (camera / f"{t:06d}.jpg").symlink_to(image.resolve(strict=True))
        print(
            f"GMOS-S {scene.name}: {cameras} cameras, {count} frames each", flush=True
        )
        subprocess.run(
            [
                sys.executable,
                script,
                *(arg for pair in weights.items() for arg in pair),
                "--input_rgb",
                *inputs,
                "--save_dir",
                work,
                "--save_mode",
                "mask",
                "--stride",
                "1",
                "--batch_size",
                str(cfg.get("gmos_batch_size", 4)),
            ],
            check=True,
        )
        masks = work / "masks"
        masks.mkdir()
        for c, camera in enumerate(inputs):
            with Image.open(camera / "000000.jpg") as image:
                size = image.size
            for t in range(count):
                source = work / "frame" / camera.name / f"{t:05d}.png"
                binary_mask(source, size).save(masks / f"{t:03d}_{c}.png")
        (masks / "complete.json").write_text(json.dumps(state, indent=2))
        masks.rename(dest)
    return dest

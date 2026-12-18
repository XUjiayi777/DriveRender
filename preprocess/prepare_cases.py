#!/usr/bin/env python3
"""Copy prepared DriveRender cases into a portable inference-only data bundle."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

from driverender.dataset import inspect_input

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_file(job):
    source, target, root = job
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = sha256(source)
    if target.exists():
        if target.stat().st_size != source.stat().st_size or sha256(target) != expected:
            raise FileExistsError(f"Existing input differs from the source: {target}")
    else:
        partial = target.with_name(target.name + ".partial")
        with source.open("rb") as reader, partial.open("wb") as writer:
            for chunk in iter(lambda: reader.read(1024 * 1024), b""):
                writer.write(chunk)
        if sha256(partial) != expected:
            raise RuntimeError(f"Copy verification failed: {target}")
        partial.replace(target)
    return dict(
        path=target.relative_to(root).as_posix(),
        bytes=target.stat().st_size,
        sha256=expected,
    )


def write_json(path, value):
    content = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() == content:
        return
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(content)
    partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data/waymo_shifts")
    parser.add_argument(
        "--cases",
        nargs="+",
        type=Path,
        default=[ROOT / "examples/shift_3m.json", ROOT / "examples/shift_4m.json"],
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        help="Optionally write separate 3m/4m .tar bundles and checksums",
    )
    args = parser.parse_args()
    source_root, output = args.source_root.resolve(), args.output.resolve()
    if output == source_root or output.is_relative_to(source_root):
        parser.error("--output must be outside --source-root")
    selected = [
        case for path in args.cases for case in json.loads(path.read_text())["cases"]
    ]
    if len({c["id"] for c in selected}) != len(selected):
        parser.error("Case IDs must be unique")
    rows, files = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for case in selected:
            source, target = source_root / case["input_dir"], output / case["input_dir"]
            if not source.resolve().is_relative_to(
                source_root
            ) or not target.resolve().is_relative_to(output):
                raise ValueError(f"Case path escapes the data root: {case['id']}")
            info = inspect_input(source)
            meta = info["meta"]
            if not np.isclose(float(meta["shift_x"]), float(case["shift_m"])):
                raise ValueError(f"Wrong lateral shift for {case['id']}")
            jobs = [
                (image, target / key / image.name, output)
                for key, images in info["paths"].items()
                for image in images
            ]
            for name, key, required in (
                ("masks.npz", "masks", {"shape", "alpha", "dynamic"}),
                (
                    "camera_pose.npz",
                    "cameras",
                    {"cam_c2w_world", "cam_c2w_src_world", "intrinsics"},
                ),
            ):
                path = source / meta.get(key, name)
                with np.load(path, allow_pickle=False) as archive:
                    if set(archive.files) != required:
                        raise ValueError(f"Expected only inference arrays in {path}")
                jobs.append((path, target / name, output))
            case_files = list(pool.map(copy_file, jobs))
            clean_meta = dict(
                project="DriveRender",
                scene=str(case["scene"]),
                camera=int(case["camera"]),
                type="lanechange",
                num_frames=info["num_frames"],
                height=int(meta["height"]),
                width=int(meta["width"]),
                shift_x=float(case["shift_m"]),
                trajectory_frame=meta.get("trajectory_frame", "rig"),
                frames_src="frames_src",
                frames_pc="frames_pc",
                masks="masks.npz",
                cameras="camera_pose.npz",
                prompts=[info["prompt"]],
            )
            meta_path = target / "meta.json"
            if meta_path.exists() and json.loads(meta_path.read_text()) != clean_meta:
                raise FileExistsError(
                    f"Existing inference metadata differs: {meta_path}"
                )
            write_json(meta_path, clean_meta)
            case_files.append(
                dict(
                    path=(target / "meta.json").relative_to(output).as_posix(),
                    bytes=(target / "meta.json").stat().st_size,
                    sha256=sha256(target / "meta.json"),
                )
            )
            inspect_input(target)
            rows.append(dict(case, num_frames=info["num_frames"]))
            files.extend(case_files)
            print(
                f"Prepared {case['id']}: {info['num_frames']} frames, "
                f"{len(case_files)} verified files",
                flush=True,
            )
    files.sort(key=lambda f: f["path"])
    bundles = []
    for metres in sorted({abs(float(c["shift_m"])) for c in rows}):
        group = [c for c in rows if abs(float(c["shift_m"])) == metres]
        prefixes = tuple(c["input_dir"].rstrip("/") + "/" for c in group)
        group_files = [f for f in files if f["path"].startswith(prefixes)]
        name = f"shift_{metres:g}m"
        if args.archive_dir:
            args.archive_dir.mkdir(parents=True, exist_ok=True)
            dest = args.archive_dir / f"driverender_{name}.tar"
            partial = dest.with_suffix(".tar.partial")
            with tarfile.open(partial, "w") as archive:
                for entry in group_files:
                    archive.add(
                        output / entry["path"], arcname="waymo_shifts/" + entry["path"]
                    )
            partial.replace(dest)
            bundles.append(
                dict(
                    filename=dest.name,
                    bytes=dest.stat().st_size,
                    sha256=sha256(dest),
                    case_count=len(group),
                )
            )
            print(f"Packaged {dest.name}: {dest.stat().st_size:,} bytes", flush=True)
    if bundles:
        write_json(
            args.archive_dir / "waymo_shifts_release.json",
            dict(project="DriveRender", bundles=bundles),
        )
    print(f"Prepared {len(rows)} cases at {output}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Install DriveRender and select an optional FlashAttention build for this GPU."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
PIP = [sys.executable, "-m", "pip", "install"]
# FlashAttention v2.8.3 and the CUTLASS commit referenced by its submodule.
SOURCES = (
    (
        "Dao-AILab/flash-attention",
        "refs/tags/v2.8.3",
        "61cd5e91507ad7f04dc7c207d8bc8bfb1e43b56b806e51febbc27faeaee208ba",
    ),
    (
        "NVIDIA/cutlass",
        "dc4817921edda44a549197ff3a9dcf5df0636e7b",
        "f2a3a9df5e6f010c8b02716aa2644a6f071827fafa606fac5f5241cab6a1ab56",
    ),
)


def source_tree(source, work):
    repo, ref, digest = source
    archive = ROOT / ".cache" / "attention" / f"{digest}.tar.gz"
    if not archive.is_file():
        archive.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://codeload.github.com/{repo}/tar.gz/{ref}"
        tmp = work / "source.tar.gz"
        with urlopen(url, timeout=90) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        with tmp.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected SHA-256 for {repo}")
        shutil.copyfile(tmp, archive)
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Invalid source archive: {archive}")
    with tarfile.open(archive) as tar:
        tar.extractall(work, filter="data")
        return work / tar.getnames()[0]


def build_fa3(work, dest, env):
    # Only Wan DiT uses this extension. Its Q/K/V are BF16 with head dimension 128.
    root, cutlass = (source_tree(s, work) for s in SOURCES)
    shutil.copytree(cutlass / "include", root / "csrc/cutlass/include")
    # The release archive has no Git metadata. CUTLASS was verified above.
    setup = root / "hopper/setup.py"
    setup.write_text(
        setup.read_text().replace(
            'subprocess.run(["git", "submodule", "update", "--init", "../csrc/cutlass"])',
            "",
        )
    )
    flags = "BACKWARD PAGEDKV APPENDKV LOCAL SOFTCAP PACKGQA FP16 FP8 VARLEN HDIM64 HDIM96 HDIM192 HDIM256 SM80"
    env.update({f"FLASH_ATTENTION_DISABLE_{f}": "TRUE" for f in flags.split()})
    env["TORCH_CUDA_ARCH_LIST"] = "9.0"
    subprocess.run(
        [sys.executable, "setup.py", "build_ext", "--build-lib", str(dest)],
        cwd=root / "hopper",
        env=env,
        check=True,
    )
    shutil.copy2(root / "hopper/flash_attn_interface.py", dest)


def install_attention(requested):
    import torch
    from driverender.attention import extension_dir, flash_attn, flash_attn_interface

    backend = requested
    if backend == "auto":
        if not torch.cuda.is_available() or not torch.version.cuda:
            print("No NVIDIA GPU visible. Skipping optional FlashAttention build.")
            return
        major, _ = torch.cuda.get_device_capability()
        if major < 8:
            return
        backend = "fa3" if major == 9 else "fa2"
    if (flash_attn_interface if backend == "fa3" else flash_attn) is not None:
        print(f"{backend} is already available.")
        return
    from torch.utils.cpp_extension import CUDA_HOME

    if not CUDA_HOME or not (Path(CUDA_HOME) / "bin/nvcc").is_file():
        raise RuntimeError(
            "CUDA toolkit not found. Set CUDA_HOME to a toolkit with nvcc."
        )
    env = os.environ.copy()
    env.setdefault("MAX_JOBS", "4")
    env["PATH"] = os.pathsep.join((str(Path(CUDA_HOME) / "bin"), env["PATH"]))
    env.setdefault("NVCC_THREADS", "3")
    # Conda's CUDA toolkit keeps headers and libraries under targets/.
    target = Path(CUDA_HOME) / "targets/x86_64-linux"
    for key, folder in (("CPATH", "include"), ("LIBRARY_PATH", "lib")):
        if (target / folder).is_dir():
            env[key] = os.pathsep.join(
                filter(None, (str(target / folder), env.get(key)))
            )
    dest = extension_dir(backend)
    if dest.exists():
        raise RuntimeError(f"Existing {backend} build cannot be imported: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as staging, TemporaryDirectory() as tmp:
        build = Path(staging) / backend
        if backend == "fa3":
            build_fa3(Path(tmp), build, env)
        else:
            subprocess.run(
                [
                    *PIP,
                    "--no-build-isolation",
                    "--no-deps",
                    "--target",
                    str(build),
                    "flash-attn==2.8.3",
                ],
                env=env,
                check=True,
            )
        module = "flash_attn_interface" if backend == "fa3" else "flash_attn"
        subprocess.run(
            [
                sys.executable,
                "-c",
                f"import torch; from {module} import flash_attn_func",
            ],
            cwd=build,
            check=True,
        )
        build.rename(dest)
    print(f"Installed {backend} in {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--attention", choices=("auto", "fa3", "fa2", "sdpa"), default="auto"
    )
    parser.add_argument(
        "--attention-only",
        action="store_true",
        help="Reuse installed base dependencies",
    )
    args = parser.parse_args()
    if not args.attention_only:
        subprocess.run([*PIP, "-r", "requirements.txt"], cwd=ROOT, check=True)
    if args.attention == "sdpa":
        return
    sys.path.insert(0, str(ROOT))
    try:
        install_attention(args.attention)
    except (
        RuntimeError,
        OSError,
        ValueError,
        tarfile.TarError,
        subprocess.CalledProcessError,
    ) as exc:
        if args.attention != "auto":
            raise
        print(
            f"Optional FlashAttention setup failed ({exc}). DriveRender will use an available backend.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()

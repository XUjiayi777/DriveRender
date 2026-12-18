#!/usr/bin/env python3
"""Check NVIDIA CUDA and execute a small BF16 GPU operation before inference."""

from importlib.metadata import version
import sys

import torch


def main():
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}; CUDA runtime: {torch.version.cuda}")
    if torch.version.cuda is None or "ppu" in version("torch").lower():
        raise SystemExit(
            "Install the official NVIDIA CUDA PyTorch wheels with pip install -r requirements.txt."
        )
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is unavailable. Check nvidia-smi, the NVIDIA driver and container GPU access."
        )
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit(
            "This GPU does not support the BF16 execution path used by DriveRender."
        )
    x = torch.ones((32, 32), device="cuda", dtype=torch.bfloat16)
    result = x @ x
    torch.cuda.synchronize()
    assert result[0, 0].item() == 32
    from driverender.loading import load_pipeline  # noqa: F401
    import imageio_ffmpeg

    print(f"FFmpeg: {imageio_ffmpeg.get_ffmpeg_exe()}")
    print("DriveRender imports and NVIDIA BF16 execution passed.")


if __name__ == "__main__":
    main()

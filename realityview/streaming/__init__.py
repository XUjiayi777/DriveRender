"""Windowed RealityView reconstruction and DriveRender generation."""

from time import monotonic


def log(epoch, message):
    print(f"[{monotonic() - epoch:7.1f}s] {message}", flush=True)

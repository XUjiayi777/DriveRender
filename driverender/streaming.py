"""Pixel conversion for Wan's causal video encoder and decoder."""

import numpy as np
import torch


def video_tensor(frames, pipe):
    if not isinstance(frames, np.ndarray):
        frames = np.stack([np.asarray(frame) for frame in frames])
    pixels = torch.from_numpy(np.ascontiguousarray(frames))
    pixels = pixels.to(device=pipe.device, dtype=pipe.torch_dtype, non_blocking=True)
    return (pixels * (2 / 255) - 1).permute(3, 0, 1, 2).unsqueeze(0).contiguous()


def video_frames(decoded):
    pixels = (decoded[0].clamp(-1, 1) + 1) * (255 / 2)
    return pixels.permute(1, 2, 3, 0).to(device="cpu", dtype=torch.uint8).numpy()

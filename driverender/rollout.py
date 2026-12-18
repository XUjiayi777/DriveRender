"""Autoregressive rollout with generated history and optional source references."""

import math
import random

import numpy as np
import torch

from .dataset import FrameSequence
from .streaming import video_frames, video_tensor
from .utils.geometry.camera import get_plucker_embedding


def window_plan(num_frames, window_latents=5, *, pad_last_window=False):
    """Cover the causal VAE head and round the tail to a group or a full window."""
    if num_frames < 1:
        raise ValueError("num_frames must be positive")
    latent_count = math.ceil((num_frames + 3) / 4)
    full, tail = divmod(latent_count, window_latents)
    sizes = [window_latents] * full
    if tail:
        sizes.append(window_latents if pad_last_window else tail)
    windows, start = [], 0
    for size in sizes:
        end = start + size
        windows.append((start, end, 0 if start == 0 else 4 * start - 3, 4 * end - 3))
        start = end
    return windows


def reference_indices(start, end, rng, count=2):
    span = list(range(start, end))
    return span if len(span) <= count else sorted(rng.sample(span, count))


def pad_sample(sample, length):
    for key in ("history_video", "point_cloud_video"):
        frames = sample[key]
        if frames is None:
            continue
        sample[key] = FrameSequence(frames.paths, length=length)
    for key in (
        "target_cam_c2w",
        "source_cam_c2w",
        "target_intrinsics",
        "point_cloud_alpha_mask",
        "point_cloud_motion_mask",
    ):
        array = sample[key]
        if array is None:
            continue
        if len(array) < length:
            sample[key] = np.concatenate(
                [array, np.repeat(array[-1:], length - len(array), axis=0)]
            )


def camera_tokens(pipe, intrinsics, poses, height, width, device):
    return get_plucker_embedding(
        torch.as_tensor(intrinsics[None], dtype=torch.float32, device=device),
        torch.as_tensor(poses[None], dtype=torch.float32, device=device),
        height,
        width,
        height // 16,
        width // 16,
    ).to(device=pipe.device, dtype=pipe.torch_dtype)


def encode_references(pipe, sample, indices, height, width):
    latents = [
        pipe.vae.encode(video_tensor([sample["history_video"][i]], pipe))
        for i in indices
    ]
    rays = camera_tokens(
        pipe,
        sample["target_intrinsics"][indices],
        sample["source_cam_c2w"][indices],
        height,
        width,
        "cpu",
    )
    return torch.cat(latents, dim=2), rays


@torch.inference_mode()
def generate(pipe, sample, prompt, steps, sampler, seed, writer):
    """Stream exactly the input frame count to the caller's video writer."""
    height, width = 480, 832
    frame_count = len(sample["point_cloud_video"])
    # A short final window can introduce color artifacts in reference-free Euler runs.
    windows = window_plan(
        frame_count,
        pad_last_window=sampler == "euler" and sample["history_video"] is None,
    )
    pad_sample(sample, windows[-1][3])
    rng = random.Random(seed)
    # A padded exposure refers to the last real source frame.
    indices = [
        [min(i, frame_count - 1) for i in reference_indices(p0, p1, rng)]
        if sample["history_video"] is not None
        else []
        for _, _, p0, p1 in windows
    ]
    context = pipe.encode_prompt(prompt)
    # References are encoded before opening the PC stream's persistent VAE cache.
    references = [
        encode_references(pipe, sample, picks, height, width) if picks else (None, None)
        for picks in indices
    ]

    def get_window(start, end):
        return (
            sample["point_cloud_video"][start:end],
            sample["point_cloud_alpha_mask"][start:end],
            sample["point_cloud_motion_mask"][start:end],
            sample["target_intrinsics"][start:end],
            sample["target_cam_c2w"][start:end],
        )

    result = generate_windows(
        pipe,
        frame_count,
        windows,
        get_window,
        context,
        steps,
        sampler,
        seed,
        writer,
        references=references,
    )
    result["reference_indices"] = indices
    return result


@torch.inference_mode()
def generate_windows(
    pipe,
    frame_count,
    windows,
    get_window,
    context,
    steps,
    sampler,
    seed,
    writer,
    *,
    references=None,
):
    """Request each padded window on demand, keeping VAE state and history alive."""
    height, width = 480, 832
    history, written = None, 0
    pipe.vae.clear_cache()
    try:
        for index, (_, _, p0, p1) in enumerate(windows):
            first = index == 0
            rgb, alpha, motion, intrinsics, targets = get_window(p0, p1)
            points = pipe.vae.streaming_encode(
                video_tensor(rgb, pipe),
                include_head=first,
            )
            # The first latent covers one frame. All later latents end on every fourth frame.
            poses = slice(0 if first else 3, None, 4)
            camera = camera_tokens(
                pipe,
                intrinsics[poses],
                targets[poses],
                height,
                width,
                pipe.device,
            )
            ref_latents, ref_rays = references[index] if references else (None, None)
            output = pipe(
                points=points,
                alpha=alpha,
                motion=motion,
                history=history,
                camera=camera,
                references=ref_latents,
                reference_camera=ref_rays,
                context=context,
                seed=seed,
                steps=steps,
                sampler=sampler,
            )
            history = output[:, :, -3:]
            decoded = video_frames(pipe.vae.streaming_decode(output))
            if len(decoded) != p1 - p0:
                raise RuntimeError(
                    f"Window {index}: decoded {len(decoded)} frames, expected {p1 - p0}"
                )
            for frame in decoded[: max(0, frame_count - written)]:
                writer.append_data(frame)
                written += 1
            print(
                f"window {index + 1}/{len(windows)}: {written}/{frame_count} frames",
                flush=True,
            )
    finally:
        pipe.vae.clear_cache()
    if written != frame_count:
        raise RuntimeError(f"Generated {written} frames, expected {frame_count}")
    return dict(
        frames=written,
        padded_input_frames=windows[-1][3] - frame_count,
        windows=len(windows),
        denoiser_calls=len(windows) * steps,
        scheduler_timesteps=pipe.scheduler.timesteps.tolist(),
    )

"""Autoregressive rollout with generated history and optional source references."""

import math
import random
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import torch

from .inference_cache import PointCache
from .streaming import video_frames, video_tensor
from .utils.geometry.camera import get_plucker_embedding


def window_plan(num_frames, window_latents=5, *, pad_last_window=False):
    """Cover the causal VAE head and round the tail to a group or a full window."""
    if num_frames < 1:
        raise ValueError("num_frames must be positive")
    if window_latents < 1:
        raise ValueError("window_latents must be positive")
    latent_count = math.ceil((num_frames + 3) / 4)
    windows = []
    for start in range(0, latent_count, window_latents):
        end = start + window_latents
        if not pad_last_window:
            end = min(end, latent_count)
        windows.append((start, end, max(0, 4 * start - 3), 4 * end - 3))
    return windows


def reference_indices(start, end, rng, count=2):
    span = list(range(start, end))
    return span if len(span) <= count else sorted(rng.sample(span, count))


def prepared_window(sample, start, end):
    """Pad only the final window, without copying or modifying the full clip."""
    video = sample["point_cloud_video"]
    frames = [np.asarray(frame) for frame in video[start:end]]
    index = slice(start, end)
    if end > len(video):
        frames.extend([frames[-1]] * (end - len(video)))
        index = np.minimum(np.arange(start, end), len(video) - 1)
    return (
        np.stack(frames),
        sample["point_cloud_alpha_mask"][index],
        sample["point_cloud_motion_mask"][index],
        sample["target_intrinsics"][index],
        sample["target_cam_c2w"][index],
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

    result = generate_windows(
        pipe,
        frame_count,
        windows,
        partial(prepared_window, sample),
        context,
        steps,
        sampler,
        seed,
        writer,
        references=references,
        prefetch=True,
        point_paths=getattr(sample["point_cloud_video"], "paths", None),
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
    prefetch=False,
    point_paths=None,
):
    """Request each padded window on demand, keeping VAE state and history alive."""
    height, width = 480, 832
    history, written = None, 0
    text_kv = pipe.dit.prepare_text(context) if context is not None else None
    cache = (
        PointCache(pipe.point_cache, point_paths, windows)
        if point_paths and pipe.point_cache
        else None
    )
    pipe.vae.clear_cache()
    reader = (
        ThreadPoolExecutor(max_workers=1) if prefetch and len(windows) > 1 else None
    )
    pending = None
    try:
        for index, (z0, z1, p0, p1) in enumerate(windows):
            first = index == 0
            rgb, alpha, motion, intrinsics, targets = (
                pending.result() if pending is not None else get_window(p0, p1)
            )
            if reader is not None and index + 1 < len(windows):
                pending = reader.submit(get_window, *windows[index + 1][2:])
            if cache is not None and cache.latents is not None:
                points = cache.latents[:, :, z0:z1].to(pipe.device).contiguous()
            else:
                points = pipe.vae.streaming_encode(
                    video_tensor(rgb, pipe), include_head=first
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
                text_kv=text_kv,
                seed=seed,
                steps=steps,
                sampler=sampler,
            )
            history = output[:, :, -3:]
            # Keep the full denoising window for conditioning. The causal decoder
            # only needs latent groups that contribute to real output frames.
            valid = min(p1, frame_count) - p0
            head = 3 if first else 0
            groups = (valid + head + 3) // 4
            decoded = pipe.vae.streaming_decode(output[:, :, :groups])
            expected = groups * 4 - head
            if decoded.shape[2] != expected:
                raise RuntimeError(
                    f"Window {index}: decoded {decoded.shape[2]} frames, expected {expected}"
                )
            for frame in video_frames(decoded[:, :, :valid]):
                writer.append_data(frame)
                written += 1
            if cache is not None and cache.latents is None:
                cache.chunks.append(points.cpu())
            print(
                f"window {index + 1}/{len(windows)}: {written}/{frame_count} frames",
                flush=True,
            )
    finally:
        if reader is not None:
            reader.shutdown(cancel_futures=True)
        pipe.vae.clear_cache()
    if written != frame_count:
        raise RuntimeError(f"Generated {written} frames, expected {frame_count}")
    if cache is not None:
        cache.finish()
    return dict(
        frames=written,
        padded_input_frames=windows[-1][3] - frame_count,
        windows=len(windows),
        denoiser_calls=len(windows) * steps,
        scheduler_timesteps=pipe.scheduler.timesteps.tolist(),
    )

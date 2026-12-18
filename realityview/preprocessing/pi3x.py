"""Pi3X depth and confidence for one synchronized multi-camera window."""

import cv2
import numpy as np
from scipy.spatial.distance import pdist


def depth_size(width):
    # Keep the camera aspect ratio to the nearest whole patch.
    return width, round(width * 480 / (832 * 14)) * 14


DEPTH_SIZE = depth_size(504)


def load_model(path, device):
    from pi3.models.pi3x import Pi3X

    return Pi3X.from_pretrained(path, local_files_only=True).to(device).eval()


def resized_intrinsics(intrinsics, width, height, size=DEPTH_SIZE):
    # Pi3X locates the top-left pixel center at (0.5, 0.5).
    k = intrinsics.astype(np.float32)
    k[:, :2, 2] += 0.5
    k[:, 0] *= size[0] / width
    k[:, 1] *= size[1] / height
    return k


def pose_scale(poses, predicted):
    """Recover a window's metric scale from corresponding camera baselines."""
    if predicted.shape != poses.shape or not np.isfinite(predicted).all():
        raise ValueError("Invalid Pi3X camera poses")
    # Pairwise distances are invariant to the model's choice of world frame.
    # Prefer long baselines to reduce sensitivity to camera-center jitter.
    actual = pdist(poses[:, :3, 3])
    if not actual.size or actual.max() < 0.02:
        return 1.0  # Pure rotation gives no scale constraint.
    estimated = pdist(predicted[:, :3, 3])
    keep = (actual >= max(0.02, np.median(actual))) & (estimated > 1e-6)
    if not keep.any():
        raise ValueError("Cannot recover Pi3X scale from collapsed camera centers")
    return float(np.median(actual[keep] / estimated[keep]))


def predict(model, images, poses, intrinsics, *, batch_size=1, size=DEPTH_SIZE):
    """Flatten the results, but keep attention and metric calibration per example."""
    import torch

    if batch_size < 1 or len(images) % batch_size:
        raise ValueError("Each Pi3X example must have the same number of views")
    views = len(images) // batch_size
    grouped_poses = poses.reshape(batch_size, views, 4, 4)
    h, w = images[0].shape[:2]
    k = resized_intrinsics(intrinsics, w, h, size)
    rgb = np.stack(
        [cv2.resize(im, size, interpolation=cv2.INTER_AREA) for im in images]
    )
    device = next(model.parameters()).device
    batch = (
        torch.from_numpy(rgb)
        .permute(0, 3, 1, 2)
        .unflatten(0, (batch_size, views))
        .to(device, dtype=torch.float32)
        / 255
    )
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
        out = model(
            batch,
            intrinsics=torch.from_numpy(k.reshape(batch_size, views, 3, 3)).to(device),
            poses=torch.from_numpy(grouped_poses).to(device, dtype=torch.float32),
            with_prior=True,
        )
    # Pi3X normalizes input translations and estimates its own metric scale.
    predicted = out["camera_poses"].float().cpu().numpy()
    z = out["local_points"][..., 2].float().cpu().numpy()
    for i in range(batch_size):
        z[i] *= pose_scale(grouped_poses[i], predicted[i])
    score = out["conf"][..., 0].float().sigmoid().cpu().numpy()
    k = k.copy()  # Keep the model input in Pi3X pixel coordinates.
    k[:, :2, 2] -= 0.5
    return z.reshape(-1, *z.shape[-2:]), score.reshape(-1, *score.shape[-2:]), k

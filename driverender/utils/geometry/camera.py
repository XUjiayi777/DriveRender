# Adapted from DiffSynth-Studio (Apache-2.0) and AC3D:
# https://github.com/snap-research/ac3d/blob/3c1e29e688f4a6d0f0ad41f1bf75d2eab709dac2/training/controlnet_datasets_camera.py#L111
import torch


def get_plucker_embedding(intrinsics, cam_c2w, height, width, height_dit, width_dit):
    """World-space Plücker rays sampled at the center of each DiT patch."""
    rows, cols = torch.meshgrid(
        torch.arange(height_dit, device=cam_c2w.device, dtype=cam_c2w.dtype),
        torch.arange(width_dit, device=cam_c2w.device, dtype=cam_c2w.dtype),
        indexing="ij",
    )
    u = (cols.flatten() + 0.5) * (width / width_dit)
    v = (rows.flatten() + 0.5) * (height / height_dit)
    fx, fy, cx, cy = intrinsics.chunk(4, dim=-1)
    x, y = (u - cx) / fx, (v - cy) / fy
    directions = torch.stack((x, y, torch.ones_like(x)), dim=-1)
    directions = directions / directions.norm(dim=-1, keepdim=True)
    directions = directions @ cam_c2w[..., :3, :3].transpose(-1, -2)
    origins = cam_c2w[..., :3, 3].unsqueeze(-2).expand_as(directions)
    moments = torch.cross(origins, directions, dim=-1)
    return torch.cat((moments, directions), dim=-1).flatten(1, 2)

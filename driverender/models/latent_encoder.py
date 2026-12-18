# Adapted for DriveRender inference from DiffSynth-Studio (Apache-2.0).
from einops import rearrange
from torch import nn


def patchify(embedding, video):
    patches = embedding(video)
    grid = patches.shape[2:]
    return rearrange(patches, "b c f h w -> b (f h w) c").contiguous(), grid


class PatchEmbedding(nn.Module):
    """Keep the nested convolution name used by the student checkpoints."""

    def __init__(self, base, channels):
        super().__init__()
        self.patch_embedding = nn.Conv3d(
            channels,
            base.out_channels,
            kernel_size=base.kernel_size,
            stride=base.stride,
        )

    def forward(self, video):
        return patchify(self.patch_embedding, video)


class RGBMaskPatchEmbedding(nn.Module):
    def __init__(self, base, mode, mask_channels):
        super().__init__()
        if mode not in ("wan_patch_embed", "wan_patch_embed_frozen", "zero_init"):
            raise ValueError(f"Unsupported patch embedding mode: {mode}")
        self.rgb_patchify = (
            None
            if mode == "wan_patch_embed_frozen"
            else PatchEmbedding(base, base.in_channels)
        )
        self.mask_patchify = (
            PatchEmbedding(base, mask_channels) if mask_channels else None
        )

    def forward(self, base, video, mask=None):
        if self.rgb_patchify is None:
            tokens, grid = patchify(base, video)
        else:
            tokens, grid = self.rgb_patchify(video)
        if self.mask_patchify is not None and mask is not None:
            mask_tokens, mask_grid = self.mask_patchify(mask)
            if grid != mask_grid:
                raise ValueError(
                    f"Mask grid {mask_grid} does not match video grid {grid}"
                )
            tokens = tokens + mask_tokens
        return tokens, grid


class LatentEncoder(nn.Module):
    def __init__(self, base, config):
        super().__init__()
        self.use_motion_mask = config.get("use_motion_mask", True)
        channels = (2 if self.use_motion_mask else 1) * 4 * 8 * 8
        self.source_patch_embedding = RGBMaskPatchEmbedding(
            base,
            config.get("source_init_mode", "wan_patch_embed"),
            channels if config["use_source_masks"] else 0,
        )
        self.point_cloud_patch_embedding = RGBMaskPatchEmbedding(
            base,
            config.get("point_cloud_init_mode", "wan_patch_embed"),
            channels if config["use_point_cloud_masks"] else 0,
        )

    def forward(self, base, x, history, history_mask, point_cloud, point_cloud_mask):
        output, grid = patchify(base, x)
        points, point_grid = self.point_cloud_patch_embedding(
            base, point_cloud, point_cloud_mask
        )
        if point_grid != grid:
            raise ValueError(
                f"Point cloud grid {point_grid} does not match output grid {grid}"
            )
        if history is not None:
            history, source_grid = self.source_patch_embedding(
                base, history, history_mask
            )
            if source_grid[1:] != grid[1:]:
                raise ValueError("History and output must share the same spatial grid")
        return output, history, points, grid

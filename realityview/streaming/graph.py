"""Capture the Pi3X encoder and decoder for a fixed camera rig."""

import torch
from pi3.utils.geometry import get_pixel, se3_inverse


class AllPoses:
    """The decoder tests the count on the host, then broadcasts the mask on device."""

    def __init__(self, poses):
        self.mask = torch.ones(poses.shape[:2], dtype=torch.bool, device=poses.device)

    def sum(self):
        return self.mask.numel()

    def view(self, *shape):
        return self.mask.view(*shape)


class PoseBlock(torch.nn.Module):
    """Receive one precomputed inverse per rig instead of creating CPU constants."""

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x, extrinsics, h, w, ph, pw, attn_mask=None):
        block = self.block
        attn = block.attn(block.norm1(x), extrinsics, h, w, ph, pw, attn_mask=attn_mask)
        return block.ls1(attn) + block.ls2(block.mlp(block.norm2(x)))


class GraphPi3X(torch.nn.Module):
    """Replay on new images and poses. A scene has fixed camera intrinsics."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        model.pose_inject_blk = torch.nn.ModuleList(
            PoseBlock(m) for m in model.pose_inject_blk
        )
        self.graph = None

    def backbone(self):
        model = self.model
        b, n, _, h, w = self.images.shape
        images = (self.images - model.image_mean) / model.image_std
        tokens = model.encoder(images.flatten(0, 1), is_training=True)[
            "x_norm_patchtokens"
        ]
        return model.decode(tokens + self.rays, n, h, w, self.extrinsics, self.mask)

    def capture(self, images, intrinsics, poses):
        b, n, _, h, w = images.shape
        self.images = images.clone()
        self.extrinsics = poses.clone()
        self.mask = AllPoses(poses)
        with torch.autocast("cuda", enabled=False):
            pixels = (
                torch.from_numpy(get_pixel(h, w).T.reshape(h, w, 3))
                .to(images.device)
                .float()
            )
            rays = torch.einsum(
                "bnij,bhwj->bnhwi",
                torch.inverse(intrinsics),
                pixels[None].repeat(b, 1, 1, 1),
            )[..., :2]
        self.rays = self.model.ray_embed(
            rays.reshape(b * n, h, w, 2).permute(0, 3, 1, 2)
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.backbone()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.device(images.device), torch.cuda.graph(self.graph, stream=stream):
            self.output = self.backbone()

    def forward(self, images, *, intrinsics, poses, with_prior):
        b, n, _, h, w = images.shape
        if not with_prior or b != 1 or n < 2:
            raise ValueError("CUDA graph requires one calibrated multi-camera rig")
        # Match Pi3X.encode with all camera priors and no depth prior.
        with torch.autocast("cuda", enabled=False):
            relative = torch.einsum("bij,bnjk->bnik", se3_inverse(poses[:, 0]), poses)
            baseline = relative[:, 1:, :3, 3].norm(dim=-1)
            scale = torch.where(baseline.amax(1) < 0.02, 1.0, baseline.mean(1) + 1e-8)
            relative[..., :3, 3] /= scale[:, None, None]
        extrinsics = se3_inverse(relative)
        if self.graph is None:
            self.capture(images, intrinsics, extrinsics)
        self.images.copy_(images)
        self.extrinsics.copy_(extrinsics)
        self.graph.replay()
        # Leave the SVD-based camera head outside graph capture.
        patch = self.model.patch_size
        return self.model.forward_head(*self.output, b, n, h, w, h // patch, w // patch)

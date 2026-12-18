# Adapted for DriveRender inference from DiffSynth-Studio (Apache-2.0).
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

CACHE_T = 2


class CausalConv3d(nn.Conv3d):
    """3D convolution with temporal padding on the past side only."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.past = 2 * self.padding[0]
        # cuDNN can pad the spatial axes directly. Only time is asymmetric.
        self.padding = (0, *self.padding[1:])

    def forward(self, x, cache_x=None):
        missing = self.past
        if cache_x is not None and missing:
            x = torch.cat((cache_x.to(x.device), x), dim=2)
            missing -= cache_x.shape[2]
        if missing:
            x = F.pad(x, (0, 0, 0, 0, missing, 0))
        return super().forward(x)


def _cached_conv(layer, x, feat_cache, feat_idx):
    """Keep two input frames per convolution, including across one-frame chunks."""
    idx = feat_idx[0]
    previous = feat_cache[idx]
    result = layer(x, previous)
    # Update only after the convolution has consumed the old history. Stable
    # storage lets graph replay advance the same two-frame state each time.
    tail = x[:, :, -CACHE_T:]
    if previous is None:
        feat_cache[idx] = tail.clone()
    elif previous.shape[2] < CACHE_T:
        feat_cache[idx] = (
            torch.cat((previous, tail), dim=2) if tail.shape[2] == 1 else tail.clone()
        )
    elif tail.shape[2] == 1:
        previous[:, :, :1].copy_(previous[:, :, -1:])
        previous[:, :, -1:].copy_(tail)
    else:
        previous.copy_(tail)
    feat_idx[0] += 1
    return result


class RMS_norm(nn.Module):
    def __init__(self, dim, images=True):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones((dim, 1, 1) if images else (dim, 1, 1, 1)))

    def forward(self, x):
        return F.normalize(x, dim=1) * self.scale * self.gamma


class Resample(nn.Module):
    def __init__(self, dim, mode):
        super().__init__()
        self.mode = mode
        if mode in ("upsample2d", "upsample3d"):
            self.resample = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest-exact"),
                nn.Conv2d(dim, dim // 2, 3, padding=1),
            )
            if mode == "upsample3d":
                self.time_conv = CausalConv3d(
                    dim, dim * 2, (3, 1, 1), padding=(1, 0, 0)
                )
        elif mode in ("downsample2d", "downsample3d"):
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2))
            )
            if mode == "downsample3d":
                self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1))
        else:
            raise ValueError(f"Unknown resampling mode: {mode}")

    def forward(self, x, feat_cache, feat_idx):
        if self.mode == "upsample3d":
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = "Rep"
                feat_idx[0] += 1
            else:
                # The first upsampled chunk has no prior temporal features.
                if feat_cache[idx] == "Rep":
                    tail = x[:, :, -CACHE_T:].clone()
                    if tail.shape[2] < CACHE_T:
                        tail = torch.cat([torch.zeros_like(tail), tail], dim=2)
                    x = self.time_conv(x)
                    feat_cache[idx] = tail
                    feat_idx[0] += 1
                else:
                    x = _cached_conv(self.time_conv, x, feat_cache, feat_idx)

                x = rearrange(x, "b (r c) t h w -> b c (t r) h w", r=2).contiguous()
        t = x.shape[2]
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.resample(x)
        x = rearrange(x, "(b t) c h w -> b c t h w", t=t)

        if self.mode == "downsample3d":
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = x[:, :, -1:].clone()
                feat_idx[0] += 1
            else:
                cache_x = x[:, :, -1:]
                x = self.time_conv(torch.cat([feat_cache[idx], x], 2))
                feat_cache[idx].copy_(cache_x)
                feat_idx[0] += 1
        return x


class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()

        self.residual = nn.Sequential(
            RMS_norm(in_dim, images=False),
            nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            nn.Identity(),  # Preserve the final convolution index in Wan checkpoints.
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut = (
            CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()
        )

    def forward(self, x, feat_cache, feat_idx):
        h = self.shortcut(x)
        for layer in self.residual:
            if isinstance(layer, CausalConv3d):
                x = _cached_conv(layer, x, feat_cache, feat_idx)
            else:
                x = layer(x)
        return x + h


class AttentionBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.norm = RMS_norm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        identity = x
        b, c, t, h, w = x.size()
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.norm(x)
        q, k, v = (
            self.to_qkv(x)
            .reshape(b * t, 1, c * 3, -1)
            .permute(0, 1, 3, 2)
            .contiguous()
            .chunk(3, dim=-1)
        )

        x = F.scaled_dot_product_attention(
            q,
            k,
            v,
        )
        x = x.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)

        x = self.proj(x)
        x = rearrange(x, "(b t) c h w-> b c t h w", t=t)
        return x + identity


def _run_layers(x, cache, conv, *groups):
    index = [0]
    x = _cached_conv(conv, x, cache, index)
    for group in groups:
        for layer in group:
            if isinstance(layer, (ResidualBlock, Resample)):
                x = layer(x, cache, index)
            elif isinstance(layer, CausalConv3d):
                x = _cached_conv(layer, x, cache, index)
            else:
                x = layer(x)
    return x


class Encoder3d(nn.Module):
    def __init__(self, dim, z_dim, dim_mult, num_res_blocks, temporal_downsample):
        super().__init__()
        dims = [dim * u for u in (1, *dim_mult)]

        self.conv1 = CausalConv3d(3, dims[0], 3, padding=1)

        downsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            for _ in range(num_res_blocks):
                downsamples.append(ResidualBlock(in_dim, out_dim))
                in_dim = out_dim

            if i != len(dim_mult) - 1:
                mode = "downsample3d" if temporal_downsample[i] else "downsample2d"
                downsamples.append(Resample(out_dim, mode=mode))
        self.downsamples = nn.Sequential(*downsamples)

        self.middle = nn.Sequential(
            ResidualBlock(out_dim, out_dim),
            AttentionBlock(out_dim),
            ResidualBlock(out_dim, out_dim),
        )

        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, z_dim, 3, padding=1),
        )

    def forward(self, x, cache):
        return _run_layers(
            x, cache, self.conv1, self.downsamples, self.middle, self.head
        )


class Decoder3d(nn.Module):
    def __init__(self, dim, z_dim, dim_mult, num_res_blocks, temporal_upsample):
        super().__init__()
        dims = [dim * u for u in (dim_mult[-1], *reversed(dim_mult))]

        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)

        self.middle = nn.Sequential(
            ResidualBlock(dims[0], dims[0]),
            AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0]),
        )

        upsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            if i > 0:
                in_dim = in_dim // 2
            for _ in range(num_res_blocks + 1):
                upsamples.append(ResidualBlock(in_dim, out_dim))
                in_dim = out_dim

            if i != len(dim_mult) - 1:
                mode = "upsample3d" if temporal_upsample[i] else "upsample2d"
                upsamples.append(Resample(out_dim, mode=mode))
        self.upsamples = nn.Sequential(*upsamples)

        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, 3, 3, padding=1),
        )

    def forward(self, x, cache):
        return _run_layers(x, cache, self.conv1, self.middle, self.upsamples, self.head)


def count_conv3d(model):
    return sum(isinstance(layer, CausalConv3d) for layer in model.modules())


class VideoVAE_(nn.Module):
    graph_factory = None

    def __init__(
        self,
        dim=96,
        z_dim=16,
        dim_mult=(1, 2, 4, 4),
        num_res_blocks=2,
        temporal_downsample=(False, True, True),
    ):
        super().__init__()
        self.encoder = Encoder3d(
            dim, z_dim * 2, dim_mult, num_res_blocks, temporal_downsample
        )
        self.conv1 = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.conv2 = CausalConv3d(z_dim, z_dim, 1)
        self.decoder = Decoder3d(
            dim, z_dim, dim_mult, num_res_blocks, temporal_downsample[::-1]
        )

    def encode(self, x, scale):
        self.clear_encode_cache()
        # Whole clips drop incomplete groups after the first frame.
        end = 1 + (x.shape[2] - 1) // 4 * 4
        return self.encode_streaming(x[:, :, :end], scale, include_head=True)

    def decode(self, z, scale):
        self.clear_decode_cache()
        return self.decode_streaming(z, scale)

    def decode_streaming(self, z, scale):
        """Decode one frame for the initial latent and four for each later latent."""
        mean, inv_std = (s.to(z).view(1, -1, 1, 1, 1) for s in scale)
        z = z / inv_std + mean
        frames = [
            self._decode(self.decoder, frame, self._feat_map)
            for frame in self.conv2(z).split(1, dim=2)
        ]
        return torch.cat(frames, dim=2)

    def encode_streaming(self, x, scale, include_head=False):
        """Consume an optional single head frame followed by groups of four."""
        start = 1 if include_head else 0
        if (x.shape[2] - start) % 4 != 0:
            raise ValueError(
                f"encode_streaming needs a multiple of 4 frames after the head; "
                f"got {x.shape[2] - start} (include_head={include_head})."
            )
        chunks = list(x[:, :, start:].split(4, dim=2)) if x.shape[2] > start else []
        if include_head:
            chunks.insert(0, x[:, :, :1])
        outputs = [
            self._encode(self.encoder, chunk, self._enc_feat_map) for chunk in chunks
        ]
        mu, _ = self.conv1(torch.cat(outputs, dim=2)).chunk(2, dim=1)
        mean, inv_std = (s.to(mu).view(1, -1, 1, 1, 1) for s in scale)
        return (mu - mean) * inv_std

    @staticmethod
    def _eager(module, x, cache):
        return module(x, cache)

    def clear_decode_cache(self):
        self._decode = self.graph_factory() if self.graph_factory else self._eager
        self._feat_map = [None] * count_conv3d(self.decoder)

    def clear_encode_cache(self):
        self._encode = self.graph_factory() if self.graph_factory else self._eager
        self._enc_feat_map = [None] * count_conv3d(self.encoder)

    def clear_cache(self):
        # Streaming can interleave independent encoder and decoder states.
        self.clear_decode_cache()
        self.clear_encode_cache()


class WanVideoVAE(nn.Module):
    def __init__(self, dim=96):
        super().__init__()

        mean = [
            -0.7571,
            -0.7089,
            -0.9113,
            0.1075,
            -0.1745,
            0.9653,
            -0.1517,
            1.5508,
            0.4134,
            -0.0715,
            0.5517,
            -0.3632,
            -0.1922,
            -0.9497,
            0.2503,
            -0.2921,
        ]
        std = [
            2.8184,
            1.4541,
            2.3275,
            2.6558,
            1.2196,
            1.7708,
            2.6052,
            2.0743,
            3.2687,
            2.1526,
            2.8652,
            1.5579,
            1.6382,
            1.1253,
            2.8251,
            1.9160,
        ]
        # Move constants once with the VAE, without changing checkpoint keys.
        self.register_buffer("mean", torch.tensor(mean, device="cpu"), persistent=False)
        self.register_buffer(
            "inv_std", torch.tensor(std, device="cpu").reciprocal(), persistent=False
        )
        self.model = VideoVAE_(dim=dim)

    @property
    def scale(self):
        return self.mean, self.inv_std

    def encode(self, video):
        return self.model.encode(video, self.scale)

    def clear_cache(self):
        self.model.clear_cache()

    def streaming_encode(self, video, include_head=False):
        return self.model.encode_streaming(video, self.scale, include_head=include_head)

    def streaming_decode(self, latents):
        return self.model.decode_streaming(latents, self.scale)

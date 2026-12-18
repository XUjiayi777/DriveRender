# Adapted for DriveRender inference from DiffSynth-Studio (Apache-2.0).
import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .latent_encoder import LatentEncoder

try:
    import flash_attn_interface

    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False
try:
    import flash_attn

    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False
try:
    from sageattention import sageattn

    SAGE_ATTN_AVAILABLE = True
except ModuleNotFoundError:
    SAGE_ATTN_AVAILABLE = False
ATTENTION_BACKEND = "auto"


def set_attention_backend(backend="auto"):
    """Select an exact attention backend explicitly for inference."""
    if backend not in ("auto", "fa2", "fa3", "sdpa"):
        raise ValueError(f"Unknown attention backend: {backend}")
    if backend == "fa2" and (not FLASH_ATTN_2_AVAILABLE):
        raise RuntimeError("FA2 was requested, but flash_attn is not installed.")
    if backend == "fa3" and (not FLASH_ATTN_3_AVAILABLE):
        raise RuntimeError(
            "FA3 was requested, but flash_attn_interface is not installed."
        )
    global ATTENTION_BACKEND
    ATTENTION_BACKEND = backend


def get_attention_backend():
    if ATTENTION_BACKEND != "auto":
        return ATTENTION_BACKEND
    if FLASH_ATTN_3_AVAILABLE:
        return "fa3"
    if FLASH_ATTN_2_AVAILABLE:
        return "fa2"
    return "sage" if SAGE_ATTN_AVAILABLE else "sdpa"


def flash_attention(q, k, v, num_heads):
    backend = get_attention_backend()
    if backend in ("fa2", "fa3"):
        q, k, v = (t.unflatten(-1, (num_heads, -1)) for t in (q, k, v))
        fn = (
            flash_attn_interface.flash_attn_func
            if backend == "fa3"
            else flash_attn.flash_attn_func
        )
        x = fn(q, k, v)
        if isinstance(x, tuple):
            x = x[0]
        return x.flatten(2)
    q, k, v = (t.unflatten(-1, (num_heads, -1)).transpose(1, 2) for t in (q, k, v))
    fn = sageattn if backend == "sage" else F.scaled_dot_product_attention
    return fn(q, k, v).transpose(1, 2).flatten(2)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return x * (1 + scale) + shift


def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(
        position.type(torch.float64),
        torch.pow(
            10000,
            -torch.arange(dim // 2, dtype=torch.float64, device=position.device).div(
                dim // 2
            ),
        ),
    )
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    return (f_freqs_cis, h_freqs_cis, w_freqs_cis)


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
    freqs = 1.0 / theta ** (torch.arange(0, dim, 2)[: dim // 2].double() / dim)
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis


def rope_apply(x, freqs, num_heads):
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
    x_out = torch.view_as_complex(
        x.to(torch.float64).reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2)
    )
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-05):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x):
        dtype = x.dtype
        return self.norm(x.float()).to(dtype) * self.weight


class Attention(nn.Module):
    def __init__(self, dim, num_heads, eps):
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

    def forward(self, x, context, freqs=None, cache=None, cache_key=None):
        q = self.norm_q(self.q(x))
        if cache is not None and cache_key in cache:
            k, v = cache[cache_key]
        else:
            k = self.norm_k(self.k(context))
            v = self.v(context)
            if cache is not None:
                cache[cache_key] = (k, v)
        if freqs is not None:
            q = rope_apply(q, freqs, self.num_heads)
            k = rope_apply(k, freqs, self.num_heads)
        return self.o(flash_attention(q, k, v, self.num_heads))


class DiTBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_dim, eps, history_cross_attn):
        super().__init__()
        self.self_attn = Attention(dim, num_heads, eps)
        self.cross_attn = Attention(dim, num_heads, eps)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.cam_encoder = nn.Linear(6, dim)
        self.projector = nn.Linear(dim, dim)
        if history_cross_attn:
            self.history_attn = Attention(dim, num_heads, eps)
            self.norm_history = nn.LayerNorm(dim, eps=eps)

    def forward(self, x, context, t_mod, freqs, camera, memory, cache, index):
        shift, scale, gate, shift_ffn, scale_ffn, gate_ffn = (
            self.modulation + t_mod
        ).chunk(6, dim=1)
        tokens = modulate(self.norm1(x), shift, scale) + self.cam_encoder(camera)
        x = x + gate * self.projector(self.self_attn(tokens, tokens, freqs))
        if context is not None:
            x = x + self.cross_attn(self.norm3(x), context)
        if memory is not None:
            x = x + self.history_attn(
                self.norm_history(x), memory, cache=cache, cache_key=index
            )
        return x + gate_ffn * self.ffn(modulate(self.norm2(x), shift_ffn, scale_ffn))


class Head(nn.Module):
    def __init__(
        self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float
    ):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, t_mod):
        shift, scale = (self.modulation + t_mod).chunk(2, dim=1)
        return self.head(modulate(self.norm(x), shift, scale))


def get_freqs(freqs, grid, history_length, history_in_sequence, references, device):
    """History comes first. Output and point-cloud tokens share time positions."""
    f, h, w = grid
    time, height, width = freqs
    end = history_length + f
    # Independently sampled references start eight positions later, four positions apart.
    positions = [end + 8 + 4 * i for i in range(references)]
    required = positions[-1] + 1 if positions else end
    if required > len(time):
        raise ValueError(
            f"RoPE needs {required} time positions but the table holds {len(time)}"
        )
    current = time[history_length:end]
    blocks = [time[:history_length]] if history_in_sequence else []
    blocks.extend((current, current))
    if positions:
        blocks.append(time[positions])
    temporal = torch.cat(blocks)
    n = len(temporal)
    return (
        torch.cat(
            [
                temporal[:, None, None, :].expand(n, h, w, -1),
                height[None, :h, None, :].expand(n, h, w, -1),
                width[None, None, :w, :].expand(n, h, w, -1),
            ],
            dim=-1,
        )
        .reshape(n * h * w, 1, -1)
        .to(device)
    )


class WanModel(torch.nn.Module):
    def __init__(
        self,
        dim: int,
        in_dim: int,
        ffn_dim: int,
        out_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        patch_size: Tuple[int, int, int],
        num_heads: int,
        num_layers: int,
        config: dict,
    ):
        super().__init__()
        self.dim = dim
        self.freq_dim = freq_dim
        self.patch_size = patch_size
        self.use_history_stream = config.get("use_history_stream", True)
        self.history_cross_attn = config.get("history_cross_attn", False)
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size
        )
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList(
            [
                DiTBlock(dim, num_heads, ffn_dim, eps, self.history_cross_attn)
                for _ in range(num_layers)
            ]
        )
        self.head = Head(dim, out_dim, patch_size, eps)
        with torch.device("cpu"):
            self.freqs = precompute_freqs_cis_3d(dim // num_heads)
        self.latent_encoder = LatentEncoder(
            self.patch_embedding, config["latent_encoder"]
        )
        if self.history_cross_attn:
            self.history_pos_proj = nn.Linear(self.freq_dim, dim)

    def unpatchify(self, x: torch.Tensor, grid_size):
        return rearrange(
            x,
            "b (f h w) (x y z c) -> b c (f x) (h y) (w z)",
            f=grid_size[0],
            h=grid_size[1],
            w=grid_size[2],
            x=self.patch_size[0],
            y=self.patch_size[1],
            z=self.patch_size[2],
        )

    def forward(
        self,
        x,
        timestep,
        context,
        history,
        history_mask,
        points,
        point_mask,
        camera,
        references=None,
        reference_camera=None,
        history_cache=None,
    ):
        t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        if context is not None:
            context = self.text_embedding(context)
        x, history, points, grid = self.latent_encoder(
            self.patch_embedding, x, history, history_mask, points, point_mask
        )
        f, h, w = grid
        hw = h * w
        f_src = f if history is None else history.shape[1] // hw
        history_in_sequence = self.use_history_stream and not self.history_cross_attn
        tokens = [x, points]
        cameras = [camera, camera]
        memory = None
        if history_in_sequence:
            tokens.insert(0, history)
            cameras.insert(0, torch.zeros_like(history[..., :6]))
        elif self.history_cross_attn and history is not None:
            pos = torch.arange(f_src, device=x.device)
            emb = sinusoidal_embedding_1d(self.freq_dim, pos).to(history.dtype)
            memory = (
                history + self.history_pos_proj(emb).repeat_interleave(hw, dim=0)[None]
            )

        n_ref = 0
        if references is not None:
            ref, ref_grid = self.latent_encoder.source_patch_embedding(
                self.patch_embedding, references
            )
            n_ref = ref_grid[0]
            if ref_grid[1:] != grid[1:]:
                raise ValueError(
                    "References and output must share the same spatial grid"
                )
            tokens.append(ref)
            cameras.append(
                reference_camera
                if reference_camera is not None
                else torch.zeros_like(ref[..., :6])
            )

        x = torch.cat(tokens, dim=1)
        camera = torch.cat(cameras, dim=1)
        freqs = get_freqs(self.freqs, grid, f_src, history_in_sequence, n_ref, x.device)
        for i, block in enumerate(self.blocks):
            x = block(x, context, t_mod, freqs, camera, memory, history_cache, i)
        x = self.head(x, t[:, None])
        start = f_src * hw if history_in_sequence else 0
        return self.unpatchify(x[:, start : start + f * hw], grid)

# Adapted for DriveRender inference from DiffSynth-Studio (Apache-2.0).
import math
import warnings
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from ..attention import flash_attn, flash_attn_interface
from .latent_encoder import LatentEncoder, patchify

FLASH_ATTN_3_AVAILABLE = flash_attn_interface is not None
FLASH_ATTN_2_AVAILABLE = flash_attn is not None


def _attention_candidates(device=None):
    if not torch.cuda.is_available() or (
        device is not None and torch.device(device).type != "cuda"
    ):
        return
    major, _ = torch.cuda.get_device_capability(device)
    if major == 9 and FLASH_ATTN_3_AVAILABLE:
        yield "fa3"
    if major >= 8 and FLASH_ATTN_2_AVAILABLE:
        yield "fa2"


def _probe_attention(backend, device):
    # Test both self- and cross-attention before compiling or capturing the DiT.
    with torch.inference_mode():
        q = torch.ones((1, 32, 2, 128), dtype=torch.bfloat16, device=device or "cuda")
        for kv in (q, q[:, :16]):
            output = _flash_kernel(backend, q, kv, kv)
            if not torch.allclose(output, q, atol=0.02, rtol=0):
                raise RuntimeError("BF16 attention returned unexpected values")


def preferred_attention_backend(device=None):
    for backend in _attention_candidates(device):
        try:
            _probe_attention(backend, device)
        except (RuntimeError, TypeError, ValueError, OSError, AssertionError) as error:
            warnings.warn(
                f"Skipping {backend} after BF16 check failed: {error}", stacklevel=2
            )
            continue
        return backend
    return "sdpa"


def resolve_attention_backend(backend="auto", device=None):
    """Select an exact attention backend explicitly for inference."""
    if backend not in ("auto", "fa2", "fa3", "sdpa"):
        raise ValueError(f"Unknown attention backend: {backend}")
    if backend == "fa2" and (not FLASH_ATTN_2_AVAILABLE):
        raise RuntimeError("FA2 was requested, but flash_attn is not installed.")
    if backend == "fa3" and (not FLASH_ATTN_3_AVAILABLE):
        raise RuntimeError(
            "FA3 was requested, but flash_attn_interface is not installed."
        )
    if backend in ("fa2", "fa3"):
        if backend not in _attention_candidates(device):
            raise RuntimeError(f"{backend} does not support the selected device")
        _probe_attention(backend, device)
    return preferred_attention_backend(device) if backend == "auto" else backend


def _flash_kernel(backend, q, k, v):
    module = flash_attn_interface if backend == "fa3" else flash_attn
    result = module.flash_attn_func(q, k, v)
    return result[0] if isinstance(result, tuple) else result


def flash_attention(q, k, v, num_heads, backend):
    if backend in ("fa2", "fa3"):
        q, k, v = (t.unflatten(-1, (num_heads, -1)) for t in (q, k, v))
        return _flash_kernel(backend, q, k, v).flatten(2)
    q, k, v = (t.unflatten(-1, (num_heads, -1)).transpose(1, 2) for t in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)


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
    def __init__(self, dim, num_heads, eps, backend):
        super().__init__()
        self.num_heads = num_heads
        self.backend = backend
        self.rotate_qk = None
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

    def project_kv(self, context):
        return self.norm_k(self.k(context)), self.v(context)

    def forward(
        self, x, context, freqs=None, cache=None, cache_key=None, output_slice=None
    ):
        q = self.norm_q(self.q(x))
        if isinstance(context, tuple):
            k, v = context
        elif cache is not None and cache_key in cache:
            k, v = cache[cache_key]
        else:
            k, v = self.project_kv(context)
            if cache is not None:
                cache[cache_key] = (k, v)
        if freqs is not None and self.rotate_qk is not None:
            q, k = self.rotate_qk(q, k, freqs)
        elif freqs is not None:
            q = rope_apply(q, freqs, self.num_heads)
            k = rope_apply(k, freqs, self.num_heads)
        if output_slice is not None:
            q = q[:, output_slice]
        return self.o(flash_attention(q, k, v, self.num_heads, self.backend))


class DiTBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_dim, eps, history_cross_attn, backend):
        super().__init__()
        self.self_attn = Attention(dim, num_heads, eps, backend)
        self.cross_attn = Attention(dim, num_heads, eps, backend)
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
            self.history_attn = Attention(dim, num_heads, eps, backend)
            self.norm_history = nn.LayerNorm(dim, eps=eps)

    def forward(
        self, x, context, t_mod, freqs, camera, memory, cache, index, output_slice=None
    ):
        shift, scale, gate, shift_ffn, scale_ffn, gate_ffn = (
            self.modulation + t_mod
        ).chunk(6, dim=1)
        tokens = modulate(self.norm1(x), shift, scale) + self.cam_encoder(camera)
        attended = self.self_attn(tokens, tokens, freqs, output_slice=output_slice)
        if output_slice is not None:
            x = x[:, output_slice]
        x = x + gate * self.projector(attended)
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
        attention_backend: str = "sdpa",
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
                DiTBlock(
                    dim,
                    num_heads,
                    ffn_dim,
                    eps,
                    self.history_cross_attn,
                    attention_backend,
                )
                for _ in range(num_layers)
            ]
        )
        self.head = Head(dim, out_dim, patch_size, eps)
        with torch.device("cpu"):
            self.freqs = precompute_freqs_cis_3d(dim // num_heads)
        self._rotary_tables = {}
        self.fused_rope = False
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

    def prepare_text(self, context):
        """One contiguous K/V buffer for the current prompt across all windows."""
        if context is None:
            return None
        context = self.text_embedding(context)
        kv = context.new_empty((len(self.blocks), 2, *context.shape))
        for layer, block in zip(kv, self.blocks, strict=True):
            key, value = block.cross_attn.project_kv(context)
            layer[0].copy_(key)
            layer[1].copy_(value)
        return kv

    def prepare_window(
        self,
        x,
        history,
        history_mask,
        points,
        point_mask,
        camera,
        references=None,
        reference_camera=None,
    ):
        history, points, grid = self.latent_encoder(
            self.patch_embedding, history, history_mask, points, point_mask
        )
        if grid != tuple(
            n // p for n, p in zip(x.shape[2:], self.patch_size, strict=True)
        ):
            raise ValueError("Point cloud and output must share the same grid")
        cameras = [camera, camera]
        if self.use_history_stream and not self.history_cross_attn:
            cameras.insert(0, torch.zeros_like(history[..., :6]))
        elif self.history_cross_attn and history is not None:
            hw = grid[1] * grid[2]
            pos = torch.arange(history.shape[1] // hw, device=x.device)
            emb = sinusoidal_embedding_1d(self.freq_dim, pos).to(history.dtype)
            history = (
                history + self.history_pos_proj(emb).repeat_interleave(hw, dim=0)[None]
            )

        ref = None
        if references is not None:
            ref, ref_grid = self.latent_encoder.source_patch_embedding(
                self.patch_embedding, references
            )
            if ref_grid[1:] != grid[1:]:
                raise ValueError(
                    "References and output must share the same spatial grid"
                )
            cameras.append(
                reference_camera
                if reference_camera is not None
                else torch.zeros_like(ref[..., :6])
            )

        return history, points, torch.cat(cameras, dim=1), ref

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
        window = self.prepare_window(
            x,
            history,
            history_mask,
            points,
            point_mask,
            camera,
            references,
            reference_camera,
        )
        return self.denoise(
            x, timestep, self.prepare_text(context), *window, history_cache
        )

    def denoise(
        self, x, timestep, text_kv, history, points, camera, ref, history_cache=None
    ):
        t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        x, grid = patchify(self.patch_embedding, x)
        f, h, w = grid
        hw = h * w
        f_src = f if history is None else history.shape[1] // hw
        n_ref = 0 if ref is None else ref.shape[1] // hw
        history_in_sequence = self.use_history_stream and not self.history_cross_attn
        memory = history if self.history_cross_attn else None
        tokens = [x, points]
        if history_in_sequence:
            tokens.insert(0, history)
        if ref is not None:
            tokens.append(ref)
        x = torch.cat(tokens, dim=1)
        # Graph replay needs stable GPU addresses, including after a short tail.
        key = (grid, f_src, history_in_sequence, n_ref, x.device, self.fused_rope)
        if key not in self._rotary_tables:
            table = get_freqs(
                self.freqs, grid, f_src, history_in_sequence, n_ref, "cpu"
            )
            if self.fused_rope:
                table = torch.view_as_real(table).flatten(1).float().contiguous()
            self._rotary_tables[key] = table.to(x.device)
        freqs = self._rotary_tables[key]
        # The last block needs all keys and values, but only video queries
        # contribute to the output. Its remaining operations are token-wise.
        start = f_src * hw if history_in_sequence else 0
        output_slice = slice(start, start + f * hw)
        for i, block in enumerate(self.blocks):
            # Only the optional history cache needs a distinct index per layer.
            index = i if history_cache is not None else 0
            context = None if text_kv is None else text_kv[i].unbind(0)
            keep = output_slice if i == len(self.blocks) - 1 else None
            x = block(
                x, context, t_mod, freqs, camera, memory, history_cache, index, keep
            )
        x = self.head(x, t[:, None])
        return self.unpatchify(x, grid)

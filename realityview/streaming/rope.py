"""Cache Pi3X rotary factors for a fixed patch grid, including register tokens."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(
    X, Cos, Sin, Out, B, H, N, sb, sh, sn, D: tl.constexpr, BLOCK: tl.constexpr
):
    # Process adjacent heads together. Pi3X supplies both strided Q/K and
    # contiguous tensors. Write a contiguous result for flash attention.
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < B * H * N * D
    d = idx % D
    h = (idx // D) % H
    n = (idx // (D * H)) % N
    b = idx // (D * H * N)
    base = b * sb + h * sh + n * sn
    factor = (b * N + n) * D + d
    x = tl.load(X + base + d, valid, 0)
    y = tl.load(X + base + (d ^ (D // 4)), valid, 0)
    cos = tl.load(Cos + factor, valid, 0)
    sin = tl.load(Sin + factor, valid, 0)
    # Preserve two independently rounded BF16 products as in eager PyTorch.
    a = (x * cos).to(x.dtype)
    v = (y * sin).to(x.dtype)
    r = tl.where(d & (D // 4) == 0, a - v, a + v)
    tl.store(Out + ((b * H + h) * N + n) * D + d, r, valid)


class GridRoPE(torch.nn.Module):
    """Keep the PyTorch fallback's arithmetic without scalar CUDA reads per layer."""

    def __init__(self, original, size, patch):
        super().__init__()
        self.original = original
        # Pi3X offsets patch positions by one and reserves zero for registers.
        self.limit = max(size) // patch + 1
        self.factors = {}

    def forward(self, tokens, positions):
        # At a fixed resolution Pi3X has three layouts: per view, concatenated
        # views and the single metric query (position zero). All are immutable.
        key = (tokens.device, tokens.dtype, tokens.shape[-1], positions.shape)
        if key not in self.factors:
            cos, sin = self.original.get_cos_sin(
                tokens.shape[-1] // 2, self.limit, tokens.device, tokens.dtype
            )
            self.factors[key] = tuple(
                table[positions].flatten(-2).unsqueeze(1) for table in (cos, sin)
            )
        cos, sin = self.factors[key]
        b, h, n, d = tokens.shape
        if tokens.stride(-1) != 1 or d not in (64, 128):
            return self.original(tokens, positions)
        out = torch.empty_like(tokens, memory_format=torch.contiguous_format)
        _rotate[(triton.cdiv(tokens.numel(), 512),)](
            tokens,
            cos,
            sin,
            out,
            b,
            h,
            n,
            *tokens.stride()[:3],
            d,
            512,
            enable_fp_fusion=False,
        )
        return out


def cache_rope(model, size):
    original = model.rope
    if not hasattr(original, "get_cos_sin"):
        # Pi3 installations with the native CUDA operation already avoid this sync.
        return False
    cached = GridRoPE(original, size, model.patch_size)
    for module in list(model.modules()):
        if getattr(module, "rope", None) is original:
            module.rope = cached
    return True

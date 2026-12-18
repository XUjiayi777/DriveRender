"""Apply Wan's interleaved rotary embedding to Q and K in one kernel."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate_qk(
    Q, K, F, OQ, OK, S, WIDTH: tl.constexpr, HEAD: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    pair = tl.arange(0, BLOCK)
    valid = pair < WIDTH // 2
    off = row * WIDTH + pair * 2
    factor = (row % S) * HEAD + (pair * 2) % HEAD
    cos = tl.load(F + factor)
    sin = tl.load(F + factor + 1)
    qr = tl.load(Q + off, valid, 0).to(tl.float32)
    qi = tl.load(Q + off + 1, valid, 0).to(tl.float32)
    kr = tl.load(K + off, valid, 0).to(tl.float32)
    ki = tl.load(K + off + 1, valid, 0).to(tl.float32)
    tl.store(OQ + off, qr * cos - qi * sin, valid)
    tl.store(OQ + off + 1, qr * sin + qi * cos, valid)
    tl.store(OK + off, kr * cos - ki * sin, valid)
    tl.store(OK + off + 1, kr * sin + ki * cos, valid)


def fused_rope(q, k, factors):
    """Factors are contiguous [sequence, head_dim] cosine/sine pairs."""
    batch, seq, width = q.shape
    head = factors.shape[1]
    assert q.shape == k.shape and factors.shape[0] == seq
    assert width % head == 0 and head % 2 == 0
    q, k = q.contiguous(), k.contiguous()
    oq, ok = torch.empty_like(q), torch.empty_like(k)
    _rotate_qk[(batch * seq,)](
        q, k, factors, oq, ok, seq, width, head, triton.next_power_of_2(width // 2)
    )
    return oq, ok

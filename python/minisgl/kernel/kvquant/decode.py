"""Packed decode with GQA reuse and explicitly preserved FP32 arithmetic.

Small QK/PV tiles avoid full-head expanded KV spills. QK writes FP32 logits,
not a dense reconstructed KV cache. Quantization, residual boundaries,
256-token softmax tiles, the split partition and merge are unchanged.
"""

import torch
import triton as tr

from .kernels import decode as _legacy_kernel
from .kernels import merge


def optimized_decode_supported(dtype, head_dim, device):
    """Fail closed outside the validated legacy compiler specialization.

    Its rounding pattern includes SM100 f32x2 contraction decisions, not just
    the mathematical reduction tree. Keep other configurations unmodified.
    """
    if dtype != torch.bfloat16 or head_dim != 128 or tr.__version__ != "3.5.1":
        return False
    if torch.cuda.get_device_capability(device) != (10, 0):
        return False
    try:
        from triton.experimental.gluon import language as gl

        return hasattr(gl, "DistributedLinearLayout")
    except ImportError:
        return False


def _legacy_attention(pool, q, layer, metadata):
    """Unmodified fallback for configurations without exact-regression coverage."""
    bs, hq, d = q.shape
    tile = 256
    splits = min(32, tr.cdiv(metadata.max_len, tile))
    partial = torch.empty((bs, hq, splits, d), dtype=torch.float32, device=q.device)
    lse = torch.empty((bs, hq, splits), dtype=torch.float32, device=q.device)
    out = torch.empty_like(q)
    _legacy_kernel[(bs, hq, splits)](
        q,
        *pool.tensors(layer),
        metadata.slots,
        metadata.lens,
        partial,
        lse,
        **pool._constants(),
        HQ=hq,
        KB=pool.config.k_bits,
        VB=pool.config.v_bits,
        SPLITS=splits,
        TILE=tile,
        BD=tr.next_power_of_2(d),
        num_warps=8,
    )
    merge[(bs, hq)](
        partial,
        lse,
        out,
        metadata.slots,
        metadata.lens,
        TILE=tile,
        HQ=hq,
        D=d,
        SPLITS=splits,
        BSPLIT=tr.next_power_of_2(splits),
        BD=tr.next_power_of_2(d),
    )
    return out


def decode_attention(pool, q, layer, metadata):
    """Decode from packed cache; all request/head/token work runs on the GPU."""
    if not pool.optimized_decode or q.dtype != torch.bfloat16:
        return _legacy_attention(pool, q, layer, metadata)
    # Lazy imports: older Triton installations can still run the legacy path.
    from .decode_pv import packed_pv
    from .decode_qk import packed_qk

    bs, hq, d = q.shape
    tile, channels = 256, 4
    splits = min(32, tr.cdiv(metadata.max_len, tile))
    gqa = hq // pool.local_kv_heads
    qgroup = 4 if gqa % 4 == 0 else (2 if gqa % 2 == 0 else 1)
    qtile, qwarps = 32, 4
    length = tr.cdiv(metadata.max_len, tile) * tile
    logits = torch.empty((bs, hq, length), dtype=torch.float32, device=q.device)
    partial = torch.empty((bs, hq, splits, d), dtype=torch.float32, device=q.device)
    lse = torch.empty((bs, hq, splits), dtype=torch.float32, device=q.device)
    out = torch.empty_like(q)
    constants = pool._constants()
    qblocks = min(128, tr.cdiv(length, qtile))
    packed_qk[(bs, hq // qgroup, qblocks)](
        q,
        pool.kq[layer],
        pool.ks[layer],
        pool.km[layer],
        pool.kr[layer],
        metadata.slots,
        metadata.lens,
        logits,
        **constants,
        HQ=hq,
        KB=pool.config.k_bits,
        L=length,
        TILE=qtile,
        QGROUP=qgroup,
        WARPS=qwarps,
        BLOCKS=qblocks,
        num_warps=qwarps,
        num_stages=1,
    )
    packed_pv[(bs, hq // qgroup * (d // channels), splits)](
        logits,
        pool.vq[layer],
        pool.vs[layer],
        pool.vm[layer],
        pool.vr[layer],
        metadata.slots,
        metadata.lens,
        partial,
        lse,
        **constants,
        HQ=hq,
        VB=pool.config.v_bits,
        L=length,
        SPLITS=splits,
        TILE=tile,
        CD=channels,
        QGROUP=qgroup,
        BD=d,
        WARPS=1,
        num_warps=1,
    )
    merge[(bs, hq)](
        partial,
        lse,
        out,
        metadata.slots,
        metadata.lens,
        TILE=tile,
        HQ=hq,
        D=d,
        SPLITS=splits,
        BSPLIT=tr.next_power_of_2(splits),
        BD=d,
    )
    return out

"""BF16/SM100 QK with the legacy kernel's explicit FP32 rounding points.

This specialization targets head_dim=128 and Triton 3.5.1. The legacy compiler
uses a mostly fused channel reduction, but vectorizes a few final products into
separately rounded mul/add instructions. A conventional dot reduction changes
rare low-order bits on real model activations, even with identical addition
order. Keep those rounding points, rather than assuming tolerance equivalence.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _split8(x, TILE: gl.constexpr, LAYOUT: gl.constexpr):
    even, odd = gl.split(gl.reshape(x, (TILE, 64, 2)))
    k04, k26 = gl.split(gl.reshape(even, (TILE, 32, 2)))
    k15, k37 = gl.split(gl.reshape(odd, (TILE, 32, 2)))
    k0, k4 = gl.split(gl.reshape(k04, (TILE, 16, 2)))
    k2, k6 = gl.split(gl.reshape(k26, (TILE, 16, 2)))
    k1, k5 = gl.split(gl.reshape(k15, (TILE, 16, 2)))
    k3, k7 = gl.split(gl.reshape(k37, (TILE, 16, 2)))
    return (
        gl.convert_layout(k0, LAYOUT),
        gl.convert_layout(k1, LAYOUT),
        gl.convert_layout(k2, LAYOUT),
        gl.convert_layout(k3, LAYOUT),
        gl.convert_layout(k4, LAYOUT),
        gl.convert_layout(k5, LAYOUT),
        gl.convert_layout(k6, LAYOUT),
        gl.convert_layout(k7, LAYOUT),
    )


@gluon.jit
def _multiply_add(k, q, acc, t, THRESHOLD: gl.constexpr):
    fuse = (t % 256 < THRESHOLD).to(gl.int32)
    # Explicit .rn on the unfused instructions prohibits compiler contraction.
    return gl.inline_asm_elementwise(
        """{
        .reg .pred p;
        .reg .f32 product;
        setp.ne.u32 p, $4, 0;
        @p fma.rn.f32 $0, $1, $2, $3;
        @!p mul.rn.f32 product, $1, $2;
        @!p add.rn.f32 $0, $3, product;
        }""",
        constraints="=f,f,f,f,r",
        args=[k, q, acc, fuse],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _reference_dot(k, q, t, TILE: gl.constexpr, WARPS: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [WARPS, 1], [1, 0])
    k0, k1, k2, k3, k4, k5, k6, k7 = _split8(k, TILE, layout)
    q0, q1, q2, q3, q4, q5, q6, q7 = _split8(gl.reshape(q, (1, 128)), 1, layout)
    tt = gl.convert_layout(t, gl.SliceLayout(1, layout))[:, None]
    acc = gl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[k1, q1],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )
    acc = gl.fma(k0, q0, acc)
    acc = gl.fma(k2, q2, acc)
    acc = gl.fma(k3, q3, acc)
    # Legacy 256-token tile: 16 thread-local time elements, spaced by 16.
    # Channels 4/5 are unfused for the last element (240..255); channels
    # 6/7 for the last three (208..255). All other channel FMAs stay fused.
    acc = _multiply_add(k4, q4, acc, tt, 240)
    acc = _multiply_add(k5, q5, acc, tt, 240)
    acc = _multiply_add(k6, q6, acc, tt, 208)
    acc = _multiply_add(k7, q7, acc, tt, 208)
    return gl.convert_layout(gl.sum(acc, 1), t.type.layout)


@gluon.jit
def _keys(
    KQ,
    KS,
    KM,
    KR,
    slot,
    h,
    t,
    d,
    k_end,
    n,
    H: gl.constexpr,
    D: gl.constexpr,
    S: gl.constexpr,
    G: gl.constexpr,
    R: gl.constexpr,
    KB: gl.constexpr,
    FULL: gl.constexpr,
):
    P: gl.constexpr = 32 // KB
    mask = d[None, :] < D if FULL else ((t[:, None] < k_end) & (d[None, :] < D))
    # Wide request/head bases, with narrow tile-local offsets where safe, avoid
    # both large-cache wraparound and expanded 64-bit address-vector pressure.
    head = slot * H + h
    WIDE: gl.constexpr = (
        (S // P) * D > 2147483647 or (S // G) * D > 2147483647 or (R + 1) * D > 2147483647
    )
    pos, dc = t, d
    if WIDE:
        pos, dc = t.to(gl.int64), d.to(gl.int64)
    packed = gl.load(
        (KQ + head * (S // P) * D) + (pos[:, None] // P) * D + dc[None, :],
        mask,
        0,
    ).to(gl.uint32)
    code = ((packed >> ((t[:, None] % P) * KB)) & ((1 << KB) - 1)).to(gl.float32)
    metadata = (pos[:, None] // G) * D + dc[None, :]
    scale = gl.load((KS + head * (S // G) * D) + metadata, mask, 0).to(gl.float32)
    minimum = gl.load((KM + head * (S // G) * D) + metadata, mask, 0).to(gl.float32)
    k = code * scale + minimum
    if not FULL:
        ring = gl.load(
            (KR + head * (R + 1) * D) + (pos[:, None] % (R + 1)) * D + dc[None, :],
            (t[:, None] >= k_end) & (t[:, None] < n) & (d[None, :] < D),
            0,
        ).to(gl.float32)
        k = gl.where(t[:, None] < k_end, k, ring)
    return k


@gluon.jit
def _store_logits(
    Logits,
    q,
    k,
    b,
    qh,
    t,
    n,
    HQ: gl.constexpr,
    L: gl.constexpr,
    TILE: gl.constexpr,
    WARPS: gl.constexpr,
):
    score = _reference_dot(k, q, t, TILE, WARPS) * (128**-0.5)
    row = b.to(gl.int64) * HQ + qh
    gl.store(Logits + row * L + t, score, t < n)


@gluon.jit
def packed_qk(
    Q,
    KQ,
    KS,
    KM,
    KR,
    Slots,
    Lens,
    Logits,
    H: gl.constexpr,
    HQ: gl.constexpr,
    D: gl.constexpr,
    S: gl.constexpr,
    G: gl.constexpr,
    R: gl.constexpr,
    KB: gl.constexpr,
    L: gl.constexpr,
    TILE: gl.constexpr,
    QGROUP: gl.constexpr,
    WARPS: gl.constexpr,
    BLOCKS: gl.constexpr,
):
    gl.static_assert(D == 128)
    b, qgroup, block = gl.program_id(0), gl.program_id(1), gl.program_id(2)
    slot, n = gl.load(Slots + b).to(gl.int64), gl.load(Lens + b)
    batch_row = b.to(gl.int64) * HQ
    start = block * TILE
    layout: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [WARPS, 1], [1, 0])
    if (slot >= 0) & (start < n):
        qbase = qgroup * QGROUP
        h = qbase // (HQ // H)
        ti = gl.arange(0, TILE, layout=gl.SliceLayout(1, layout))
        d = gl.arange(0, D, layout=gl.SliceLayout(0, layout))
        k_end = (n - 1) // R * R
        query_base = Q + (batch_row + qbase) * D
        q0 = gl.load(query_base + d).to(gl.float32)
        if QGROUP >= 2:
            q1 = gl.load((query_base + D) + d).to(gl.float32)
        if QGROUP >= 4:
            q2 = gl.load((query_base + 2 * D) + d).to(gl.float32)
            q3 = gl.load((query_base + 3 * D) + d).to(gl.float32)
        # Bounded grid: graph replay at short actual lengths must not launch a
        # program for every tile in the configured maximum context.
        for tile_start in range(start, n, BLOCKS * TILE):
            t = tile_start + ti
            if tile_start + TILE <= k_end:
                k = _keys(KQ, KS, KM, KR, slot, h, t, d, k_end, n, H, D, S, G, R, KB, True)
            else:
                k = _keys(KQ, KS, KM, KR, slot, h, t, d, k_end, n, H, D, S, G, R, KB, False)
            _store_logits(Logits, q0, k, b, qbase, t, n, HQ, L, TILE, WARPS)
            if QGROUP >= 2:
                _store_logits(Logits, q1, k, b, qbase + 1, t, n, HQ, L, TILE, WARPS)
            if QGROUP >= 4:
                _store_logits(Logits, q2, k, b, qbase + 2, t, n, HQ, L, TILE, WARPS)
                _store_logits(Logits, q3, k, b, qbase + 3, t, n, HQ, L, TILE, WARPS)

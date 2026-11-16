"""Layout-controlled FP32 softmax/PV for packed KIVI values.

Gluon lets us change physical lane ownership without changing the reference
kernel's floating-point reduction order. A small, one-warp value tile avoids
the original full-head tile redistribution, shared-memory reductions and spills.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.constexpr_function
def _pv_layout(head_block, channels, warps):
    """Map the reference reduction tree onto fewer physical warps.

    The original [time, channel] layout had 8 channels/register vector,
    256/head_block time lanes per warp, and eight time warps. Its order is:
      1. sequential thread-local sums at strides (8 * time_lanes);
      2. descending-bit intra-warp butterfly;
      3. descending-bit eight-warp butterfly.
    Reassign those *logical* butterfly levels to lanes/warps in the same order.
    Register time bases stay ascending, preserving the local FMA chain. Channel
    bases are independent, so channel tiling does not alter arithmetic.
    """
    time_lanes = 256 // head_block
    intra = [1 << i for i in reversed(range(time_lanes.bit_length() - 1))]
    reduction_order = intra + [time_lanes * 4, time_lanes * 2, time_lanes]
    warp_bits = warps.bit_length() - 1
    lane_time_bits = len(reduction_order) - warp_bits
    channel_lanes = 32 // (1 << lane_time_bits)
    lane_bases = [
        [0, 1 << i] if (1 << i) < channels else [0, 0]
        for i in range(channel_lanes.bit_length() - 1)
    ]
    lane_bases += [[t, 0] for t in reversed(reduction_order[:lane_time_bits])]
    warp_bases = [[t, 0] for t in reversed(reduction_order[lane_time_bits:])]
    register_bases = [
        [0, 1 << i] for i in range(channel_lanes.bit_length() - 1, channels.bit_length() - 1)
    ]
    register_bases += [[1 << i, 0] for i in range((time_lanes * 8).bit_length() - 1, 8)]
    return gl.DistributedLinearLayout(register_bases, lane_bases, warp_bases, [], [256, channels])


@gluon.jit
def _value_tile(
    VQ,
    VS,
    VM,
    VR,
    slot,
    h,
    t,
    d,
    v_end,
    n,
    H: gl.constexpr,
    D: gl.constexpr,
    S: gl.constexpr,
    G: gl.constexpr,
    R: gl.constexpr,
    VB: gl.constexpr,
    FULL: gl.constexpr,
):
    P: gl.constexpr = 32 // VB
    mask = t[:, None] < v_end
    head = slot * H + h
    WIDE: gl.constexpr = (
        S * (D // P) > 2147483647 or S * (D // G) > 2147483647 or (R + 1) * D > 2147483647
    )
    pos, dc = t, d
    if WIDE:
        pos, dc = t.to(gl.int64), d.to(gl.int64)
    packed = gl.load(
        (VQ + head * S * (D // P)) + pos[:, None] * (D // P) + dc[None, :] // P,
        mask,
        0,
    ).to(gl.uint32)
    code = ((packed >> ((d[None, :] % P) * VB)) & ((1 << VB) - 1)).to(gl.float32)
    metadata = pos[:, None] * (D // G) + dc[None, :] // G
    scale = gl.load((VS + head * S * (D // G)) + metadata, mask, 0).to(gl.float32)
    minimum = gl.load((VM + head * S * (D // G)) + metadata, mask, 0).to(gl.float32)
    v = code * scale + minimum
    if not FULL:
        ring = gl.load(
            (VR + head * (R + 1) * D) + (pos[:, None] % (R + 1)) * D + dc[None, :],
            (t[:, None] >= v_end) & (t[:, None] < n),
            0,
        ).to(gl.float32)
        v = gl.where(t[:, None] < v_end, v, ring)
    return v


@gluon.jit
def _step(Logits, v, b, qh, t, n, m, z, acc, HQ: gl.constexpr, L: gl.constexpr):
    row = b.to(gl.int64) * HQ + qh
    logits = gl.load(Logits + row * L + t, t < n, -float("inf"))
    new_m = gl.maximum(m, gl.max(logits, 0))
    alpha = gl.exp(m - new_m)
    p = gl.exp(logits - new_m)
    z = z * alpha + gl.sum(p, 0)
    acc = acc * alpha + gl.sum(p[:, None] * v, 0)
    return new_m, z, acc


@gluon.jit
def packed_pv(
    Logits,
    VQ,
    VS,
    VM,
    VR,
    Slots,
    Lens,
    Partial,
    LSE,
    H: gl.constexpr,
    HQ: gl.constexpr,
    D: gl.constexpr,
    S: gl.constexpr,
    G: gl.constexpr,
    R: gl.constexpr,
    VB: gl.constexpr,
    L: gl.constexpr,
    SPLITS: gl.constexpr,
    TILE: gl.constexpr,
    CD: gl.constexpr,
    QGROUP: gl.constexpr,
    BD: gl.constexpr,
    WARPS: gl.constexpr,
):
    b, hd, split = gl.program_id(0), gl.program_id(1), gl.program_id(2)
    DC: gl.constexpr = D // CD
    qbase, channel = (hd // DC) * QGROUP, (hd % DC) * CD
    slot, n = gl.load(Slots + b).to(gl.int64), gl.load(Lens + b)
    layout: gl.constexpr = _pv_layout(BD, CD, WARPS)
    if (slot >= 0) & (split * TILE < n):
        h = qbase // (HQ // H)
        ti = gl.arange(0, TILE, layout=gl.SliceLayout(1, layout))
        d = channel + gl.arange(0, CD, layout=gl.SliceLayout(0, layout))
        v_end = gl.maximum(n - 1 - R, 0)
        m0, z0 = -float("inf"), 0.0
        a0 = gl.full((CD,), 0.0, gl.float32, layout=gl.SliceLayout(0, layout))
        m1, z1 = -float("inf"), 0.0
        a1 = gl.full((CD,), 0.0, gl.float32, layout=gl.SliceLayout(0, layout))
        m2, z2 = -float("inf"), 0.0
        a2 = gl.full((CD,), 0.0, gl.float32, layout=gl.SliceLayout(0, layout))
        m3, z3 = -float("inf"), 0.0
        a3 = gl.full((CD,), 0.0, gl.float32, layout=gl.SliceLayout(0, layout))
        for start in range(split * TILE, n, SPLITS * TILE):
            t = start + ti
            if start + TILE <= v_end:
                v = _value_tile(VQ, VS, VM, VR, slot, h, t, d, v_end, n, H, D, S, G, R, VB, True)
            else:
                v = _value_tile(VQ, VS, VM, VR, slot, h, t, d, v_end, n, H, D, S, G, R, VB, False)
            # Share the unpacked V tile without expanding a [GQA,time,channel]
            # product tensor. Each query retains its own original FP32 state.
            m0, z0, a0 = _step(Logits, v, b, qbase, t, n, m0, z0, a0, HQ, L)
            if QGROUP >= 2:
                m1, z1, a1 = _step(Logits, v, b, qbase + 1, t, n, m1, z1, a1, HQ, L)
            if QGROUP >= 4:
                m2, z2, a2 = _step(Logits, v, b, qbase + 2, t, n, m2, z2, a2, HQ, L)
                m3, z3, a3 = _step(Logits, v, b, qbase + 3, t, n, m3, z3, a3, HQ, L)
        dst = (b.to(gl.int64) * HQ + qbase) * SPLITS + split
        gl.store(Partial + dst * D + d, a0 / z0)
        if channel == 0:
            gl.store(LSE + dst, m0 + gl.log(z0))
        if QGROUP >= 2:
            gl.store(Partial + (dst + SPLITS) * D + d, a1 / z1)
            if channel == 0:
                gl.store(LSE + dst + SPLITS, m1 + gl.log(z1))
        if QGROUP >= 4:
            gl.store(Partial + (dst + SPLITS * 2) * D + d, a2 / z2)
            gl.store(Partial + (dst + SPLITS * 3) * D + d, a3 / z3)
            if channel == 0:
                gl.store(LSE + dst + SPLITS * 2, m2 + gl.log(z2))
                gl.store(LSE + dst + SPLITS * 3, m3 + gl.log(z3))

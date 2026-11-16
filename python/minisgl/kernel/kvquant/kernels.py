"""Batched KIVI kernels. No host-side iteration over requests or token groups.

Keys are packed along time; values are packed along channels. Affine metadata
is stored in the cache dtype, as in upstream KIVI. Decode attends BEFORE flushing
newly full residual blocks, matching upstream's update order.
"""

import triton as tr
import triton.language as tl


@tr.jit
def _round(x):
    # CUDA nearbyint implements round-to-nearest-even (torch.round semantics).
    return tl.inline_asm_elementwise(
        "cvt.rni.f32.f32 $0, $1;",
        constraints="=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@tr.jit
def append(
    K, V, KR, VR, Slots, Lens, H: tl.constexpr, D: tl.constexpr, R: tl.constexpr, BD: tl.constexpr
):
    b, h = tl.program_id(0), tl.program_id(1)
    slot, n = tl.load(Slots + b), tl.load(Lens + b)
    d = tl.arange(0, BD)
    src = (b * H + h) * D + d
    dst = ((slot * H + h) * (R + 1) + (n - 1) % (R + 1)) * D + d
    k = tl.load(K + src, (d < D) & (slot >= 0), 0)
    v = tl.load(V + src, (d < D) & (slot >= 0), 0)
    tl.store(KR + dst, k, (d < D) & (slot >= 0))
    tl.store(VR + dst, v, (d < D) & (slot >= 0))


@tr.jit
def quant_keys(
    X,
    KR,
    Q,
    Scale,
    Min,
    Slots,
    Lens,
    Cached,
    Cu,
    H: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    G: tl.constexpr,
    R: tl.constexpr,
    BITS: tl.constexpr,
    PREFILL: tl.constexpr,
    BD: tl.constexpr,
):
    b, h, group = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot, n = tl.load(Slots + b), tl.load(Lens + b)
    old = tl.load(Cached + b) if PREFILL else n - 1
    lo, hi = old // R * R, n // R * R
    if not PREFILL:
        group += lo // G
    if (slot >= 0) & (group * G >= lo) & (group * G < hi):
        t, d = group * G + tl.arange(0, G), tl.arange(0, BD)
        if PREFILL:
            base = tl.load(Cu + b)
            x = tl.load(X + ((base + t[:, None]) * H + h) * D + d[None, :], d[None, :] < D, 0).to(
                tl.float32
            )
        else:
            x = tl.load(
                KR + ((slot * H + h) * (R + 1) + t[:, None] % (R + 1)) * D + d[None, :],
                d[None, :] < D,
                0,
            ).to(tl.float32)
        mn, mx = tl.min(x, 0), tl.max(x, 0)
        DT: tl.constexpr = KR.dtype.element_ty
        span = (mx - mn).to(DT).to(tl.float32)
        scale = tl.div_rn(span, (1 << BITS) - 1).to(DT).to(tl.float32)
        shifted = (x - mn[None, :]).to(DT).to(tl.float32)
        normalized = (
            tl.div_rn(shifted, tl.where(scale[None, :] > 0, scale[None, :], 1.0))
            .to(DT)
            .to(tl.float32)
        )
        codes = _round(tl.minimum(tl.maximum(normalized, 0.0), (1 << BITS) - 1)).to(tl.uint32)
        P: tl.constexpr = 32 // BITS
        packed = tl.sum(
            tl.reshape(codes, (G // P, P, BD)) << (tl.arange(0, P)[None, :, None] * BITS), 1
        )
        off = (
            (slot * H + h) * (S // P) + group * (G // P) + tl.arange(0, G // P)[:, None]
        ) * D + d[None, :]
        tl.store(Q + off, packed, d[None, :] < D)
        meta = ((slot * H + h) * (S // G) + group) * D + d
        tl.store(Scale + meta, scale, d < D)
        tl.store(Min + meta, mn, d < D)


@tr.jit
def quant_values(
    X,
    VR,
    Q,
    Scale,
    Min,
    Slots,
    Lens,
    Cached,
    Cu,
    H: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    G: tl.constexpr,
    R: tl.constexpr,
    BITS: tl.constexpr,
    PREFILL: tl.constexpr,
    BD: tl.constexpr,
    TOKENS: tl.constexpr,
):
    # CUDA grid.y/grid.z are limited to 65535; flatten tokens into grid.x
    # so an unchunked 65536-token (or longer) prefill is a valid launch.
    b, h, idx = tl.program_id(0) // TOKENS, tl.program_id(1), tl.program_id(0) % TOKENS
    slot, n = tl.load(Slots + b), tl.load(Lens + b)
    old = tl.load(Cached + b) if PREFILL else n - 1
    lo, hi = tl.maximum(old - R, 0), tl.maximum(n - R, 0)
    t = idx if PREFILL else lo
    if (slot >= 0) & (t >= lo) & (t < hi):
        d = tl.arange(0, BD)
        if PREFILL:
            base = tl.load(Cu + b)
            x = tl.load(X + ((base + t) * H + h) * D + d, d < D, 0).to(tl.float32)
        else:
            x = tl.load(VR + ((slot * H + h) * (R + 1) + t % (R + 1)) * D + d, d < D, 0).to(
                tl.float32
            )
        xg = tl.reshape(x, (BD // G, G))
        mn, mx = tl.min(xg, 1), tl.max(xg, 1)
        DT: tl.constexpr = VR.dtype.element_ty
        span = (mx - mn).to(DT).to(tl.float32)
        scale = tl.div_rn(span, (1 << BITS) - 1).to(DT).to(tl.float32)
        shifted = (xg - mn[:, None]).to(DT).to(tl.float32)
        normalized = (
            tl.div_rn(shifted, tl.where(scale[:, None] > 0, scale[:, None], 1.0))
            .to(DT)
            .to(tl.float32)
        )
        codes = _round(tl.minimum(tl.maximum(normalized, 0.0), (1 << BITS) - 1)).to(tl.uint32)
        P: tl.constexpr = 32 // BITS
        codes = tl.reshape(codes, (BD // P, P))
        packed = tl.sum(codes << (tl.arange(0, P)[None, :] * BITS), 1)
        pd = tl.arange(0, BD // P)
        tl.store(Q + ((slot * H + h) * S + t) * (D // P) + pd, packed, pd < D // P)
        gd = tl.arange(0, BD // G)
        meta = ((slot * H + h) * S + t) * (D // G) + gd
        tl.store(Scale + meta, scale, gd < D // G)
        tl.store(Min + meta, mn, gd < D // G)


@tr.jit
def residual(
    X,
    Y,
    KR,
    VR,
    Slots,
    Lens,
    Cu,
    H: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    BD: tl.constexpr,
):
    b, h, i = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot, n, base = tl.load(Slots + b), tl.load(Lens + b), tl.load(Cu + b)
    t = n - 1 - i
    d = tl.arange(0, BD)
    valid = (slot >= 0) & (t >= 0) & (d < D)
    src = ((base + t) * H + h) * D + d
    dst = ((slot * H + h) * (R + 1) + t % (R + 1)) * D + d
    tl.store(KR + dst, tl.load(X + src, valid, 0), valid)
    tl.store(VR + dst, tl.load(Y + src, valid, 0), valid)


@tr.jit
def load_kv(
    KQ,
    KS,
    KM,
    VQ,
    VS,
    VM,
    KR,
    VR,
    slot,
    h,
    t,
    d,
    k_end,
    v_end,
    H: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    G: tl.constexpr,
    R: tl.constexpr,
    KB: tl.constexpr,
    VB: tl.constexpr,
    valid,
):
    KP: tl.constexpr = 32 // KB
    VP: tl.constexpr = 32 // VB
    mask = valid[:, None] & (d[None, :] < D)
    ko = ((slot * H + h) * (S // KP) + t[:, None] // KP) * D + d[None, :]
    km = ((slot * H + h) * (S // G) + t[:, None] // G) * D + d[None, :]
    kq = tl.load(KQ + ko, mask & (t[:, None] < k_end), 0).to(tl.uint32)
    kc = (kq >> ((t[:, None] % KP) * KB)) & ((1 << KB) - 1)
    ks = tl.load(KS + km, mask & (t[:, None] < k_end), 0).to(tl.float32)
    kn = tl.load(KM + km, mask & (t[:, None] < k_end), 0).to(tl.float32)
    ro = ((slot * H + h) * (R + 1) + t[:, None] % (R + 1)) * D + d[None, :]
    kr = tl.load(KR + ro, mask & (t[:, None] >= k_end), 0).to(tl.float32)
    k = tl.where(t[:, None] < k_end, kc.to(tl.float32) * ks + kn, kr)
    vo = ((slot * H + h) * S + t[:, None]) * (D // VP) + d[None, :] // VP
    vm = ((slot * H + h) * S + t[:, None]) * (D // G) + d[None, :] // G
    vq = tl.load(VQ + vo, mask & (t[:, None] < v_end), 0).to(tl.uint32)
    vc = (vq >> ((d[None, :] % VP) * VB)) & ((1 << VB) - 1)
    vs = tl.load(VS + vm, mask & (t[:, None] < v_end), 0).to(tl.float32)
    vn = tl.load(VM + vm, mask & (t[:, None] < v_end), 0).to(tl.float32)
    vr = tl.load(VR + ro, mask & (t[:, None] >= v_end), 0).to(tl.float32)
    v = tl.where(t[:, None] < v_end, vc.to(tl.float32) * vs + vn, vr)
    # Upstream GEMV reconstructs code * scale + minimum in FP32. Only the
    # transient prefill workspace casts to the activation dtype on store.
    return k, v


@tr.jit
def decode(
    Q,
    KQ,
    KS,
    KM,
    VQ,
    VS,
    VM,
    KR,
    VR,
    Slots,
    Lens,
    Partial,
    LSE,
    H: tl.constexpr,
    HQ: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    G: tl.constexpr,
    R: tl.constexpr,
    KB: tl.constexpr,
    VB: tl.constexpr,
    SPLITS: tl.constexpr,
    TILE: tl.constexpr,
    BD: tl.constexpr,
):
    b, qh, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot, n = tl.load(Slots + b), tl.load(Lens + b)
    # Graph grids have a fixed maximum extent, but inactive splits must not
    # dequantize, reduce, or write the large partial-output tensor. Merge masks
    # these splits using the same device lengths, so stale scratch is never read.
    if (slot >= 0) & (split * TILE < n):
        h = qh // (HQ // H)
        d = tl.arange(0, BD)
        q = tl.load(Q + (b * HQ + qh) * D + d, d < D, 0).to(tl.float32)
        ke, ve = (n - 1) // R * R, tl.maximum(n - 1 - R, 0)
        m, z = -float("inf"), 0.0
        acc = tl.full((BD,), 0.0, tl.float32)
        # A bounded number of splits streams over arbitrarily long contexts.
        # Both graph scratch and the launch grid are independent of max_seq_len.
        for start in tl.range(split * TILE, n, SPLITS * TILE):
            t = start + tl.arange(0, TILE)
            valid = t < n
            k, v = load_kv(
                KQ, KS, KM, VQ, VS, VM, KR, VR, slot, h, t, d, ke, ve, H, D, S, G, R, KB, VB, valid
            )
            logits = tl.sum(k * q[None, :], 1) * (D**-0.5)
            logits = tl.where(valid, logits, -float("inf"))
            new_m = tl.maximum(m, tl.max(logits, 0))
            alpha = tl.exp(m - new_m)
            p = tl.exp(logits - new_m)
            z = z * alpha + tl.sum(p, 0)
            acc = acc * alpha + tl.sum(p[:, None] * v, 0)
            m = new_m
        out = acc / z
        dst = (b * HQ + qh) * SPLITS + split
        tl.store(Partial + dst * D + d, out, d < D)
        tl.store(LSE + dst, m + tl.log(z))


@tr.jit
def merge(
    Partial,
    LSE,
    Out,
    Slots,
    Lens,
    TILE: tl.constexpr,
    HQ: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    BSPLIT: tl.constexpr,
    BD: tl.constexpr,
):
    b, h = tl.program_id(0), tl.program_id(1)
    s, d = tl.arange(0, BSPLIT), tl.arange(0, BD)
    idx = (b * HQ + h) * SPLITS + s
    active = (s < SPLITS) & (s * TILE < tl.load(Lens + b)) & (tl.load(Slots + b) >= 0)
    lse = tl.load(LSE + idx, active, -float("inf"))
    m = tl.max(lse, 0)
    w = tl.exp(lse - tl.where(m == -float("inf"), 0.0, m))
    z = tl.sum(w, 0)
    x = tl.load(Partial + idx[:, None] * D + d[None, :], active[:, None] & (d[None, :] < D), 0)
    out = tl.sum(x * w[:, None], 0) / tl.where(z > 0, z, 1.0)
    tl.store(Out + (b * HQ + h) * D + d, out, d < D)


@tr.jit
def materialize(
    K,
    V,
    X,
    Y,
    KQ,
    KS,
    KM,
    VQ,
    VS,
    VM,
    KR,
    VR,
    Slots,
    Lens,
    Cached,
    CuQ,
    CuK,
    H: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    G: tl.constexpr,
    R: tl.constexpr,
    KB: tl.constexpr,
    VB: tl.constexpr,
    TILE: tl.constexpr,
    BD: tl.constexpr,
):
    b, h, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot, n, old = tl.load(Slots + b), tl.load(Lens + b), tl.load(Cached + b)
    t, d = block * TILE + tl.arange(0, TILE), tl.arange(0, BD)
    k, v = load_kv(
        KQ,
        KS,
        KM,
        VQ,
        VS,
        VM,
        KR,
        VR,
        slot,
        h,
        t,
        d,
        old // R * R,
        tl.maximum(old - R, 0),
        H,
        D,
        S,
        G,
        R,
        KB,
        VB,
        (t < old) & (slot >= 0),
    )
    src = ((tl.load(CuQ + b) + t[:, None] - old) * H + h) * D + d[None, :]
    mask = (t[:, None] >= old) & (t[:, None] < n) & (d[None, :] < D)
    nk, nv = tl.load(K + src, mask, 0), tl.load(V + src, mask, 0)
    k, v = tl.where(t[:, None] >= old, nk, k), tl.where(t[:, None] >= old, nv, v)
    dst = ((tl.load(CuK + b) + t[:, None]) * H + h) * D + d[None, :]
    mask = (t[:, None] < n) & (d[None, :] < D)
    tl.store(X + dst, k, mask)
    tl.store(Y + dst, v, mask)

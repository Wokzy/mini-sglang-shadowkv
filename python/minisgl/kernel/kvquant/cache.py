"""Request-local packed cache and bounded full-precision residual rings."""

import torch
import triton

from . import kernels


class KIVIPool:
    def __init__(self, config, model_config, max_batch_size, max_seq_len, device, dtype):
        config.validate_model(model_config)
        from minisgl.distributed import get_tp_info
        from minisgl.utils import div_even, init_logger

        self.config, self.device, self.dtype = config, device, dtype
        self.num_layers = model_config.num_layers
        self.head_dim = d = model_config.head_dim
        from .decode import optimized_decode_supported

        self.optimized_decode = optimized_decode_supported(dtype, d, device)
        self.local_kv_heads = h = div_even(
            model_config.num_kv_heads, get_tp_info().size, allow_replicate=True
        )
        self.local_qo_heads = div_even(model_config.num_qo_heads, get_tp_info().size)
        self.max_seq_len = max_seq_len
        self.slots = max_batch_size
        r, g = config.residual_length, config.group_size
        self.capacity = s = triton.cdiv(max_seq_len, r) * r
        # Legacy cache writers/readers still use signed 32-bit flattened
        # indices. Fail closed rather than admitting a layout they can corrupt.
        index_limit = 2**31 - 1
        largest_cache = (
            max_batch_size
            * h
            * max(
                (s // (32 // config.k_bits)) * d,
                s * (d // (32 // config.v_bits)),
                (s // g) * d,
                (r + 1) * d,
            )
        )
        splits = min(32, triton.cdiv(max_seq_len, 256))
        largest_partial = max_batch_size * self.local_qo_heads * splits * d
        if max_seq_len > index_limit or max(largest_cache, largest_partial) > index_limit:
            raise ValueError(
                "KIVI cache/partial layout exceeds signed 32-bit kernel indexing; "
                "reduce max_running_req or max_seq_len"
            )
        base = (self.num_layers, max_batch_size, h)
        kw = {"device": device}
        self.kq = torch.empty((*base, s // (32 // config.k_bits), d), dtype=torch.int32, **kw)
        self.vq = torch.empty((*base, s, d // (32 // config.v_bits)), dtype=torch.int32, **kw)
        self.ks = torch.empty((*base, s // g, d), dtype=dtype, **kw)
        self.km = torch.empty_like(self.ks)
        self.vs = torch.empty((*base, s, d // g), dtype=dtype, **kw)
        self.vm = torch.empty_like(self.vs)
        self.kr = torch.empty((*base, r + 1, d), dtype=dtype, **kw)
        self.vr = torch.empty_like(self.kr)
        self.allocated_bytes = sum(
            x.numel() * x.element_size()
            for x in (self.kq, self.vq, self.ks, self.km, self.vs, self.vm, self.kr, self.vr)
        )
        init_logger(__name__).info(
            f"KIVI {config.k_bits}/{config.v_bits}-bit cache: "
            f"{self.allocated_bytes / 2**30:.3f} GiB, {max_batch_size} slots, "
            f"decode={'optimized' if self.optimized_decode else 'legacy (exact fallback)'}"
        )

    def _constants(self):
        c = self.config
        return {
            "H": self.local_kv_heads,
            "D": self.head_dim,
            "S": self.capacity,
            "G": c.group_size,
            "R": c.residual_length,
        }

    def tensors(self, layer):
        return (
            self.kq[layer],
            self.ks[layer],
            self.km[layer],
            self.vq[layer],
            self.vs[layer],
            self.vm[layer],
            self.kr[layer],
            self.vr[layer],
        )

    def store(self, k, v, layer, m, *, prefill):
        c, h, d = self.config, self.local_kv_heads, self.head_dim
        bs = m.slots.numel()
        const = self._constants()
        # Decoding calls this AFTER attention. Prefill inputs are the temporary
        # ragged full-context workspace, not just the new chunk.
        key_groups = (
            triton.cdiv(m.max_len, c.group_size) if prefill else c.residual_length // c.group_size
        )
        kernels.quant_keys[(bs, h, key_groups)](
            k,
            self.kr[layer],
            self.kq[layer],
            self.ks[layer],
            self.km[layer],
            m.slots,
            m.lens,
            m.cached,
            m.cuk,
            **const,
            BITS=c.k_bits,
            PREFILL=prefill,
            BD=triton.next_power_of_2(d),
        )
        value_tokens = m.max_len if prefill else 1
        kernels.quant_values[(bs * value_tokens, h)](
            v,
            self.vr[layer],
            self.vq[layer],
            self.vs[layer],
            self.vm[layer],
            m.slots,
            m.lens,
            m.cached,
            m.cuk,
            **const,
            BITS=c.v_bits,
            PREFILL=prefill,
            BD=triton.next_power_of_2(d),
            TOKENS=value_tokens,
        )
        if prefill:
            kernels.residual[(bs, h, c.residual_length + 1)](
                k,
                v,
                self.kr[layer],
                self.vr[layer],
                m.slots,
                m.lens,
                m.cuk,
                H=h,
                D=d,
                R=c.residual_length,
                BD=triton.next_power_of_2(d),
            )

    def append(self, k, v, layer, m):
        kernels.append[(m.slots.numel(), self.local_kv_heads)](
            k,
            v,
            self.kr[layer],
            self.vr[layer],
            m.slots,
            m.lens,
            H=self.local_kv_heads,
            D=self.head_dim,
            R=self.config.residual_length,
            BD=triton.next_power_of_2(self.head_dim),
        )

    def materialize(self, k, v, layer, m):
        if m.total_len * self.local_kv_heads * self.head_dim > 2**31 - 1:
            raise ValueError("KIVI prefill workspace exceeds signed 32-bit kernel indexing")
        shape = (m.total_len, self.local_kv_heads, self.head_dim)
        x = torch.empty(shape, dtype=self.dtype, device=self.device)
        y = torch.empty_like(x)
        kernels.materialize[(m.slots.numel(), self.local_kv_heads, triton.cdiv(m.max_len, 32))](
            k,
            v,
            x,
            y,
            *self.tensors(layer),
            m.slots,
            m.lens,
            m.cached,
            m.cuq,
            m.cuk,
            **self._constants(),
            KB=self.config.k_bits,
            VB=self.config.v_bits,
            TILE=32,
            BD=triton.next_power_of_2(self.head_dim),
        )
        return x, y

    def decode(self, q, layer, m):
        from .decode import decode_attention

        return decode_attention(self, q, layer, m)

"""Serving adapter: FlashInfer ragged prefill and packed-cache Triton decode."""

from dataclasses import dataclass

import torch
from minisgl.attention.base import BaseAttnBackend, BaseAttnMetadata
from minisgl.core import get_global_ctx


@dataclass
class KIVIMetadata(BaseAttnMetadata):
    slots: torch.Tensor
    lens: torch.Tensor
    cached: torch.Tensor
    cuq: torch.Tensor
    cuk: torch.Tensor
    max_len: int
    total_len: int
    cuq_cpu: torch.Tensor | None = None
    cuk_cpu: torch.Tensor | None = None

    def get_last_indices(self, bs):
        return self.cuq[1 : bs + 1] - 1


class KIVIAttentionBackend(BaseAttnBackend):
    def __init__(self, config):
        from flashinfer import BatchPrefillWithRaggedKVCacheWrapper

        self.pool = get_global_ctx().kv_cache
        self.config = config
        self.workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=self.pool.device)
        self.prefill = BatchPrefillWithRaggedKVCacheWrapper(
            self.workspace, kv_layout="NHD", backend="fa2"
        )
        self.capture = {}

    def forward(self, q, k, v, layer_id, batch):
        m = batch.attn_metadata
        pool = self.pool
        q = q.view(-1, pool.local_qo_heads, pool.head_dim).contiguous()
        k = k.view(-1, pool.local_kv_heads, pool.head_dim).contiguous()
        v = v.view_as(k).contiguous()
        if batch.is_prefill:
            # Plan on the engine stream, never on the overlapping scheduler stream.
            if layer_id == 0:
                self.prefill.plan(
                    m.cuq_cpu,
                    m.cuk_cpu,
                    pool.local_qo_heads,
                    pool.local_kv_heads,
                    pool.head_dim,
                    causal=True,
                    q_data_type=q.dtype,
                    kv_data_type=k.dtype,
                )
            x, y = pool.materialize(k, v, layer_id, m)
            out = self.prefill.run(q, x, y)
            pool.store(x, y, layer_id, m, prefill=True)
            return out
        pool.append(k, v, layer_id, m)
        out = pool.decode(q, layer_id, m)
        pool.store(k, v, layer_id, m, prefill=False)
        return out

    def _metadata(self, slots, lens, cached):
        def cpu(x):
            return torch.tensor(x, dtype=torch.int32, device="cpu", pin_memory=True)

        def gpu(x):
            return x.to(self.pool.device, non_blocking=True)

        q = cpu([0] + [n - c for n, c in zip(lens, cached)]).cumsum(0, dtype=torch.int32)
        k = cpu([0] + lens).cumsum(0, dtype=torch.int32)
        return KIVIMetadata(
            gpu(cpu(slots)),
            gpu(cpu(lens)),
            gpu(cpu(cached)),
            gpu(q),
            gpu(k),
            max(lens),
            sum(lens),
            q,
            k,
        )

    def prepare_metadata(self, batch):
        # Host request enumeration is scheduler bookkeeping only; cache work is
        # entirely batched on device. Padding uses -1, never a writable real slot.
        reqs = batch.padded_reqs
        m = self._metadata(
            [r.table_idx if r.uid >= 0 else -1 for r in reqs],
            [r.device_len if r.uid >= 0 else 1 for r in reqs],
            [r.cached_len if r.uid >= 0 else 0 for r in reqs],
        )
        batch.attn_metadata = m

    def init_capture_graph(self, max_seq_len, bs_list):
        # All captured tensor addresses are graph-owned and stable. Request IDs
        # and lengths are copied on EVERY replay, including when slots reorder.
        for bs in bs_list:
            m = self._metadata([-1] * bs, [1] * bs, [0] * bs)
            m.max_len = self.pool.max_seq_len
            self.capture[bs] = m

    def prepare_for_capture(self, batch):
        batch.attn_metadata = self.capture[batch.size]

    def prepare_for_replay(self, batch):
        src, dst = batch.attn_metadata, self.capture[batch.padded_size]
        dst.slots.copy_(src.slots)
        dst.lens.copy_(src.lens)

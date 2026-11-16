# KIVI KV-cache quantization

Implementation of [KIVI](https://arxiv.org/abs/2402.02750), following the cache
layout and update semantics of [jy-yuan/KIVI](https://github.com/jy-yuan/KIVI)
(main, inspected at `876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6`). This is a serving
implementation for MiniSGL, not a Transformers model replacement. No calibration,
weight quantization, or fine-tuning is required.

## Run

Use the repository's normal installation (PyTorch, Triton, FlashInfer, and the
MiniSGL kernel build). This backend uses **local KIVI-compatible Triton kernels**,
not upstream's `kivi_gemv.gemv_forward_cuda_outer_dim` CUDA GEMV implementation.
It does not require building upstream's extensions or installing its old
Transformers dependencies. Prefill attention uses FlashInfer. A working CUDA
toolkit is needed by MiniSGL's existing JIT kernels; set `CUDA_HOME` if it is not
automatically detected.

```bash
python -m minisgl --model-path Qwen/Qwen3-4B \
  --max-running-requests 8 --max-seq-len-override 4096 \
  --additional-config-path python/minisgl/kernel/kvquant/kivi_2bit.json
```

Use `kivi_4bit.json` for 4-bit keys and values. The backend is selected automatically
when `kivi_config.enabled` is true; explicit `--attention-backend kivi` is also
accepted. Existing configurations without `kivi_config` are unchanged. Do not
combine enabled KIVI and ShadowKV configurations. The root `additional_config.json`
enables ShadowKV, so select a KIVI configuration file instead of that file.

The supplied configurations use **G=32, R=128**, the paper's main experimental
settings (§4.1). For the paper's R32 variant / upstream `example.py` and
`long_context_example.py`, set `residual_length` to **32**. The paper's R64 and
R96 ablations are also supported. `k_bits` and `v_bits` can independently be 2 or
4. Group sizes 32, 64, and 128 are supported if they divide the head dimension;
residual length must be a positive multiple of group size.

Programmatic use:

```python
from minisgl.llm import LLM
from minisgl.core import SamplingParams
from minisgl.kernel.kvquant import KIVIConfig

llm = LLM(
    "Qwen/Qwen3-4B",
    max_running_req=8,
    max_seq_len_override=4096,
    kivi_config=KIVIConfig(enabled=True, k_bits=2, v_bits=2, group_size=32, residual_length=128),
)
outputs = llm.generate(["The capital of France is"], SamplingParams(temperature=0, max_tokens=32))
llm.shutdown()
```

## Quantization and attention

* Keys: affine per-channel quantization over groups of G consecutive tokens.
  Each 32-bit word packs 16 two-bit or 8 four-bit token codes.
* Values: affine per-token quantization over groups of G channels, packed along
  the channel dimension. Each group stores its minimum and scale in the model's
  FP16/BF16 dtype. Quantization arithmetic reproduces upstream's intermediate
  activation-dtype rounding, including round-to-nearest-even code selection.
  Constant groups use code zero and scale zero (avoiding upstream's division by
  zero).
* At prefill, the key quantized prefix ends at `floor(length/R)*R`; values retain
  the last `min(length,R)` tokens in full precision.
* Decode attends to the **previously** quantized prefix plus the residual and
  current token, then flushes newly completed key blocks / the oldest value.
  This ordering follows upstream, rather than prematurely quantizing the tokens
  used in the current attention operation.
* Residuals occupy bounded rings of R+1 tokens. Persistent storage does not keep
  a second full-precision copy of the cache.
* Decode reads packed codes and reconstructs small KV tiles on-chip, never a
  dense full-context KV cache. At most 32 context splits use online softmax and
  an FP32 merge. Negative request slots and inactive splits skip computation
  and writes; merge masks stale scratch during graph replay.
* The optimized **BF16 / head dimension 128 / NVIDIA SM100 / Triton 3.5.1** path
  uses Gluon QK and PV kernels with GQA reuse and bounded persistent QK grids.
  It temporarily stores FP32 logits, costing
  `batch_size * local_query_heads * round_up(max_length, 256) * 4` bytes.
  Its explicit reduction layout and fused/unfused rounding points reproduce
  the previous local decode rather than substituting a tolerance-only match.
  The serving log reports whether optimized or legacy decode was selected.
  FP16, other head dimensions/GPUs/Triton versions, or missing Gluon support
  retain the original fused kernel without the logits buffer; these fallback
  configurations do **not** receive this decode speed optimization.
* Reconstructed decode operands and probabilities stay FP32. This is not
  bitwise-identical upstream attention: upstream casts its softmax probabilities
  to the activation dtype. Matching the **previous local implementation** is
  distinct from matching upstream or full-precision model generation.
* Prefill uses FlashInfer ragged causal attention. Chunk continuation temporarily
  materializes the prior packed context and appends the new chunk. Only newly
  completed quantization groups are written back: existing groups are not
  repeatedly requantized. This dense workspace is transient, per layer, and is
  not used in decode. Chunked and unchunked prefill need not be numerically
  identical because later chunks attend to an already quantized prefix.

## Continuous batching and memory

The KIVI path enables batched/chunked prefill in the scheduler. Decode batches can
contain different lengths and residual-flush boundaries. Request slots remain
stable as batch membership changes; a new request overwrites all its valid
prefix and residual state before decode. Padding has slot -1 and cannot write
cache state. CUDA graphs copy both slot identities and sequence lengths on every
replay. Metadata is batch/graph-owned rather than mutable pool-wide metadata, so
scheduler/engine overlap does not require a new host synchronization.

There are no Python request/token/head loops in quantization or attention. Normal
CPU scheduler enumeration is retained; the model still iterates over layers.
Prefill and decode remain separate scheduling phases, as elsewhere in MiniSGL.

Cache allocation is **request-slot-local**: `max_running_requests * max_seq_len`,
not a dynamically compacted global packed page pool. Reduce those two settings
to reduce persistent allocation. Memory sizing includes bit packing, group
metadata, sequence padding, and residual rings. Initialization reserves the
larger of full-context prefill materialization and eager-decode scratch, plus
resident CUDA-graph scratch. Decode sizing includes optimized FP32 logits,
partials and softmax statistics even when graphs are disabled or eager batches
exceed graph coverage. FlashInfer workspace and a further allowance for
model/graph intermediates are included. Graph batch
sizes are clamped to reachable concurrency. The allowance is not a hard bound
on arbitrary model intermediates; leave additional memory headroom for unusual
model architectures. Repeated chunk continuation reconstructs the prefix each
time, so cumulative materialization traffic is O(prompt_length²/chunk_size);
use larger chunks when memory permits.

Cache writers, dense prefill materialization, and the original split merge retain
signed 32-bit flattened indexing. Pool construction rejects per-layer cache or
maximum partial-output layouts exceeding `2**31 - 1` elements; materialization
also checks the actual dense workspace size before allocation. Reduce request
concurrency/context length or prefill batching if these limits are reached.
Optimized logits use 64-bit row offsets and are not subject to that element
limit (their memory must still fit). Overlap scheduling fences completion after
the final token-pool write and orders prompt copies after preceding engine work
before reusing retired slots; neither requires a new host synchronization.

KIVI automatically selects the **naive prefix cache**, with a warning, because
arbitrary radix-cache token sharing is incompatible with request-local temporal
key groups. Page size 1 and FP16/BF16 activations are required. GQA and local TP
head partitioning are supported; multi-GPU execution should be validated on the
intended deployment. This backend is independent of ShadowKV pruning/offloading.

## Validation

Validation scripts are deliberately not added to this repository. See
[VALIDATION.md](VALIDATION.md) for measured Qwen3-4B runs and independent review. Smoke-test outputs do not establish
benchmark-level quality equivalence to the original paper, and the new Triton
backend does not claim the paper's throughput speedups.

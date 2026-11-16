# KIVI implementation validation

## Environment

Validation used a single NVIDIA B200 (physical GPU 4), PyTorch 2.9.1+cu128,
Triton 3.5.1, FlashInfer 0.5.3, and the repository's existing kernel build.
Model: `Qwen/Qwen3-4B`, revision
`1cfa9a7208912126459214e8b04321603b3df60c`, real BF16 weights.
No test files were added to the repository. All validation scripts and raw logs
were kept under `/tmp` for this implementation session.

## Kernel checks

* Compared packed codes, scales, and minima **bit-for-bit** against the actual
  upstream `quant/new_pack.py::triton_quantize_and_pack_along_last_dim` at upstream
  revision `876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6`.
  All 24 combinations passed: FP16/BF16, K/V widths 2/2, 4/4, 2/4, 4/2,
  and group sizes 32/64/128. Persistent byte estimates also matched allocations.
* Batched decode and cache-materialization checks covered FP16/BF16, 2/4-bit,
  residual lengths 32/96/128, heterogeneous lengths, constant groups, and repeated
  residual flushes. Decode was compared to a dense mathematical reference.
* Captured the actual append → attention → flush sequence and replayed it 110
  times for each mixed-bit configuration, comparing against a dense FP32
  dequantization/attention reference. Covered a 10,001-token starting context,
  residual length 96, non-power-of-two head dimension 96, reordered slots, and
  padding moving between lanes. All checked outputs passed `atol=0.008,
  rtol=0.015` in BF16; padded outputs were exactly zero. The long context exercises
  multiple streamed tiles per split.

Session artifacts: `/tmp/kivi_upstream_check.{py,log}`,
`/tmp/kivi_check.{py,log}`, `/tmp/kivi_graph_check.{py,log}`.
These checks do not establish bitwise equivalence of the complete upstream
attention implementation, which has different softmax and accumulation rounding.

## Qwen3-4B inference

Settings: four request slots, maximum sequence length 2,048, group size 32,
residual length 128, greedy sampling, maximum 48 generated tokens. Three
chat-formatted prompts were run together: a capital question, arithmetic, and
a primary-colors question preceded by a repeated paragraph. The long prompt
required chunk continuation with the KIVI prefill budget of 256. Each run was
followed by a second generation using reused request slots.

| Backend | Persistent KV allocation | Peak PyTorch allocated memory | Three-prompt wall time, graphs on | Reused two-prompt wall time |
|---|---:|---:|---:|---:|
| BF16 FlashInfer baseline | 1.125 GiB | 8.876 GiB | 0.163 s | 0.039 s |
| KIVI 2-bit | 0.282 GiB | 8.003 GiB | 0.970 s | 0.080 s |
| KIVI 4-bit | 0.422 GiB | 8.144 GiB | 0.947 s | 0.083 s |

Graph batch sizes were 1, 2, and 4. Both KIVI configurations also passed with
CUDA graphs disabled, producing the same returned token IDs as their graph runs.
An additional 2-bit R32 graph run passed with overlap scheduling disabled
(peak allocated memory 7.951 GiB).

The capital and arithmetic answers were `The capital of France is Paris.` and
`42` for all three backends. On the long prompt, 4-bit and BF16 returned
`red, blue, and green`; 2-bit R128 returned `red, blue, and yellow`. Thus, the
smoke test demonstrates working quantized inference, **not identical generation
or benchmark-level quality preservation**.

These timings are not controlled throughput benchmarks: baseline prefill used
a 2,048-token budget because the original baseline scheduler does not support
chunk continuation, whereas KIVI used 256-token chunks. The new backend is slower
on this small workload; no claim of reproducing the paper's speedup is made.
The cache allocation comparison includes KIVI scale/min metadata and residuals,
not merely packed payload bytes. Peak memory includes model and workspaces.

Session artifacts: `/tmp/kivi_infer.py`, `/tmp/kivi_infer_{0,2,4}_{0,1}.log`,
`/tmp/kivi_infer_2_1_r32.log` (only the combinations described above were run).

## HTTP continuous serving

Launched the real Qwen3-4B API server with the supplied 2-bit configuration,
four request slots, 2,048-token limit, 256-token prefill budget, overlap scheduling,
and CUDA graphs. Sent 12 staggered streaming requests of heterogeneous prompt
and output lengths, disconnecting three after their first streamed token. All
nine non-canceled requests completed. A subsequent wave of eight requests all
completed, exercising request-slot reuse after cancellation. The server remained
responsive and returned to idle without errors. The server was stopped after
validation; other GPU workloads were not interrupted.

Session artifacts: `/tmp/kivi_serving_check.{py,log}`, `/tmp/kivi_server.log`.

## Fresh-context review

Two separate fresh-context review agents inspected the implementation and
integration against upstream. The first identified workspace under-accounting,
maximum-context graph work, an inherited abort/result double-free, and extra
activation-dtype dequantization rounding. These were addressed by workspace
reservation, bounded streaming splits with inactive masks, identity-based weak
retirement tombstones, and FP32 reconstructed decode operands.

The follow-up review inspected the fixes and additional numerical/graph evidence
and reported **no remaining blocking correctness defect found**. It confirmed
that chunked prefill's quantized-prefix behavior is a documented approximation,
not upstream's full-precision initial-prompt attention. Static request-local
allocation, prefix-cache restrictions, transient dense prefill workspaces, and
multi-GPU validation limitations are documented in README.md.

Session review reports: `/tmp/kivi_review.txt`, `/tmp/kivi_review_followup.txt`.

## Original 64k random-prompt speed comparison (before decode optimization)

A separate controlled run used the same **10 seeded random token-ID prompts**
for BF16 FlashInfer, 2-bit KIVI, and 4-bit KIVI. Each prompt had exactly **65,536
input tokens** and generated **128 tokens**, with greedy sampling and EOS ignored.
Requests ran sequentially (**batch size 1**) on physical B200 GPU 4. All weights
and activations were BF16; KIVI used G=32 and R=128. CUDA graphs were enabled;
overlap scheduling was disabled consistently to obtain exactly 127 decode
forwards per sample (the first output token comes from prefill). Each backend
received a separate full-length warm-up, excluded from the results. All prompts
used seed 20261116 and matched SHA-256
`d722ba7fa8b2bf12d370f6e0d51579dad03d8043622e1752548fadcd0314c873`.

Both backends used an **unchunked 65,536-token prefill**, unlike the earlier small
smoke comparison. Qwen3-4B's configured 40,960-token context and RoPE lookup table
were extended **in memory only** to 65,792 positions; RoPE frequencies/scaling
and on-disk model files were not changed. This is a speed benchmark on random
tokens, not evidence of model quality beyond its configured context.

| Metric | BF16 FlashInfer | KIVI 2-bit | KIVI 4-bit |
|---|---:|---:|---:|
| Mean prefill GPU time | 3.875 s | 3.516 s | 3.514 s |
| Mean decode GPU latency | 5.034 ms/token | 234.363 ms/token | 238.107 ms/token |
| Decode throughput | 198.64 tokens/s | 4.27 tokens/s | 4.20 tokens/s |
| Mean total request wall time | 4.630 s | 33.386 s | 33.856 s |
| End-to-end output throughput | 27.65 tokens/s | 3.83 tokens/s | 3.78 tokens/s |
| Peak PyTorch allocated memory | 21.251 GiB | 13.929 GiB | 15.058 GiB |

Decode latency sample standard deviations were 0.0023, 0.0163, and 0.0242
ms/token respectively. Total wall-time sample standard deviations were 0.029,
0.008, and 0.009 seconds. Decode throughput is pooled over 1,270 measured decode
steps per backend; end-to-end throughput includes all 1,280 output tokens and
the full request wall times. CUDA-event forward timings include attention,
model computation, and sampling; wall time additionally includes scheduler and
result-handling overhead. Model loading and warm-up are excluded.

**Original implementation:** KIVI decode was **46.55× slower at 2-bit** and **47.30×
slower at 4-bit** than the BF16 baseline in this batch-size-one, 64k workload.
Total request latency is **7.21× / 7.31× higher**, despite lower peak allocated
memory. The slightly faster KIVI prefill uses FlashInfer's ragged attention
rather than the baseline's paged attention, and must not be interpreted as an
isolated quantization speedup. The implementation needs substantial decode
kernel optimization before making throughput claims.

This run exposed CUDA's 65,535 grid-z launch limit in the value quantizer at
exactly 65,536 tokens. Token/request indexing was flattened into grid-x without
changing arithmetic, allowing long unchunked prefills. Upstream-exact packing
and the existing graph replay checks were rerun successfully after the fix.
No repository tests were added.

Session artifacts: `/tmp/kivi_bench_64k.py`,
`/tmp/kivi_bench_64k_{bf16,2bit,4bit}.{json,log}`. JSON files retain per-sample
forward/decode timings and output token IDs; random input prompts are
reproducible from the script's seed and token range `[100, 151000)`.

## Optimized decode and final comparison

Execution uses local KIVI-compatible Triton/Gluon kernels, **not** upstream
`kivi_gemv.gemv_forward_cuda_outer_dim`. Prefill uses FlashInfer. The optimized
path separates small-tile QK and PV, reuses reconstructed keys across GQA heads,
and retains the original 256-token online-softmax/split/merge execution order.
It is fail-closed to BF16, head dimension 128, SM100, and Triton 3.5.1; other
configurations use the original decode.

The first optimization candidate passed random tests but changed one real-model
BF16 attention element and eventually a generated token. Compiled-original PTX
instrumentation isolated QK products that the original compiler leaves unfused.
Explicit round-to-nearest assembly now preserves those exact rounding points.
This preserves the previous **local** implementation, not bitwise upstream GEMV
or unquantized BF16 attention. Original packing agreement remains separate.

Final numerical evidence (temporary scripts/logs under `/tmp`, no repository tests):

- 1,296 decode comparisons: zero differences, including fallback configurations.
- 360 FP32 comparisons plus 360 near-constant-group stress comparisons: exact.
- 1,536 graph replays: exact, including reordering, padding, flushes, and reuse.
- 4,572 real Qwen attention calls per width (2-/4-bit): exact against original
  decode; generated IDs also match.
- Captured failing real-model case: logits, partials, LSE, and output now exact.
- B=129, context=524,288, 2,164,260,864-element logits allocation: exact; peak
  allocation 14.183 GiB. Row bases are widened before multiplication.
- All 1,280 generated IDs per width in the ten-prompt benchmark match the
  corresponding original backend (2,560 quantized IDs total). BF16 control IDs
  also match its original run.

A clean comparison finally completed on physical **B200 GPU 1**, with the same
prompts, generation lengths, warm-up policy, and graph/overlap settings as above.
No external compute process appeared during any backend run. An owned
allocation-only CUDA context held 32 GiB of idle reservation memory to avoid
initialization races with other jobs; it launched no kernels. The same
reservation was used for all three backends and is excluded from the per-model
PyTorch allocation figures. Earlier shared-GPU attempts are not used below.

| Metric | BF16 FlashInfer | Optimized 2-bit | Optimized 4-bit |
|---|---:|---:|---:|
| Mean prefill GPU time | 3.857 s | 3.462 s | 3.467 s |
| Mean decode GPU latency | 5.066 ms/token | 13.998 ms/token | 14.250 ms/token |
| Decode throughput | 197.40 tokens/s | 71.44 tokens/s | 70.17 tokens/s |
| Mean request wall time | 4.602 s | 5.336 s | 5.379 s |
| End-to-end output throughput | 27.81 tokens/s | 23.99 tokens/s | 23.80 tokens/s |
| Peak PyTorch allocated memory | 21.251 GiB | 13.929 GiB | 15.058 GiB |

Relative to the original quantized run, decode improved **16.74× / 16.71×** and
request wall time improved **6.26× / 6.29×**. Decode remains **2.76× / 2.81× slower
than BF16**, with approximately **34.5% / 29.1% lower peak allocation**. The new
BF16 control differs from the original decode latency by only 0.63%. As before,
prefill backend differences are not an isolated quantization speedup.

Spills are substantially reduced, not eliminated: the 64k 2-bit specialization
measured 20 QK spills versus 1,486 in the original fused kernel; PV had none.
Additional tuning was stopped rather than broadening the numerical contract.

### Final serving safety review

Independent review found an inherited overlap lifetime problem: the completion
event preceded the final token-pool write, permitting scheduler-stream index
storage to be reused while the engine still consumed it. A safe-index CUDA
reproducer demonstrated an incorrect write with the old fence and a correct
write after re-recording the event following that final write. Subsequently,
100 staggered HTTP requests per width passed with overlap, graph batching,
chunked prefill, slot reuse, and cancellations: **170 completions / 30 aborts**.

The final independent review found no blocking defect in the gated QK/PV
specialization itself, but identified two additional integration boundaries:
retired destination slots could be overwritten before an outstanding lookahead
write, and legacy writers/materialization/merge retained int32 addressing. The
final conservative changes order scheduler-stream prompt copies after preceding
engine work and reject oversized cache/partial/workspace layouts. These are
ordering/bounds fixes, not further numerical or efficiency changes. The clean
benchmark predates these scheduler fences and bounds guards; decode arithmetic
is unchanged. At the user's request, no further GPU iterations were performed
after these final conservative changes; bounds were checked without GPU work.

Artifacts: `/tmp/kivi_bench_64k_{bf16,2bit,4bit}_clean.{json,log}` and matching
`*_clean_audit.json`; `/tmp/kivi_opt_equivalence.log`,
`/tmp/kivi_opt_fp32_equivalence{,_stress}.log`,
`/tmp/kivi_optimized_graph_check.log`, `/tmp/kivi_wide_logits_check.log`,
`/tmp/kivi_model_current_check.log`, `/tmp/kivi_model_shadow_current.log`,
`/tmp/kivi_model_shadow_4bit_current.log`,
`/tmp/kivi_overlap_lifetime_check.{py,json}`, and
`/tmp/kivi_current_serving_stress{,_4bit}.log`. Independent review reports:
`/tmp/kivi_optimized_review.txt`, `/tmp/kivi_optimized_review_followup.txt`, and
`/tmp/kivi_final_review.txt`.

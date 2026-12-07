# What the build contains

The build targets Muse Spark Open (816B total / 42B active MoE, NVFP4 experts, DFlash2 draft) on one 8x H200 node with
TP 8 + EP 8. H200 has no FP4 tensor cores, so every expert GEMM is W4A16: 4-bit weights dequantized to BF16 in the
kernel.

Tags: **[main]** landed in SGLang `main` (#52182, #52465); **[FlashInfer PR]** also proposed to FlashInfer as a
generic op (#9837, open); **[here]** only in this build. Paths are relative to `python/sglang/`.

## MoE

| Component | Files | Status |
|---|---|---|
| Fused NVFP4 W4A16 MoE for decode, verify and small batches: both expert GEMMs, the post-expert RMSNorm and the top-k sum in the kernel | `kernels/jit/csrc/muse_spark/moe_w4a16.cuh`, `kernels/ops/moe/muse_spark_nvfp4_w4a16_moe.py` | [main] [FlashInfer PR] |
| Large-batch variant for prefill and sequence-parallel extends | `moe_w4a16_big.cuh` | [main] [FlashInfer PR] |
| Per-batch dynamic guest experts for the large-batch sequence-parallel MoE: experts of overloaded ranks also run on other ranks | `srt/layers/muse_spark/muse_spark_dynamic_guests.py` | [main] |
| Static EP replica slots: every rank also holds copies of a fixed spread of other ranks' experts (not chosen from load statistics) for decode and verify; dropped automatically above a 262,144-token context to give the KV cache their memory | `srt/layers/muse_spark/muse_spark_dynamic_guests.py`, `muse_spark_fp4_moe.py`, `muse_spark_memory_mode.py` | [here] |
| BF16 expert layers 0 and 61: one persistent kernel per call, weights stored in BF12, a lossless 12.5-bit format (outputs bit-identical to the BF16 weights' run through the same kernel; 1.41 GB less per GPU) | `kernels/jit/csrc/muse_spark/moe_bf16_big.cuh`, `kernels/ops/moe/muse_spark_bf16_moe_big.py`, `moe_group_plan.cuh` | [here] |
| BF16 experts with interleaved gate-up weights (the path BF12 replaces when its kernel applies) | `srt/layers/muse_spark/muse_spark_bf16_moe.py` | [main] |

## Attention

| Component | Files | Status |
|---|---|---|
| Fused SM90 verify attention (draft block rows against the paged FP8 KV cache, sliding-window and global layers) | `srt/layers/muse_spark/fused/attn_srv.py` | [main] as `verify_attention.cuh` |
| Fused SM90 extend / prefill attention | `srt/layers/muse_spark/fused/pfa.py` | [main] as `extend_attention.cuh` |
| Attention metadata for decode and verify built by one kernel per step | `kernels/ops/attention/metadata.py`, `srt/layers/attention/flashattention_backend.py` | [here] |

## Communication, norms and sequence parallelism

| Component | Files | Status |
|---|---|---|
| Sequence-parallel prefill: extend tokens split across the TP ranks, experts exchanged by symmetric-memory pushes | `srt/layers/muse_spark/muse_spark_sp_experts.py`, `srt/layers/layernorm_sp.py` | [main] |
| All-gather fused with the pre-expert RMSNorm; the FFN-boundary all-gather + norm + residual kernel already in v0.5.23 extended | `kernels/jit/csrc/muse_spark/all_gather_rmsnorm.cuh`, `all_gather_norm_residual.cuh` | [here] |
| o_proj all-reduce fused with the attention-boundary norms, decode and verify | `kernels/jit/csrc/muse_spark/all_reduce_norm_residual.cuh`, `kernels/ops/communication/muse_spark_all_reduce_norm_residual.py` | [here] |
| SP o_proj weights gathered per layer on a copy engine instead of resident full copies (long-context memory mode) | `srt/layers/muse_spark/muse_spark_sp_o_proj_gather.py` | [here] |
| Shared PTX helpers for the NVRTC kernels | `kernels/jit/csrc/muse_spark/ptx.cuh`, `kernels/jit/muse_spark_cuda.py` | [main] |

## Speculative decoding (DFlash2)

| Component | Files | Status |
|---|---|---|
| Mixed verify: running requests' draft blocks verified inside the prefill forward of a mixed step | `srt/speculative/dflash_worker_v2.py` | [here] |
| Token-tree verify for greedy requests: an 8-node tree built from the draft's candidates, verified in one pass | `srt/speculative/dflash_tree.py` | [here] |
| Draft fast path: candidate selection and the draft's convolution and projections as dedicated kernels | `kernels/jit/csrc/muse_spark/dflash_cand.cuh`, `dflash_conv.cuh`, `srt/models/dflash.py` | [here] |
| Sampled verify on the vocabulary-shard top-k: no full-vocabulary gather, sparse draft distribution, block verification | `kernels/ops/speculative/sparse_verify.py` | [here] |
| Sampled copy drafts: a sampled chain row whose last 16 tokens occur earlier in its sequence drafts the tokens that followed, verified against a point mass, so sampling stays exact | `kernels/ops/speculative/copy_draft.py`, `srt/speculative/dflash_copy_draft.py` | [here] |
| Online per-depth temperature calibration of the draft's sampled proposal, learned from the verifies (exact for any proposal) | `kernels/ops/speculative/proposal_calib.py` | [here] |

## Dense GEMMs

| Component | Files | Status |
|---|---|---|
| Small-M BF16 GEMV for the decode and verify projections and the router, on H200 for this model only | `kernels/ops/gemm/hopper_bf16_small_m_gemv.py`, `srt/layers/quantization/unquant.py` | [here] |

## Serving runtime

| Component | Files | Status |
|---|---|---|
| HiCache: contiguous pages coalesced in the staged write-back | `kernels/jit/csrc/kvcacheio/staged_write_back.cuh`, `srt/mem_cache/pool_host/mha.py` | [main] (#52465) |
| Long-context memory mode: above a 262,144-token context, replica slots off and o_proj gathered; every switch's freed GiB and tokens logged at boot | `srt/layers/muse_spark/muse_spark_memory_mode.py` | [here] |
| Runtime headroom: memory kept free for runtime allocations, and the caching allocator's freed blocks released when free memory runs low | `srt/model_executor/runner_utils/runtime_headroom.py` | [here] |
| KV capacity check at boot, against the context length, with what took the memory | `srt/model_executor/model_runner_components/kv_capacity_check.py` | [here] |
| Prefill delayer: no idle all-gathers, and no holding back a pass that already prefills | `srt/managers/schedule_policy.py`, `srt/managers/prefill_delayer.py` | [here] |
| Chat prompts encoded through the segment cache | `srt/entrypoints/openai/parallel_prompt_encode.py` | [here] |
| Warmup of multi-request prefill shapes and input-logprob chunks | `srt/entrypoints/warmup.py` | [here] |
| `--disable-cuda-graph-padding` captures batch sizes 1-32 exactly and pads above | `srt/arg_groups/cuda_graph_hook.py`, `memory_hook.py` | [here] |

## Switches

The release keeps five environment switches:

- three that the Muse Spark hook turns on for its own launches, so other models keep stock behavior:
  `SGLANG_ENABLE_FINE_PREFILL_GRAPH_BUCKETS`, `SGLANG_CUSTOM_AR_PULL_REDUCE_SCATTER`, `SGLANG_HOPPER_SMALL_M_GEMV`;
- two memory trade-offs that the boot log points to when the KV pool is short: `SGLANG_MUSE_EP_REPLICAS` (static replica
  slots per MoE layer; default 6, or 0 above a 262,144-token context) and `SGLANG_MUSE_SP_O_PROJ_GATHER` (default on
  above a 262,144-token context only).

Every other path is on whenever its support conditions hold.

## Exactness

- Greedy: at concurrency 1, the build's teacher-forced logit check on a fixed set of OKC-style sequences produces a dump
  byte-identical to that of the contest build plus BF12 alone, so the kernel stack, the sampled paths and the
  calibration do not change greedy numerics. BF12 runs
  layers 0 and 61 through a different kernel than the BF16 path it replaces, so their arithmetic order differs; against
  an FP64 reference its error distribution is at or below that path's on all 92 tested shapes (worst element 0.80 ulp
  against 1.01).
- Sampling: copy drafts verify against a point mass, calibration changes only the proposal, and block verification uses
  the proposal it sampled from, so every sampled token follows the target distribution. Chi-square tests of the
  sampled output distribution passed for copy drafts (Holm-adjusted min p 0.93) and for calibration (0.50).

# Reproducing the measurements (8x H200)

## 1. Code

The build is SGLang v0.5.23 (`297e54fd105e974cdf401e5b4d20253a22c16f90`) plus this repository's patch:

```bash
git clone https://github.com/sgl-project/sglang.git && cd sglang
git checkout 297e54fd105e974cdf401e5b4d20253a22c16f90
git apply --check /path/to/patches/muse-spark-full.diff && git apply /path/to/patches/muse-spark-full.diff
```

The measurements ran in the challenge's serving image,
`lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f` (SGLang v0.5.23, editable
install in `/sgl-workspace/sglang`), with that tree reset to v0.5.23 and patched before each launch.

## 2. Models

Unchanged weights: `Muse-Spark-Open-816B-A42B-NVFP4` (target) and `RadixArk/Muse-Spark-Open-DFlash2` (draft).

## 3. Server

This is the AgentX recipe for Muse Spark on H200 (InferenceX `musespark/sglang/h200-fp4-mtp/agentic.yaml`), with the
organizer sweep's two additions and this build's flags last (later flags win). No `--context-length`: the model's
1,048,576-token context stays on, which turns on the long-context memory mode (see ARCHITECTURE.md).

```bash
ulimit -n 65536
python3 -m sglang.launch_server \
  --model-path /models/Muse-Spark-Open-816B-A42B-NVFP4 \
  --served-model-name meta-models/Muse-Spark-Open-816B-A42B-NVFP4 --trust-remote-code \
  --tensor-parallel-size 8 --expert-parallel-size 8 \
  --quantization modelopt_fp4 --moe-runner-backend marlin --fp4-gemm-backend marlin \
  --attention-backend fa3 --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.85 \
  --speculative-algorithm DFLASH --speculative-draft-model-path /models/Muse-Spark-Open-DFlash2 \
  --speculative-draft-attention-backend fa4 --speculative-num-draft-tokens 8 \
  --mm-feature-transport cpu --reasoning-parser muse --tool-call-parser muse \
  --watchdog-timeout 3600 --enable-metrics \
  --enable-hierarchical-cache \
  --cuda-graph-backend-prefill breakable --tokenizer-worker-num 4 \
  --schedule-policy fcfs --swa-full-tokens-ratio 0.15 --hicache-size 216 \
  --chunked-prefill-size 32768 --max-prefill-tokens 32768 \
  --enable-prefill-delayer --prefill-delayer-queue-min-ratio 0.2 \
  --prefill-delayer-max-delay-ms 100 --prefill-delayer-max-delay-passes 6 --prefill-max-requests 32 \
  --max-running-requests 24 --cuda-graph-max-bs-decode 128 \
  --speculative-use-block-verification \
  --host 0.0.0.0 --port 30000
```

The same flags were used at every concurrency; `receipts/flags/agentx_extra_flags.txt` is the flag file as run.

## 4. Load

The AgentX client: aiperf on the public `semianalysis_cc_traces_weka_062126` traces, one run per concurrency, with the
recipe's warmup grace period.

```bash
aiperf profile --url http://localhost:30000 --model meta-models/Muse-Spark-Open-816B-A42B-NVFP4 \
  --tokenizer /models/Muse-Spark-Open-816B-A42B-NVFP4 --tokenizer-trust-remote-code \
  --concurrency 48 --benchmark-duration 1800 --warmup-grace-period 3600 \
  --server-metrics http://localhost:30000/metrics \
  --public-dataset semianalysis_cc_traces_weka_062126 --output-artifact-dir ./aiperf_artifacts
```

The requests carry only `ignore_eos`, `max_tokens` and `stream`, so the server samples every request with the model's
generation_config defaults (temperature 1.0, top_k 64, top_p 1).

Per point: ITL = (latency - TTFT) / (output tokens - 1) per request, p90 by linear interpolation; throughput =
(all input + output tokens) / (last end - first start) / 8 GPUs.

## 5. Score

```bash
python3 tools/agentx_score.py receipts/runs/agx_fin_u8 receipts/runs/agx_fin_u16 \
  receipts/runs/agx_cand_u32 receipts/runs/agx_fin_u48
```

It prints the score against the organizer's stock machines A, B and their geometric mean C, the reading of every rung
and the TTFT margin. The formula is in the script's docstring; it reproduces the published AgentX scores.

## 6. Comparison runs

The follow-up build of pjmullin3's contest entry was run from its published patch and launch profile, unmodified, on
the same node as the paired run of this build: same image, same client, one arm after the other.
`receipts/runs/agx_pj*` are those runs.

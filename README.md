# Muse Spark serving on H200, built on SGLang

Base: SGLang v0.5.23 (`297e54fd10`). Hardware: one 8x H200 node.

This is my serving entry for the [Muse Spark Open Kernel Challenge](https://openkernelchallenge.dev/), without the
challenge's 400 KB patch limit and extended for sampled agentic serving (the AgentX sweep). I won **first place in
the serving track** ([final standings](https://openkernelchallenge.dev/#leaderboard)). On the organizers' held-out
reruns the entry scored **4.4164x** over stock SGLang (median of three). Part of it has since landed in SGLang; the
rest is here, as one patch on v0.5.23.

## Merged upstream

| Pull request | What | Status |
|---|---|---|
| [sgl-project/sglang#52182](https://github.com/sgl-project/sglang/pull/52182) | Hopper (H200) serving path: fused W4A16 NVFP4 MoE (small and large batch, dynamic guest experts), fused verify and prefill attention, BF16 experts, sequence-parallel prefill | merged 2026-12-02 |
| [sgl-project/sglang#52465](https://github.com/sgl-project/sglang/pull/52465) | HiCache: contiguous pages coalesced in the staged write-back | merged 2026-12-03 |
| [flashinfer-ai/flashinfer#9837](https://github.com/flashinfer-ai/flashinfer/pull/9837) | The W4A16 MoE kernels as a generic SM90 FlashInfer op | open |

Both SGLang PRs are on `main` but not yet in a tagged release: v1.0.0 (2026-12-04) does not include them.
[ARCHITECTURE.md](ARCHITECTURE.md) tags every component of this build as upstream or not.

## Contest results

The challenge judged every entry with fixed launch settings: `--context-length 131072`, at most 32 running requests,
decode CUDA graphs up to batch 32, and peak GPU memory at most 2 GB above stock SGLang. The contest entry (challenge
pull request #2) was optimized for exactly these settings. **Final standings: first place**
([openkernelchallenge.dev](https://openkernelchallenge.dev/#leaderboard), 2026-12-07).

After the challenge the organizers reran the top 30 entries three times on held-out data:

| Organizer measurement | This entry |
|---|---:|
| **Reruns on held-out data: median** (the three reruns) | **4.4164x** (4.4420, 4.4055, 4.4164) |
| Public leaderboard: one scored run on the public workload | 4.1233x |
| Peak GPU memory against stock SGLang in the reruns (limit: 2 GB above stock) | **1.91 GB below stock** |

The organizers also ran the top 30 entries through an AgentX sweep, outside the challenge's rules (no context limit, up
to 128 running requests, every request sampled). The contest entry did not start there: tuned for the judged settings,
it spends memory on speed (resident expert replicas and o_proj copies, an exact CUDA graph for every batch size, a small
sliding-window pool), which at a 1M context and 128 requests leaves no room for the KV cache. The build in this
repository makes those trade-offs depend on the context length.

The organizers' files (`reruns.csv`, `agentx.csv`, `agentx-points.csv`) and the final standings are in
[receipts/official/](receipts/official/).

## AgentX results

Measured with the AgentX recipe for Muse Spark on H200 and its public agentic-coding traces; every request is sampled
(temperature 1.0, top_k 64). For comparison I ran the strongest published AgentX build I know of, the follow-up build
of pjmullin3's contest entry ([pjmullin3/muse-spark-sglang-followup](https://github.com/pjmullin3/muse-spark-sglang-followup)),
from its published patch and launch profile on the same node, back to back.

| Users | Run | This build: tok/s/GPU, ITL p90, TTFT p90 | Follow-up build: tok/s/GPU, ITL p90, TTFT p90 |
|---:|---|---|---|
| 8 | 900 s, follow-up first | 5,962, 4.82 ms, 0.48 s | 6,042, 4.82 ms, 0.38 s |
| 16 | 900 s, this build first | 10,168, 8.12 ms, 0.66 s | 9,970, 8.05 ms, 0.59 s |
| 32 | 900 s, earlier builds on both sides | 23,093, 13.70 ms, 2.38 s | 23,799, 15.72 ms, 0.95 s |
| 48 | 1800 s, pair A, follow-up first | **29,314, 14.14 ms**, 6.15 s | 29,219, 20.08 ms, 4.04 s |
| 48 | 1800 s, pair B, this build first | **29,668, 13.83 ms**, 5.86 s | 29,178, 18.96 ms, 4.67 s |

Stock v0.5.23 on the same recipe at 48 users: 6,148 tok/s/GPU, ITL p90 48.0 ms, TTFT p90 156.8 s.

AgentX-style score (`tools/agentx_score.py`, the published formula against the organizer's stock machines), with the
u8, u16 and u32 points above and either 48-user pair:

| | Stock A | Stock B | Stock C |
|---|---:|---:|---:|
| This build (pair A / pair B) | **4.20 / 4.24** | **4.20 / 4.24** | **4.20 / 4.24** |
| Follow-up build (pair A / pair B) | 4.11 / 4.13 | 4.03 / 4.03 | 4.07 / 4.08 |

For context, organizer-scored AgentX results topped out at 2.94 (PR #30), and the follow-up reports 4.08 on its own node.

Where the difference comes from:

- **Lower ITL at 48 users.** This build's 48-user ITL p90 (13.8-14.1 ms) is below the stock 8-user rung's 16.9 ms, so
  that rung reads its 48-user throughput; the follow-up's (19.0-20.1 ms) is above, so its rung is interpolated lower
  (5.88 against 5.31 on stock A). The other four rungs are within 2 % of each other.
- **Memory goes to the KV cache.** At the full 1M context the long-context memory mode drops the replica slots and the
  resident o_proj copies, and BF12 saves 1.41 GB per GPU: the KV pool holds 6.10M tokens against 4.61M.
- **Speculation.** Server-side acceptance length at 48 users: 3.48 against 3.42-3.44.

## Usage

The whole build is one patch on SGLang v0.5.23, `patches/muse-spark-full.diff`:

```bash
git clone https://github.com/sgl-project/sglang.git && cd sglang
git checkout 297e54fd105e974cdf401e5b4d20253a22c16f90   # v0.5.23
git apply --check /path/to/this/repo/patches/muse-spark-full.diff
git apply /path/to/this/repo/patches/muse-spark-full.diff
```

The launch command and the load generator are in [REPRODUCE.md](REPRODUCE.md). The Muse Spark kernels and the DFlash2
paths turn on by themselves for Muse Spark on H200. The runtime changes (prefill delayer, CUDA graph sizes, HiCache
write-back, chat prompt encoding, warmup) apply to every model.

## How it was built

During the challenge I built a multi-agent workflow on the open-source [humanize](https://github.com/humanfia/humanize)
tool to move fast, and wrote and tuned the Hopper kernels with the open-source
[Kernel Design Agents (KDA)](https://github.com/NVlabs/kda), with Claude (Anthropic) as the coding agent.

## Where to look

| If you want | Open |
|---|---|
| Every component, its files and whether it is upstream | [ARCHITECTURE.md](ARCHITECTURE.md) |
| The commands behind the numbers | [REPRODUCE.md](REPRODUCE.md) |
| The raw files of every number above | [receipts/](receipts/INDEX.md); the organizers' own files in `receipts/official/` |
| The score from those files | `python3 tools/agentx_score.py receipts/runs/agx_fin_u8 receipts/runs/agx_fin_u16 receipts/runs/agx_cand_u32 receipts/runs/agx_fin_u48` |
| The patch | `patches/muse-spark-full.diff` |

## Acknowledgments

- The SGLang maintainers, especially BBuf, for reviewing and merging the upstream PRs.
- Paradigm, Meta and Andromeda for the challenge; InferenceX and SemiAnalysis for the AgentX recipe and traces.
- [pjmullin3](https://github.com/pjmullin3)'s [follow-up build](https://github.com/pjmullin3/muse-spark-sglang-followup):
  the proposal temperature calibration is ported from it, and the sampled copy drafts follow its design.
- [notnitsuj](https://github.com/notnitsuj) (challenge PR #30): the sampled prompt lookup that design builds on.
- [gauravjain14/muse-okc-submissions](https://github.com/gauravjain14/muse-okc-submissions): the starting point of the
  W4A16 MoE kernel and the verify attention tile; its NOTICE is reproduced in the patch (`THIRD_PARTY_NOTICES`).
- [PhilippMarquardt](https://github.com/PhilippMarquardt): the XOR pre-encoded NVFP4 decode (XDEC) in the W4A16 MoE
  kernel.

## License

Apache License 2.0; see [LICENSE](LICENSE).

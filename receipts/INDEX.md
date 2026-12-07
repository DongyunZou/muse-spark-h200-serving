# Receipts

The files behind the numbers in the README.

## Runs (`runs/`)

Each directory holds `metrics.json` (the point's throughput, ITL and TTFT percentiles, server counters),
`mem_peak.txt` (peak memory per GPU, sampled once a second) and `aiperf_artifacts/profile_export_aiperf.{json,csv}`
(aiperf's own summary).

| Directory | Build | Users | Duration | Pairing (same node, back to back) |
|---|---|---:|---:|---|
| `agx_pjf_u48` | follow-up build (pjmullin3) | 48 | 1800 s | pair A, first |
| `agx_fin_u48` | this build | 48 | 1800 s | pair A, second |
| `agx_finr_u48` | this build | 48 | 1800 s | pair B, first |
| `agx_pjr_u48` | follow-up build (pjmullin3) | 48 | 1800 s | pair B, second |
| `agx_cand_u32` | an earlier candidate of this build (before the kernel stack, BF12, calibration and block verification) | 32 | 900 s | pair, first |
| `agx_pjc_u32` | follow-up build (pjmullin3) | 32 | 900 s | pair, second |
| `agx_fin_u16` | this build | 16 | 900 s | pair, first |
| `agx_pjf_u16` | follow-up build (pjmullin3) | 16 | 900 s | pair, second |
| `agx_pjf_u8` | follow-up build (pjmullin3) | 8 | 900 s | pair, first |
| `agx_fin_u8` | this build | 8 | 900 s | pair, second |
| `agx_sx_u48` | stock SGLang v0.5.23, AgentX recipe | 48 | 900 s | not paired |

- The follow-up's runs used its published `champion_readable.diff` and its published launch profile and environment,
  unmodified.
- One request per 48-user run, on both sides, returned an empty completion (`InvalidInferenceResultError` in
  `metrics.json`).

## Organizer results (`official/`)

`reruns.csv`, `agentx.csv`, `agentx-points.csv` and `README.md`, unchanged, from the `serving` branch of
github.com/paradigmxyz/muse-spark-open-kernel-challenge: the organizers' three post-challenge reruns of the top 30
entries, and their AgentX sweep of the same entries. This entry is the `DongyunZou` row (pull request #2).
`final_standings.md`: the final places and prizes as posted on openkernelchallenge.dev on 2026-12-07.

## Flags (`flags/`)

`agentx_extra_flags.txt`: the flags appended to the AgentX recipe for every run of this build (REPRODUCE.md section 3).

#!/usr/bin/env python3
"""AgentX-style score of one build from its per-concurrency measurements.

Usage:
    python3 tools/agentx_score.py receipts/runs/<u8 run> receipts/runs/<u16 run> ...

Each argument is a run directory holding a metrics.json with tok_s_per_gpu, itl_p90_ms and ttft_p90_s; the user count
comes from the directory name's _u<N> suffix. The score is computed against the organizer's stock reference machines
A and B and their geometric mean C, with the published AgentX formula:

  * interactivity I = 1000 / ITL p90 (tok/s/user), throughput X = input + output tok/s/GPU;
  * for each stock point, read the build's X at the stock point's I on its (I, X) points: piecewise log-log interpolation,
    clamped flat to its lowest- or highest-I point outside their range (no Pareto pruning);
  * score = geometric mean over u in {1, 8, 16, 32, 48} of build X / stock X;
  * 2x TTFT rule: a point whose TTFT p90 exceeds twice the stock's is dropped from the curve and its own rung is capped
    at its own X; the score is the lower of the two evaluations.

With fewer than five points the curve has only those points, so rungs that fall between them are interpolated.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

# Organizer stock reference: (users, tok/s/GPU, ITL p90 ms, TTFT p90 s) on machines A and B.
_STOCK_A = [(1, 1998.6, 6.84, 2.920), (8, 4987.2, 17.85, 2.029), (16, 6746.0, 24.96, 7.790),
            (32, 7817.0, 34.09, 79.607), (48, 9165.1, 32.39, 93.683)]
_STOCK_B = [(1, 1957.8, 6.84, 2.494), (8, 4943.8, 15.99, 1.689), (16, 6773.7, 23.50, 9.205),
            (32, 7959.8, 32.00, 64.340), (48, 9203.9, 34.05, 91.167)]


def _points(rows):
    return {u: {"x": x, "itl": i, "ttft": t} for u, x, i, t in rows}


STOCKS = {"A": _points(_STOCK_A), "B": _points(_STOCK_B)}
STOCKS["C"] = {
    u: {k: math.sqrt(STOCKS["A"][u][k] * STOCKS["B"][u][k]) for k in ("x", "itl", "ttft")} for u in STOCKS["A"]
}


def _read_curve(points, interactivity):
    """points: [(I, X, users)]. The build's X at the given interactivity, and how it was read."""
    pts = sorted(points, key=lambda p: (p[0], -p[1]))
    if interactivity <= pts[0][0]:
        return pts[0][1], f"clamp to u{pts[0][2]}"
    if interactivity >= pts[-1][0]:
        return pts[-1][1], f"clamp to u{pts[-1][2]}"
    for (i0, x0, u0), (i1, x1, u1) in zip(pts, pts[1:]):
        if i0 <= interactivity <= i1:
            if i1 == i0:
                return max(x0, x1), f"u{u0}"
            w = (math.log(interactivity) - math.log(i0)) / (math.log(i1) - math.log(i0))
            return math.exp(math.log(x0) + w * (math.log(x1) - math.log(x0))), f"u{u0}-u{u1}"
    raise AssertionError("unreachable")


def score(build, stock, ttft_cap=2.0):
    """build: {users: {"x", "itl", "ttft"}}. Returns (score, [(users, ratio, how)], violated users)."""
    violated = [u for u in stock if u in build and build[u]["ttft"] > ttft_cap * stock[u]["ttft"]]
    every = [(1000.0 / p["itl"], p["x"], u) for u, p in sorted(build.items())]
    kept = [p for p in every if p[2] not in violated]

    def evaluate(points, cap_violated):
        rungs = []
        for u in sorted(stock):
            x, how = _read_curve(points, 1000.0 / stock[u]["itl"])
            if cap_violated and u in violated and build[u]["x"] < x:
                x, how = build[u]["x"], f"capped at u{u}"
            rungs.append((u, x / stock[u]["x"], how))
        return math.exp(sum(math.log(r) for _, r, _ in rungs) / len(rungs)), rungs

    full = evaluate(every, cap_violated=False)
    if not violated or not kept:
        return (*full, violated)
    excl = evaluate(kept, cap_violated=True)
    return (*min(full, excl, key=lambda s: s[0]), violated)


def load_run(path):
    m = json.loads((Path(path) / "metrics.json").read_text())
    users = int(re.search(r"_u(\d+)$", Path(path).name).group(1))
    return users, {"x": m["tok_s_per_gpu"], "itl": m["itl_p90_ms"], "ttft": m["ttft_p90_s"]}


def main(argv):
    if not argv:
        sys.exit(__doc__)
    build = dict(load_run(p) for p in argv)
    print("points: " + ", ".join(
        f"u{u} {p['x']:,.0f} tok/s/GPU, ITL p90 {p['itl']:.2f} ms, TTFT p90 {p['ttft']:.2f} s" for u, p in sorted(build.items())
    ))
    for name, stock in STOCKS.items():
        s, rungs, violated = score(build, stock)
        ttft = " ".join(f"u{u} {build[u]['ttft'] / (2 * stock[u]['ttft']):.2f}" for u in sorted(build))
        print(f"stock {name}: score {s:.4f}  violated {violated}")
        print("   rungs: " + "  ".join(f"u{u} {r:.2f} ({how})" for u, r, how in rungs))
        print(f"   TTFT p90 / (2 x stock), < 1 passes: {ttft}")


if __name__ == "__main__":
    main(sys.argv[1:])

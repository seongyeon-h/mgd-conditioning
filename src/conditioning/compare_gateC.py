#!/usr/bin/env python
"""Gate C — paired comparison of MGBench-88 structures, adapter ON vs frozen.

The two conditions were generated from the SAME cached trunk features with the
same sampling settings, so every complex is its own control and complex-level
difficulty cancels. That makes the per-complex difference the honest statistic;
difference-of-medians is not, because the score distribution is bimodal
(EXP-05).

Reports both row-weighted and system-weighted figures. MGBench-88 is only 40
protein-pair systems and two of them are half the rows, so a row-weighted number
mostly reports how those two behaved (EXP-04).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ACCEPT = 0.23      # CAPRI "acceptable" — the usual PPI success line
MEDIUM = 0.49      # CAPRI "medium"


def load(p):
    return {r["complex_id"]: r for r in
            (json.loads(l) for l in Path(p).open(encoding="utf-8"))}


def sysid(r):
    return r.get("_pair") or r.get("pdb_id", "")[:4]


def rate(vals, thr):
    return 100.0 * float(np.mean(np.asarray(vals) >= thr)) if len(vals) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--on", required=True)
    ap.add_argument("--off", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--key", default="dockq")
    args = ap.parse_args()

    on, off = load(args.on), load(args.off)
    meta = {json.loads(l)["complex_id"]: json.loads(l)
            for l in Path(args.jsonl).open(encoding="utf-8")}
    ids = [c for c in on if c in off]

    def get(d, c, k):
        v = d[c].get(k)
        return float(v) if isinstance(v, (int, float)) else None

    k = args.key
    pairs = [(c, get(on, c, k), get(off, c, k)) for c in ids]
    pairs = [(c, a, b) for c, a, b in pairs if a is not None and b is not None]
    print(f"paired complexes: {len(pairs)} / {len(ids)}   metric = {k}\n")

    A = np.array([a for _, a, _ in pairs])
    B = np.array([b for _, _, b in pairs])
    d = A - B

    print(f"{'':<22}{'frozen':>10}{'adapter':>10}{'Δ':>10}")
    print(f"{'median':<22}{np.median(B):>10.3f}{np.median(A):>10.3f}"
          f"{np.median(A) - np.median(B):>+10.3f}")
    print(f"{'mean':<22}{B.mean():>10.3f}{A.mean():>10.3f}{d.mean():>+10.3f}")
    print(f"{'acceptable (>=0.23)':<22}{rate(B, ACCEPT):>9.1f}%"
          f"{rate(A, ACCEPT):>9.1f}%{rate(A, ACCEPT) - rate(B, ACCEPT):>+9.1f}p")
    print(f"{'medium+ (>=0.49)':<22}{rate(B, MEDIUM):>9.1f}%"
          f"{rate(A, MEDIUM):>9.1f}%{rate(A, MEDIUM) - rate(B, MEDIUM):>+9.1f}p")

    # the honest per-complex statistic
    win = int((d > 0.01).sum())
    loss = int((d < -0.01).sum())
    tie = len(d) - win - loss
    print(f"\nper-complex: adapter wins {win}, loses {loss}, tie {tie}"
          f"   (|Δ| <= 0.01 counted as tie)")
    print(f"median of per-complex Δ: {np.median(d):+.4f}")
    # sign test, exact binomial, two-sided
    n = win + loss
    if n:
        from math import comb
        p = sum(comb(n, i) for i in range(min(win, loss) + 1)) / 2 ** (n - 1)
        print(f"sign test on {n} decided pairs: p = {min(p, 1.0):.4f}")

    # system-weighted
    sysmap = defaultdict(list)
    for (c, a, b) in pairs:
        q = tuple(sorted(e["protein"]["sequence"] for e in
                         meta[c]["sequences"] if "protein" in e))
        sysmap[q].append((a, b))
    sa = np.array([np.mean([x[0] for x in v]) for v in sysmap.values()])
    sb = np.array([np.mean([x[1] for x in v]) for v in sysmap.values()])
    print(f"\nsystem-weighted ({len(sysmap)} protein-pair systems)")
    print(f"{'median':<22}{np.median(sb):>10.3f}{np.median(sa):>10.3f}"
          f"{np.median(sa) - np.median(sb):>+10.3f}")
    print(f"{'acceptable (>=0.23)':<22}{rate(sb, ACCEPT):>9.1f}%"
          f"{rate(sa, ACCEPT):>9.1f}%{rate(sa, ACCEPT) - rate(sb, ACCEPT):>+9.1f}p")
    print(f"{'medium+ (>=0.49)':<22}{rate(sb, MEDIUM):>9.1f}%"
          f"{rate(sa, MEDIUM):>9.1f}%{rate(sa, MEDIUM) - rate(sb, MEDIUM):>+9.1f}p")

    big = sorted(pairs, key=lambda t: -(t[1] - t[2]))
    print("\nlargest gains")
    for c, a, b in big[:6]:
        print(f"  {c:<22}{b:>8.3f} -> {a:>6.3f}   {a - b:+.3f}")
    print("largest losses")
    for c, a, b in big[-6:]:
        print(f"  {c:<22}{b:>8.3f} -> {a:>6.3f}   {a - b:+.3f}")


if __name__ == "__main__":
    main()

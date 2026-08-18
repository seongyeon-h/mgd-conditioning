#!/usr/bin/env python
"""How small an effect can MGBench-88 actually detect?

Four separate objectives have now each improved their own proxy and shown nothing
on structure (distogram, diffusion, pocket, and probably LoRA). Before concluding
anything from that, the benchmark's own resolution has to be known: "no effect
detected" is only informative if the instrument could have detected one.

Two things limit it, and they compound.

  ceiling   EXP-09 §12.4 counted 52 of 88 rows under 400 tokens with frozen DockQ
            median 0.934. A row already at 0.98 cannot move up, so it contributes
            variance to the paired test and no possible signal.

  n and SD  the paired sign test and the paired mean both scale with the spread of
            the per-complex delta, which is large because the DockQ distribution
            is bipolar (near 0 or near 1) rather than concentrated.

This reads the SDs off the comparisons already run rather than assuming them, then
reports the minimum detectable effect for the full set and for the subset that has
any headroom at all.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from math import comb, sqrt

import numpy as np


def load(p):
    out = {}
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        if r.get("dockq") is not None:
            out[r["complex_id"]] = r
    return out


def sign_p(w, l):
    n = w + l
    if n == 0:
        return float("nan")
    return min(1.0, 2 * sum(comb(n, k) for k in range(0, min(w, l) + 1)) / 2 ** n)


def mde_paired(sd, n, alpha=0.05, power=0.80):
    """Minimum detectable paired mean difference: (z_a/2 + z_b) * sd / sqrt(n).
    Normal approximation, which is generous here since the delta distribution is
    heavy-tailed, so the true requirement is worse than this."""
    return (1.959964 + 0.8416212) * sd / sqrt(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", default="data/m0_off.jsonl")
    ap.add_argument("--ceiling", type=float, default=0.90)
    ap.add_argument("--conds", default="")
    args = ap.parse_args()

    froz = load(args.frozen)
    dq = np.array([froz[k]["dockq"] for k in sorted(froz)])
    print(f"frozen reference: n={len(dq)}  DockQ median {np.median(dq):.4f}  "
          f"mean {dq.mean():.4f}")
    print(f"\n--- how much of the benchmark can move at all ---")
    for lo, hi, label in ((args.ceiling, 1.01, "at ceiling"),
                          (0.49, args.ceiling, "medium, has room"),
                          (0.10, 0.49, "borderline"),
                          (-0.01, 0.10, "total failure")):
        m = (dq >= lo) & (dq < hi)
        print(f"  {label:<20} {int(m.sum()):3d} rows  {100*m.mean():5.1f}%"
              f"   headroom to 1.0: median {1 - np.median(dq[m]) if m.any() else float('nan'):.3f}")
    ceil = dq >= args.ceiling
    print(f"\n  {int(ceil.sum())} of {len(dq)} rows ({100*ceil.mean():.1f}%) sit at "
          f">= {args.ceiling} and can contribute variance but essentially no signal.")

    conds = [c for c in args.conds.split(",") if c] or sorted(
        p for p in glob.glob("data/m0_on_*.jsonl"))
    if not conds:
        print("\nno condition files to estimate the SD from")
        return

    print(f"\n--- observed per-complex delta spread, from runs already done ---")
    sds, sds_room = [], []
    for p in conds:
        if not os.path.exists(p):
            continue
        d = load(p)
        ks = sorted(set(d) & set(froz))
        a = np.array([d[k]["dockq"] for k in ks])
        b = np.array([froz[k]["dockq"] for k in ks])
        delta = a - b
        room = b < args.ceiling
        w = int((delta > 1e-6).sum()); l = int((delta < -1e-6).sum())
        name = os.path.basename(p)[len("m0_on_"):-len(".jsonl")]
        print(f"  {name:<26} n={len(ks):3d}  mean {delta.mean():+.4f}  "
              f"sd {delta.std(ddof=1):.4f}   (room-only n={int(room.sum())} "
              f"mean {delta[room].mean():+.4f} sd {delta[room].std(ddof=1):.4f})"
              f"  sign {w}/{l} p={sign_p(w, l):.3f}")
        sds.append(delta.std(ddof=1))
        sds_room.append(delta[room].std(ddof=1))

    sd = float(np.median(sds))
    sd_room = float(np.median(sds_room))
    n_all = len(froz)
    n_room = int((dq < args.ceiling).sum())
    print(f"\n--- minimum detectable effect (paired, alpha 0.05, power 0.80) ---")
    print(f"  full set        n={n_all:3d}  sd {sd:.4f}  ->  "
          f"MDE {mde_paired(sd, n_all):+.4f} DockQ")
    print(f"  headroom only   n={n_room:3d}  sd {sd_room:.4f}  ->  "
          f"MDE {mde_paired(sd_room, n_room):+.4f} DockQ")
    print(f"\n  Restricting to rows with headroom drops n from {n_all} to {n_room}")
    print(f"  but changes the SD from {sd:.4f} to {sd_room:.4f}; the MDE moves "
          f"from {mde_paired(sd, n_all):.4f} to {mde_paired(sd_room, n_room):.4f}.")
    better = mde_paired(sd_room, n_room) < mde_paired(sd, n_all)
    print(f"  -> restricting {'HELPS' if better else 'does NOT help'}: the "
          f"ceiling rows were {'adding variance without signal' if better else 'not the binding constraint; the spread is intrinsic to the bipolar distribution'}.")

    print(f"\n  Effects observed so far are of order 0.001-0.002 DockQ. Against an "
          f"MDE of\n  {mde_paired(sd, n_all):.3f}, MGBench-88 cannot resolve them: "
          f"they are {mde_paired(sd, n_all)/0.0015:.0f}x below the\n  threshold. "
          f"A null on this benchmark at this effect size is uninformative, not "
          f"evidence\n  of absence.")


if __name__ == "__main__":
    main()

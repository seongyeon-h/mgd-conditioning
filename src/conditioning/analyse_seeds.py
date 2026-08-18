#!/usr/bin/env python
"""Seed replication of the crop-384 arms: is the LoRA-vs-control difference bigger
than seed noise?

Every condition comparison in this project has been single-seed, so no claim about
the adapter or LoRA could be separated from initialisation noise. This compares
the two arms across seeds on the dev metrics, and reports the two spreads that
matter side by side:

    between arms, same seed      the effect we want to claim
    between seeds, same arm      the noise it has to beat

Curves are compared at MATCHED step counts, because the runs early-stop at
different points and a metric read at step 453 is not comparable to one at step
201. The dev curve is known to plateau early, so a matched early read is
informative rather than a compromise.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path

FROZEN = 0.5577      # baseline run, --eval-only: step 0 == the frozen backbone
KEYS = ("val/held_contact_recall_inter", "val/held_diffusion",
        "val/seen_contact_recall_inter")


def curve(p: Path, key: str):
    if not p.exists():
        return []
    out = []
    for r in csv.DictReader(p.open(encoding="utf-8")):
        v, s = r.get(key), r.get("step")
        if v not in (None, "") and s not in (None, ""):
            out.append((int(float(s)), float(v)))
    return sorted(out)


def at_or_before(c, step):
    ok = [v for s, v in c if s <= step]
    return ok[-1] if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--arms", default="cr384_ctl,cr384_r8")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    arms = args.arms.split(",")
    seeds = [s.strip() for s in args.seeds.split(",")]

    def path(arm, seed):
        name = arm if seed == "0" else "%s_s%s" % (arm, seed)
        d = args.runs / name
        if not d.is_dir():
            return None
        # pick the version with the most metric rows, never the highest number
        best, n_best = None, -1
        for v in sorted(d.glob("version_*")):
            m = v / "metrics.csv"
            n = sum(1 for _ in m.open(encoding="utf-8")) if m.exists() else 0
            if n > n_best:
                best, n_best = m, n
        return best

    have = {}
    for arm in arms:
        for s in seeds:
            p = path(arm, s)
            if p and p.exists():
                have[(arm, s)] = p
    print("runs found: " + ", ".join("%s/seed%s" % k for k in sorted(have)))
    if not have:
        return

    print("\n=== reached step / validation records ===")
    ends = {}
    for k, p in sorted(have.items()):
        c = curve(p, "val/held_contact_recall_inter")
        allc = curve(p, "train/diffusion") or c
        ends[k] = max((s for s, _ in allc), default=0)
        print("  %-14s seed %s  last step %4d  val records %d"
              % (k[0], k[1], ends[k], len(c)))
    common = min(ends.values()) if ends else 0
    print("\n  matched comparison step: %d (the shortest run)" % common)

    rows = []
    print("\n=== dev metrics at the matched step ===")
    for key in KEYS:
        print("\n  %s" % key)
        vals = {}
        for k, p in sorted(have.items()):
            v = at_or_before(curve(p, key), common)
            if v is None:
                continue
            vals[k] = v
            extra = ""
            if key.endswith("contact_recall_inter") and "held" in key:
                extra = "   (frozen %.4f, %+.4f)" % (FROZEN, v - FROZEN)
            print("    %-14s seed %s  %.4f%s" % (k[0], k[1], v, extra))
            rows.append(dict(metric=key, arm=k[0], seed=k[1], step=common, value=v))
        # the two spreads
        for arm in arms:
            xs = [v for (a, _s), v in vals.items() if a == arm]
            if len(xs) > 1:
                print("    -> %-12s across seeds: spread %.4f (min %.4f max %.4f)"
                      % (arm, max(xs) - min(xs), min(xs), max(xs)))
        per_seed = {}
        for (a, s), v in vals.items():
            per_seed.setdefault(s, {})[a] = v
        diffs = [d[arms[1]] - d[arms[0]] for d in per_seed.values()
                 if len(d) == len(arms)]
        if diffs:
            print("    -> %s − %s, paired within seed: %s   (mean %+.4f)"
                  % (arms[1], arms[0],
                     ", ".join("%+.4f" % d for d in diffs), st.mean(diffs)))
            seed_spreads = [max(x) - min(x) for x in
                            ([v for (a, _), v in vals.items() if a == arm]
                             for arm in arms) if len(x) > 1]
            if seed_spreads:
                print("    -> VERDICT: |arm effect| %.4f vs seed spread %.4f -> %s"
                      % (abs(st.mean(diffs)), max(seed_spreads),
                         "effect exceeds seed noise"
                         if abs(st.mean(diffs)) > max(seed_spreads)
                         else "**effect is within seed noise**"))

    if args.out:
        args.out.write_text("".join(json.dumps(r) + "\n" for r in rows),
                            encoding="utf-8")
        print("\nwrote %s" % args.out)
    print("\n⚠️ dev metrics do not rank MGBench. The run with the best dev loss in "
          "this project is not the run with the best MGBench score, so a seed "
          "replication on dev establishes reproducibility of TRAINING, not of the "
          "benchmark result.")


if __name__ == "__main__":
    main()

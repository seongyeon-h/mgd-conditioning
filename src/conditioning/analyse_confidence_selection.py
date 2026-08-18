#!/usr/bin/env python
"""Repeat-and-select: does picking the run with the highest confidence recover
more complexes than any single run?

The premise, measured: MGBench outcomes are BIMODAL (38 of 88 below DockQ 0.1,
37 above 0.8, only 6 between) and boltz's `protein_iptm` separates the two modes
at AUC 0.996 on all 88 and 1.000 on the 8BU* family. Since repeated runs of an
identical configuration succeed on DIFFERENT complexes each time
(run-to-run nondeterminism upstream of the denoiser), selecting across runs by a
reliable mode detector converts that variance into gain.

⚠️ Repeating SAMPLES within one run is NOT a substitute — the two diffusion
samples of one run agree to |ΔDockQ| 0.006. The variance is between runs.

Always prints the true-DockQ oracle selection alongside, because a selector that
falls short of it is leaving measurable headroom, and one that matches it is done.

    analyse_confidence_selection.py --run r1=data/a.jsonl:data/conf_a.jsonl \
                                    --run r2=data/b.jsonl:data/conf_b.jsonl \
                                    --field protein_iptm
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

PPI, MG = 0.49, 2.0


def load(p: Path):
    return {r["complex_id"]: r for r in
            (json.loads(l) for l in Path(p).open(encoding="utf-8"))}


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    t = n = 0
    for a in pos:
        for b in neg:
            t += 1
            n += 1 if a > b else (0.5 if a == b else 0)
    return n / t


def summary(tag, picks):
    dq = [p["dockq"] for p in picks]
    lg = [p["lig_rmsd"] for p in picks if p.get("lig_rmsd") is not None]
    print("  %-34s DockQ med %.3f   PPI %2d/%-3d (%.1f%%)   MG %2d/%-3d (%.1f%%)"
          % (tag, st.median(dq),
             sum(x >= PPI for x in dq), len(dq),
             100 * sum(x >= PPI for x in dq) / len(dq),
             sum(x < MG for x in lg), len(lg),
             100 * sum(x < MG for x in lg) / len(lg) if lg else float("nan")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    help="name=scores.jsonl:confidence.jsonl")
    ap.add_argument("--field", default="protein_iptm")
    ap.add_argument("--subset", type=Path, default=None,
                    help="optional file of complex ids to restrict to")
    args = ap.parse_args()

    runs = {}
    for spec in args.run:
        name, paths = spec.split("=", 1)
        sp, cp = paths.split(":", 1)
        runs[name] = (load(Path(sp)), load(Path(cp)))

    ids = set.intersection(*(set(s) & set(c) for s, c in runs.values()))
    if args.subset and args.subset.exists():
        keep = {l.strip() for l in args.subset.read_text(encoding="utf-8").split()
                if l.strip()}
        ids &= keep
    ids = sorted(ids)
    print("runs: %s" % ", ".join(runs))
    print("complexes with a score AND a confidence in every run: %d\n" % len(ids))
    if not ids:
        return

    by = {i: [dict(run=n, **s[i], conf=c[i][args.field])
              for n, (s, c) in runs.items()] for i in ids}

    print("=== selection ===")
    for n in runs:
        summary("single run %s" % n, [p for i in ids for p in by[i] if p["run"] == n])
    summary("selected by %s" % args.field,
            [max(by[i], key=lambda p: p["conf"]) for i in ids])
    summary("selected by true DockQ (ceiling)",
            [max(by[i], key=lambda p: p["dockq"]) for i in ids])
    summary("worst run per complex (floor)",
            [min(by[i], key=lambda p: p["dockq"]) for i in ids])

    sel = [max(by[i], key=lambda p: p["conf"]) for i in ids]
    orc = [max(by[i], key=lambda p: p["dockq"]) for i in ids]
    agree = sum(1 for a, b in zip(sel, orc) if abs(a["dockq"] - b["dockq"]) < 1e-9)
    print("\n  selector picks the best run on %d of %d complexes" % (agree, len(ids)))
    gap = sum(b["dockq"] >= PPI for b in orc) - sum(a["dockq"] >= PPI for a in sel)
    print("  PPI left on the table by the selector: %d" % gap)

    print("\n=== is the selector actually separating the two modes here? ===")
    allp = [p for i in ids for p in by[i]]
    pos = [p["conf"] for p in allp if p["dockq"] >= PPI]
    neg = [p["conf"] for p in allp if p["dockq"] < PPI]
    print("  %s  success med %.4f (n=%d)   failure med %.4f (n=%d)   AUC %.3f"
          % (args.field, st.median(pos) if pos else float("nan"), len(pos),
             st.median(neg) if neg else float("nan"), len(neg), auc(pos, neg)))
    if pos and neg:
        print("  margin: min success %.4f vs max failure %.4f%s"
              % (min(pos), max(neg),
                 "   (clean separation)" if min(pos) > max(neg) else ""))

    print("\n=== bimodality check ===")
    d = sorted(p["dockq"] for p in allp)
    b = {"<0.1": 0, "0.1-0.23": 0, "0.23-0.49": 0, "0.49-0.8": 0, ">=0.8": 0}
    for x in d:
        k = ("<0.1" if x < 0.1 else "0.1-0.23" if x < 0.23 else
             "0.23-0.49" if x < 0.49 else "0.49-0.8" if x < 0.8 else ">=0.8")
        b[k] += 1
    print("  " + "   ".join("%s %d" % kv for kv in b.items()))
    print("  in the two clusters: %d of %d (%.0f%%)"
          % (b["<0.1"] + b[">=0.8"], len(d),
             100 * (b["<0.1"] + b[">=0.8"]) / len(d)))


if __name__ == "__main__":
    main()

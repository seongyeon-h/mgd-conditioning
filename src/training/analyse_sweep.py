#!/usr/bin/env python
"""Summarise depth-sweep runs against the frozen baseline.

Reads each run's `metrics.csv`. The selection metric is
`val/held_contact_recall_inter_mean` on the 164-row dev set; everything else is
here to tell a real gain apart from the two ways this can look good and be wrong
— memorising protein pairs (`generalisation_gap` rising) and inflating recall by
calling everything close (`far_false_close` rising).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

MON = "val/held_contact_recall_inter_mean"


def series(rows, key):
    out = []
    for r in rows:
        v = r.get(key, "")
        if v not in ("", None):
            out.append((int(r["step"]), float(v)))
    return out


def load(run: Path):
    vs = sorted(run.glob("version_*"))
    if not vs:
        return None
    m = vs[-1] / "metrics.csv"
    if not m.exists():
        return None
    rows = list(csv.DictReader(m.open()))
    mon = series(rows, MON)
    if not mon:
        return None
    best_step, best = max(mon, key=lambda t: t[1])
    args = {}
    ap = vs[-1] / "args.json"
    if ap.exists():
        args = json.loads(ap.read_text())

    def at(key, step):
        s = series(rows, key)
        if not s:
            return None
        return min(s, key=lambda t: abs(t[0] - step))[1]

    return {"name": run.name,
            "blocks": int(args.get("blocks", 0)),
            "seed": int(args.get("seed", -1)),
            "best": best, "best_step": best_step,
            "last_step": mon[-1][0], "n_val": len(mon),
            "gap": at("val/generalisation_gap", best_step),
            "seen": at("val/seen_contact_recall_inter_mean", best_step),
            "intra": at("val/held_contact_recall_intra", best_step),
            "far": at("val/held_far_false_close", best_step),
            "g_z": at("gate/g_z", best_step), "g_s": at("gate/g_s", best_step),
            "loss": at("val/held_loss", best_step)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--baseline", type=float, default=None,
                    help="frozen held recall; read from runs/baseline if absent")
    ap.add_argument("--pass-delta", type=float, default=0.03)
    ap.add_argument("--prefix", default="sweep_",
                    help="only summarise run directories starting with this")
    args = ap.parse_args()

    base = args.baseline
    if base is None:
        b = load(args.runs / "baseline")
        base = b["best"] if b else float("nan")

    res = [load(d) for d in sorted(args.runs.iterdir())
           if d.is_dir() and d.name.startswith(args.prefix)]
    res = [r for r in res if r]
    if not res:
        print("no finished runs yet")
        return

    print(f"frozen baseline  {base:.4f}      gate A line  {base + args.pass_delta:.4f}\n")
    print(f"{'run':<16}{'best':>8}{'Δ':>8}{'@step':>7}{'/last':>6}"
          f"{'gap':>8}{'intra':>7}{'far':>9}{'g_z':>7}{'g_s':>7}")
    for r in sorted(res, key=lambda r: (r["blocks"], r["seed"])):
        print(f"{r['name']:<16}{r['best']:>8.4f}{r['best'] - base:>+8.4f}"
              f"{r['best_step']:>7}{r['last_step']:>6}"
              f"{(r['gap'] if r['gap'] is not None else float('nan')):>+8.4f}"
              f"{(r['intra'] or float('nan')):>7.3f}"
              f"{(r['far'] or float('nan')):>9.5f}"
              f"{(r['g_z'] or float('nan')):>7.3f}"
              f"{(r['g_s'] or float('nan')):>7.3f}")

    # per depth, averaged over seeds
    print()
    by = {}
    for r in res:
        by.setdefault(r["blocks"], []).append(r["best"])
    for b in sorted(by):
        v = by[b]
        mean = sum(v) / len(v)
        spread = (max(v) - min(v)) if len(v) > 1 else float("nan")
        print(f"  blocks {b}: mean {mean:.4f}  Δ {mean - base:+.4f}  "
              f"seeds {len(v)}  spread {spread:.4f}")

    # dev SEM: per-complex recall std ~0.4 over 164 complexes
    sem = 0.4 / math.sqrt(164)
    print(f"\n  dev SEM ≈ {sem:.3f} — depth differences under ~{sem:.2f} are "
          f"not resolvable; the seed spread above is the empirical check")


if __name__ == "__main__":
    main()

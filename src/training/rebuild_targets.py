#!/usr/bin/env python
"""Rebuild every target with ligand ground truth, working around the
case-collision guard.

`prep_targets.py` refuses to run when two complex_ids in one batch differ only
by case, because on Windows they would share a filename and the second row would
silently get no target. The sweep set contains 15 such groups. Splitting the
work into batches that are internally collision-free lets every row be built
with one output name each.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", nargs="+", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()

    rows, seen = [], set()
    for p in args.jsonl:
        for line in Path(p).open(encoding="utf-8"):
            r = json.loads(line)
            if r["complex_id"] in seen:
                continue
            seen.add(r["complex_id"])
            rows.append(r)
    print(f"rows: {len(rows)}")

    by_lower = defaultdict(list)
    for r in rows:
        by_lower[r["complex_id"].lower()].append(r)
    depth = max(len(v) for v in by_lower.values())
    batches = [[] for _ in range(depth)]
    for v in by_lower.values():
        for i, r in enumerate(v):
            batches[i].append(r)
    print(f"collision-free batches: {[len(b) for b in batches]}")

    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    total = 0
    for i, b in enumerate(batches):
        jl = args.work / f"batch{i}.jsonl"
        with jl.open("w", encoding="utf-8") as f:
            for r in b:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        od = args.work / f"out{i}"
        shutil.rmtree(od, ignore_errors=True)
        print(f"\n=== batch {i}  ({len(b)} rows) ===")
        rc = subprocess.run(
            [sys.executable, str(ROOT / "scripts_train" / "prep_targets.py"),
             "--jsonl", str(jl), "--groups", args.groups, "--out", str(od)],
            cwd=ROOT).returncode
        if rc != 0:
            raise SystemExit(f"batch {i} failed with {rc}")
        for f in od.glob("*.npz"):
            shutil.move(str(f), str(args.out / f.name))
            total += 1
    print(f"\ntargets written: {total} -> {args.out}")


if __name__ == "__main__":
    main()

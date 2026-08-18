#!/usr/bin/env python
"""How much is on the table from simply PICKING the right diffusion sample?

Every reported pilot number is best-of-5: five independent denoising runs per
complex, scored, best kept. That is an oracle — in real use you must commit to
one structure without knowing the answer. So the reported numbers are optimistic,
and the size of that optimism is exactly the headroom a sample *selector* could
recover, which is far cheaper to build than a coordinate-refinement head.

Three quantities per complex:
  best    oracle selection (what we have been reporting)
  mean    expected score of picking one at random. The samples are i.i.d. draws
          and we assigned ranks arbitrarily (no confidence module was run), so
          any single model file is an unbiased random pick.
  worst   the downside

  best - mean  =  what a perfect selector would add over no selection at all.

Chain assignment is still maximised per model: that is a scoring detail, not a
prediction the model has to commit to.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_pilot import (DATA, coverage, expected_ligand,      # noqa: E402
                         load, load_native, score)


def main():
    preds = DATA / "pilot" / "preds"
    rows = [json.loads(l) for l in
            (DATA / "pilot" / "pilot_cache_input.jsonl").open(encoding="utf-8")]

    out, skipped = [], 0
    for r in rows:
        cid = r["complex_id"]
        models = sorted(preds.glob(f"{cid}/{cid}_model_*.cif"))
        native = DATA / r["structure_path"]
        if not models or not native.exists():
            skipped += 1
            continue
        nat, nhet = load_native(native)
        want = expected_ligand(r)
        queries = [e["protein"]["sequence"] for e in r["sequences"]
                   if "protein" in e]
        if len(queries) < 2:
            skipped += 1
            continue
        ncand = []
        for q in queries:
            c = [(coverage(d["seq"], q), n) for n, d in nat.items()
                 if len(d["seq"]) >= 4]
            ncand.append([n for cov, n in sorted(c, reverse=True) if cov > 0.6])
        if not all(ncand):
            skipped += 1
            continue

        per_model = []
        for pth in models:
            prd, phet = load(pth)
            pcand = []
            for q in queries:
                c = [(coverage(d["seq"], q), n) for n, d in prd.items()
                     if len(d["seq"]) >= 4]
                pcand.append([n for cov, n in sorted(c, reverse=True) if cov > 0.6])
            if not all(pcand):
                continue
            best = None
            for na in ncand[0][:4]:
                for nb in ncand[1][:4]:
                    if na == nb:
                        continue
                    for pa in pcand[0][:2]:
                        for pb in pcand[1][:2]:
                            if pa == pb:
                                continue
                            s = score(nat, nhet, prd, phet, (na, nb), (pa, pb),
                                      queries, want)
                            if s and (best is None or s["dockq"] > best["dockq"]):
                                best = s
            if best:
                per_model.append(best["dockq"])
        if len(per_model) < 2:
            skipped += 1
            continue
        out.append({"complex_id": cid, "role": r["role"],
                    "n_tokens": r["n_tokens"], "dockq": per_model})

    print(f"complexes with per-sample scores: {len(out)}   skipped: {skipped}")
    if not out:
        return
    with (DATA / "pilot" / "sample_spread.jsonl").open("w", encoding="utf-8") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    def report(lab, g):
        if not g:
            return
        best = np.array([max(x["dockq"]) for x in g])
        mean = np.array([np.mean(x["dockq"]) for x in g])
        worst = np.array([min(x["dockq"]) for x in g])
        first = np.array([x["dockq"][0] for x in g])
        print(f"\n--- {lab}  (n={len(g)}) ---")
        print(f"{'':16} {'DockQ median':>13} {'medium+ (>=0.49)':>18}")
        for nm, v in (("best-of-5 (oracle)", best), ("random pick (mean)", mean),
                      ("model_0 only", first), ("worst-of-5", worst)):
            print(f"  {nm:<16} {np.median(v):>13.3f} {100*np.mean(v>=0.49):>17.0f}%")
        print(f"  gap best-mean: {np.median(best-mean):+.3f} median, "
              f"{np.mean(best-mean):+.3f} mean")
        spread = np.array([max(x["dockq"]) - min(x["dockq"]) for x in g])
        print(f"  within-complex spread (best-worst): median {np.median(spread):.3f}, "
              f">0.2 in {100*np.mean(spread > 0.2):.0f}% of complexes")

    report("ALL", out)
    for role in ("mgbench88", "train"):
        report(role, [x for x in out if x["role"] == role])
    print("\n=== where does selection actually help? ===")
    for lo, hi, lab in [(0, 0.10, "all samples bad"),
                        (0.10, 0.49, "borderline"),
                        (0.49, 1.01, "at least one good")]:
        g = [x for x in out if lo <= max(x["dockq"]) < hi]
        if not g:
            continue
        sp = [max(x["dockq"]) - min(x["dockq"]) for x in g]
        print(f"  best-of-5 in [{lo},{hi}): n={len(g):>3}  "
              f"spread median {np.median(sp):.3f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Choose the pilot set for the vanilla-denoising diagnostic.

MGBench-88 in full (it is the scorecard) plus a *stratified* — not random —
sample of the training set, so the failure-mode analysis covers the axes that
actually differ across the data instead of over-sampling the bulk.

Primary strata: ligand class (membrane-lipid vs not) x token bucket. That
crossing is the one the whole curation argument turns on: whether the lipid half
is dilution-noise or anti-signal, and whether cost scales the way N^2.45 says.
Within a cell we spread across interface grade and chain balance and refuse
duplicate PDB ids, so 13 rows per cell are 13 genuinely different situations.

MGTBind's experimental rows get their own quota: they are the most glue-like
structures we have and the only ones carrying property labels.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "boltz_cache_input"
OUT = ROOT / "data" / "pilot"

LIPID = {"BCR", "SQD", "LHG", "LMT", "PGV", "LMG", "DMU", "PEK", "CHD", "TGL",
         "STE", "CDL", "PL9", "HTG", "RCO", "DGD", "CRT", "U10", "BPH", "PHO"}
BUCKETS = [(0, 300), (300, 450), (450, 600), (600, 800), (800, 10**9)]
PER_CELL = 13
N_MGTBIND = 20
TRAIN_ROLES = {"train", "train_mgtbind", "holdout_seq_overlap"}


def lig_class(r):
    return "lipid" if r.get("ligand_ccd") in LIPID else "other"


def bucket(r):
    for i, (lo, hi) in enumerate(BUCKETS):
        if lo <= r["n_tokens"] < hi:
            return i
    return len(BUCKETS) - 1


def grade(r):
    return r.get("qc", {}).get("interface", {}).get("grade", "?")


def balance(r):
    s = [e["protein"]["sequence"] for e in r["sequences"] if "protein" in e]
    if len(s) < 2:
        return "na"
    a, b = sorted(len(x) for x in s)
    return "balanced" if a / b >= 0.5 else "asym"


def spread(cands, n):
    """Round-robin over (grade, balance) so a cell is not all one flavour."""
    by = defaultdict(list)
    for r in cands:
        by[(grade(r), balance(r))].append(r)
    for v in by.values():                      # deterministic, size-diverse
        v.sort(key=lambda r: r["n_tokens"])
    keys, out, seen_pdb, i = sorted(by), [], set(), 0
    while len(out) < n and any(by[k] for k in keys):
        k = keys[i % len(keys)]
        i += 1
        while by[k]:
            r = by[k].pop(len(by[k]) // 2)     # take the middle = typical
            if r["pdb_id"] not in seen_pdb:
                seen_pdb.add(r["pdb_id"])
                out.append(r)
                break
    return out


def main():
    rows = [json.loads(l) for l in (D / "cache_input.jsonl").open(encoding="utf-8")]
    rows += [json.loads(l) for l in
             (D / "cache_input_mgtbind.jsonl").open(encoding="utf-8")]

    mgbench = [r for r in rows if r["role"] == "mgbench88"]
    train = [r for r in rows if r["role"] in TRAIN_ROLES]

    picked, cells = [], {}
    for lc in ("other", "lipid"):
        for bi in range(len(BUCKETS)):
            cands = [r for r in train
                     if lig_class(r) == lc and bucket(r) == bi
                     and r.get("source", "deepternary") == "deepternary"]
            got = spread(cands, PER_CELL)
            cells[(lc, bi)] = (len(cands), len(got))
            picked += got

    mgt = [r for r in train if r.get("source", "deepternary") != "deepternary"]
    mgt.sort(key=lambda r: r["n_tokens"])
    step = max(len(mgt) // N_MGTBIND, 1)
    picked += [r for r in mgt[::step]][:N_MGTBIND]

    for r in picked:
        r["pilot_stratum"] = f"{lig_class(r)}|{bucket(r)}|{grade(r)}|{balance(r)}"
    for r in mgbench:
        r["pilot_stratum"] = "mgbench88"

    sel = mgbench + picked
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "pilot_cache_input.jsonl").open("w", encoding="utf-8") as f:
        for r in sel:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"MGBench-88 : {len(mgbench)}")
    print(f"train      : {len(picked)}  (stratified)")
    print(f"TOTAL      : {len(sel)}")
    print()
    print(f"{'cell':<16} {'pool':>7} {'picked':>7}")
    print("-" * 32)
    for (lc, bi), (pool, got) in cells.items():
        lo, hi = BUCKETS[bi]
        print(f"{lc:<6} {lo:>4}-{hi if hi < 10**9 else '+':<5} {pool:>7} {got:>7}")
    print(f"{'mgtbind':<16} {len(mgt):>7} {min(N_MGTBIND, len(mgt)):>7}")
    print()
    print("picked composition:",
          dict(Counter(lig_class(r) for r in picked)),
          dict(Counter(grade(r) for r in picked)),
          dict(Counter(balance(r) for r in picked)))
    tok = sorted(r["n_tokens"] for r in sel)
    print(f"tokens: min {tok[0]} median {tok[len(tok)//2]} max {tok[-1]}")
    z = sum(r["n_tokens"] ** 2 * 128 * 2 for r in sel) / 1e9
    print(f"cache size: {z:.1f} GB")
    seqs = {e["protein"]["msa"] for r in sel for e in r["sequences"]
            if "protein" in e}
    print(f"unique MSA needed: {len(seqs)}")
    json.dump(sorted(seqs), (OUT / "msa_needed.json").open("w"), indent=0)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Build the stage-2 and stage-3 manifests by ADDING one population to the
frozen sweep set, changing nothing else.

The sweep set is the control. Each stage adds exactly one group so the
difference is attributable:

  stage 2   + cofactor   ATP/FAD/NAD-type bridges. They join two chains, but in
                         a PRE-FORMED pocket rather than by creating an
                         interface, so they may be the wrong kind of example.
  stage 3   + unseen_x   released after Boltz-2's cutoff but dropped earlier by
                         a relevance gate. 100% unseen, which is where the
                         headroom was measured to be (EXP-04).

Added rows get the same structural filters as `sweep_existing` — interface
10-100, both protein chains >= 4 residues — so the comparison is not confounded
by interface size or by protein+tripeptide rows. The drug-like test is NOT
applied: cofactors fail it by construction, and applying it would empty the
group being tested.

What EXP-09 measured makes these stages the important ones rather than
afterthoughts: 1,019 rows over 500 pairs memorise in ~230 steps. Both additions
are really tests of whether more PROTEIN PAIRS delay that.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CIN = ROOT / "data" / "boltz_cache_input"
IFACE_LO, IFACE_HI = 10, 100
MIN_CHAIN = 4


def n_contacts(r):
    v = r.get("qc", {}).get("interface", {}).get("n_contacts")
    return v if isinstance(v, int) else None


def pair(r):
    return tuple(sorted(e["protein"]["sequence"] for e in r["sequences"]
                        if "protein" in e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lig-class", required=True,
                    help='cofactor (stage 2), or "any" to take a whole group')
    ap.add_argument("--group", default=None,
                    help="cache_group to draw from; default = any training group")
    ap.add_argument("--tag", required=True, help="cache_group to stamp on the added rows")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = [json.loads(l) for l in (CIN / "sweep_set.jsonl").open(encoding="utf-8")]
    allr = [json.loads(l) for l in (CIN / "cache_list.jsonl").open(encoding="utf-8")]

    held = [r for r in allr if r.get("role") in ("dev", "mgbench88")]
    held_pdb = {r["pdb_id"].upper() for r in held}
    held_pair = {pair(r) for r in held}
    held_lig = {(r.get("ligand_ccd") or "").upper() for r in held} - {""}
    have = {r["complex_id"] for r in base}

    add, drop = [], Counter()
    for r in allr:
        if r["complex_id"] in have:
            continue
        if r.get("role") not in ("train", "train_mgtbind"):
            drop["not a training row"] += 1
            continue
        if args.lig_class != "any" and r.get("lig_class") != args.lig_class:
            continue
        if args.group and r.get("cache_group") != args.group:
            continue
        q = [len(e["protein"]["sequence"]) for e in r["sequences"] if "protein" in e]
        if len(q) < 2 or min(q) < MIN_CHAIN:
            drop[f"partner chain under {MIN_CHAIN}"] += 1
            continue
        nc = n_contacts(r)
        if nc is None or not (IFACE_LO <= nc <= IFACE_HI):
            drop[f"interface outside {IFACE_LO}-{IFACE_HI}"] += 1
            continue
        if r["pdb_id"].upper() in held_pdb or pair(r) in held_pair \
                or (r.get("ligand_ccd") or "").upper() in held_lig:
            drop["leaks into MGBench/dev"] += 1
            continue
        r["cache_group"] = args.tag
        add.append(r)

    print(f"base {len(base)}  + {args.lig_class} {len(add)}  = {len(base) + len(add)}")
    for k, v in drop.most_common():
        print(f"  dropped {v:>5}  {k}")

    bp = {pair(r) for r in base}
    ap_ = {pair(r) for r in add}
    print(f"\nprotein pairs: base {len(bp)}  added {len(ap_)}  "
          f"NEW {len(ap_ - bp)}  total {len(bp | ap_)}")

    out = CIN / args.out
    with out.open("w", encoding="utf-8") as f:
        for r in base + add:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()

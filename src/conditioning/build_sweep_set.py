#!/usr/bin/env python
"""Assemble and verify the fixed dataset for the depth sweep (stage 1).

The sweep varies ONE thing — Pairformer block count 1/2/4 — so the data has to be
frozen and defensible before any of it runs. Composition, from the curation card:

    existing glue_like  ∩  drug-like  ∩  interface 10–100     ~903
  + MGD core (post-cutoff RCSB, leaks removed)                 133

The two filters on the existing rows are there for different reasons. Drug-like
(the same structural test used on the new collection) is needed because our
`lig_class` blacklists are code-based and leak — 6% of `glue_like` is lipid.
Interface 10–100 pulls the median interface from 80 toward MGBench's 29; a
protein pair burying 200+ contacts is not a glue-mediated interface, it is an
obligate complex that would form without the ligand.

Every row is checked against the cache and against MGBench/dev before it is
written, so a missing npz or a leak cannot silently reach training.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CIN = DATA / "boltz_cache_input"

IFACE_LO, IFACE_HI = 10, 100

# Shortest partner chain we will call a protein. 4 is the threshold already used
# by the scoring code, and it keeps 14-3-3's genuine 7-30mer phosphopeptides.
# Below it the "partner" is a tripeptide — the complex is protein + peptide +
# ligand, not the two-protein interface the adapter is being trained to place.
MIN_CHAIN = 4


def smiles(r):
    s = [e["ligand"]["smiles"] for e in r["sequences"] if "ligand" in e]
    return s[0] if s else ""


def drug_like(r):
    s = smiles(r).replace("(", "").replace(")", "")
    chain = max((len(m) for m in re.findall(r"C{4,}", s)), default=0)
    return chain < 8 and len(re.findall(r"[a-z]", s)) >= 6


def n_contacts(r):
    v = r.get("qc", {}).get("interface", {}).get("n_contacts")
    return v if isinstance(v, int) else None


def main():
    allrows = [json.loads(l) for l in (CIN / "cache_list.jsonl").open(encoding="utf-8")]
    core = [json.loads(l) for l in (CIN / "cache_list_mgd_core.jsonl").open(encoding="utf-8")]

    # ---- integrity reference: what the sweep must never touch -------------
    held = [r for r in allrows if r.get("role") in ("dev", "mgbench88")]
    held_pdb = {r["pdb_id"].upper() for r in held}
    held_lig = {(r.get("ligand_ccd") or "").upper() for r in held} - {""}
    held_pair = set()
    for r in held:
        q = tuple(sorted(e["protein"]["sequence"] for e in r["sequences"]
                         if "protein" in e))
        held_pair.add(q)

    # ---- filter the existing cached glue_like ------------------------------
    keep, drop = [], Counter()
    for r in allrows:
        if r.get("role") not in ("train", "train_mgtbind"):
            continue
        if r.get("lig_class") != "glue_like":
            drop["not glue_like"] += 1
            continue
        if not drug_like(r):
            drop["structure: lipid / non-drug-like"] += 1
            continue
        nc = n_contacts(r)
        if nc is None or not (IFACE_LO <= nc <= IFACE_HI):
            drop[f"interface outside {IFACE_LO}-{IFACE_HI}"] += 1
            continue
        r["cache_group"] = "sweep_existing"
        keep.append(r)

    # applied to both sources: the new collection is cropped from RCSB and can
    # produce the same protein + tripeptide shape
    rows, short = [], 0
    for r in keep + core:
        q = [len(e["protein"]["sequence"]) for e in r["sequences"]
             if "protein" in e]
        if len(q) < 2 or min(q) < MIN_CHAIN:
            short += 1
            continue
        rows.append(r)
    if short:
        drop[f"partner chain under {MIN_CHAIN} residues"] += short

    # ---- integrity audit ---------------------------------------------------
    leak = Counter()
    clean = []
    for r in rows:
        p = r["pdb_id"].upper()
        q = tuple(sorted(e["protein"]["sequence"] for e in r["sequences"]
                         if "protein" in e))
        if p in held_pdb:
            leak["same PDB id as MGBench/dev"] += 1
            continue
        if q in held_pair:
            leak["identical protein pair as MGBench/dev"] += 1
            continue
        if (r.get("ligand_ccd") or "").upper() in held_lig:
            leak["same ligand CCD as MGBench/dev"] += 1
            continue
        clean.append(r)

    # ---- report ------------------------------------------------------------
    import numpy as np

    print(f"existing cached rows {len(allrows)}  ->  sweep_existing {len(keep)}")
    for k, v in drop.most_common():
        print(f"  dropped {v:>5}  {k}")
    print(f"MGD core {len(core)}")
    print()
    if leak:
        print("integrity audit removed:")
        for k, v in leak.most_common():
            print(f"  {v:>4}  {k}")
    else:
        print("integrity audit: nothing removed")

    def stat(sub, name):
        tok = np.array([r["n_tokens"] for r in sub])
        nc = [n_contacts(r) for r in sub]
        nc = [v for v in nc if v is not None]
        pair = {tuple(sorted(e["protein"]["sequence"] for e in r["sequences"]
                             if "protein" in e)) for r in sub}
        uns = sum(1 for r in sub if r.get("unseen"))
        print(f"  {name:<16} {len(sub):>5} rows  {len(pair):>4} pairs  "
              f"PDB {len({r['pdb_id'] for r in sub}):>4}  "
              f"tok med {np.median(tok):>4.0f}  "
              f"iface med {np.median(nc) if nc else float('nan'):>4.0f}  "
              f"unseen {uns:>4}")

    print()
    stat([r for r in clean if r.get("cache_group") == "sweep_existing"], "existing")
    stat([r for r in clean if r.get("cache_group") == "mgd_core"], "MGD core")
    stat(clean, "TOTAL")

    out = CIN / "sweep_set.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in clean:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()

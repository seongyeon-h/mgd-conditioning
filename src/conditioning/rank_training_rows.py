#!/usr/bin/env python
"""Rank the training rows by value and fill the cache budget.

Value, as specified: a row is worth caching only if finetuning on it can move
MGBench, and only if nobody can accuse the result of having seen the answer.
Those are two separate axes and both are hard gates before any ranking happens.

INTEGRITY (hard) - so the MGBench number is defensible
  - PDB id not shared with MGBench-88 or dev            (already `holdout_leak`)
  - protein PAIR not shared with an MGBench-88 system.  The pilot showed the
    backbone succeeds when it has seen the exact complex, so training on an
    analog of a benchmark system (same two proteins, different glue) would lift
    the score for a reason that does not generalise. A reviewer would call that
    cheating, and they would be right.
  - glue SMILES not identical to an MGBench glue

RELEVANCE / LEARNABILITY (hard) - so the gradient teaches glue geometry
  - interface grade `ok`. `weak` scored DockQ 0.047 / fnat 0.000 / L_rms 43 A in
    the pilot: high loss, unlearnable, and since gradient is proportional to loss
    it would dominate updates.
  - the ligand must bridge BOTH chains (`lig_bridges`) - that is the definition
    of a glue; 5,653 rows fail it.
  - the ligand must not be a crystallisation additive. 516 rows are annotated
    with phosphate as their "glue", 356 with PEG, 93 with citrate. Teaching the
    model to place a buffer ion teaches nothing about degraders.
  - the ligand must not be a membrane lipid: pilot pocket-Jaccard 0.04 vs 0.80
    for non-lipid, i.e. the model cannot place them and never learns to.
  - drug-like heavy-atom count

VALUE (ranking)
  tier 1  released on/after Boltz-2's 2023-06 cutoff -> the backbone has NOT
          memorised it, so there is real gradient. Only 3.4% of rows qualify.
  tier 2  everything else, ordered to maximise protein-pair DIVERSITY: with the
          bulk already memorised, a 10th analog of a known system adds far less
          than the 1st row of an unseen system.
  cost    exactly n_tokens^2 * 128 * 2 bytes; ties break toward cheaper rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CUT = "2023-06-01"          # Boltz-2 training cutoff (RELEASE date, not deposit)

LIPID = {"BCR", "SQD", "LHG", "LMT", "PGV", "LMG", "DMU", "PEK", "CHD", "TGL",
         "STE", "CDL", "PL9", "HTG", "RCO", "DGD", "CRT", "U10", "BPH", "PHO"}
# Crystallisation additives, cryoprotectants, buffers and ions that DeepTernary's
# bridging-ligand heuristic mislabelled as glues.
ADDITIVE = {"PO4", "SO4", "PG4", "PGE", "PE8", "P6G", "1PE", "2PE", "PEG", "EDO",
            "GOL", "CIT", "FLC", "TRS", "MES", "EPE", "ACT", "ACY", "DMS", "IPA",
            "MPD", "BME", "NO3", "FMT", "TAR", "MLI", "SCN", "AZI", "IMD", "BEZ",
            "NH4", "CAC", "BTB", "BIS", "POP", "PPV", "2HP", "OXL", "SIN", "GLC",
            "NAG", "MAN", "BMA", "FUC", "GAL", "XYP", "SUC", "TRE", "GLA"}
MIN_HEAVY, MAX_HEAVY = 12, 90

# Chemical class, TAGGED not dropped. Everything below still bridges two chains
# with a drug-sized molecule, so it is structurally the right task -- but the
# chemistry is not a degrader's, and a cofactor sits in a PRE-FORMED pocket
# whereas a glue creates the interface it occupies. Keeping the tag lets the
# dataloader include or exclude these without re-caching 436 GB.
COFACTOR = {"ATP", "ADP", "AMP", "GTP", "GDP", "GMP", "ANP", "AGS", "ACP", "GNP",
            "GSP", "FAD", "FMN", "NAD", "NAI", "NAP", "NDP", "COA", "ACO", "SAM",
            "SAH", "TPP", "PLP", "GSH", "UDP", "UTP", "UMP", "CTP", "CDP", "CMP",
            "ADN", "H4B", "BTN", "MTA", "5GP", "APR", "NMN", "THG", "FOL", "B12",
            "PPS", "DPM", "IMP", "XMP", "TTP", "DTP", "DGT", "DCT"}
PIGMENT = {"HEM", "HEC", "HEA", "HEB", "SRM", "CLA", "CHL", "BCL", "BCB", "PEB",
           "PUB", "BLA", "BPB", "BPH", "PHO", "CYC", "PHY", "CYF", "LUT", "XAT",
           "NEX", "ZEX", "BCR", "CRT", "SPX", "KC1", "KC2", "DD6", "A86"}
LIPID_EXTRA = {"PEE", "OLC", "OLA", "OLB", "PLM", "MYR", "PCW", "PC1", "POV",
               "D10", "D12", "LDA", "UND", "HEX", "DAO", "F09", "MC3", "9PE",
               "PGT", "PGW", "PSC", "PEF", "PEV", "PIE", "SGL", "GLV", "FPP",
               "GGP", "DGA", "TRP_LIPID"}


def lig_class(ccd, hv):
    if ccd in COFACTOR:
        return "cofactor"
    if ccd in PIGMENT:
        return "pigment"
    if ccd in LIPID or ccd in LIPID_EXTRA:
        return "lipid"
    if ccd and len(ccd) == 3 and ccd.isalpha() and ccd.upper() == ccd and hv and hv < 15:
        return "fragment"
    return "glue_like"


def pair_id(r):
    seqs = sorted(e["protein"]["sequence"] for e in r["sequences"] if "protein" in e)
    return hashlib.sha1("|".join(seqs).encode()).hexdigest()[:12]


def smiles(r):
    s = [e["ligand"]["smiles"] for e in r["sequences"] if "ligand" in e]
    return s[0] if s else None


def cost_gb(r):
    return r["n_tokens"] ** 2 * 128 * 2 * 1.02 / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=696.0, help="GB for train rows")
    ap.add_argument("--out", type=Path, default=DATA / "boltz_cache_input" / "selected.jsonl")
    args = ap.parse_args()

    rows = []
    for f in ("cache_input.jsonl", "cache_input_mgtbind.jsonl"):
        rows += [json.loads(l) for l in
                 (DATA / "boltz_cache_input" / f).open(encoding="utf-8")]
    dates = json.loads((DATA / "pdb_deposition_dates.json").read_text())

    TRAIN = {"train", "train_mgtbind", "holdout_seq_overlap"}
    train = [r for r in rows if r["role"] in TRAIN]
    mgb = [r for r in rows if r["role"] == "mgbench88"]
    dev = [r for r in rows if r["role"] == "dev"]

    mgb_pairs = {pair_id(r) for r in mgb}
    mgb_ligs = {smiles(r) for r in mgb} - {None}
    eval_pdb = {r["pdb_id"] for r in mgb} | {r["pdb_id"] for r in dev}

    def release(r):
        return (dates.get((r.get("pdb_id") or "").upper()) or {}).get("date") or ""

    drop = Counter()
    kept = []
    for r in train:
        q = r.get("qc", {})
        iface = q.get("interface", {})
        ccd = r.get("ligand_ccd")
        hv = q.get("smiles_heavy")
        if r["pdb_id"] in eval_pdb:
            drop["integrity: PDB id in eval"] += 1; continue
        if pair_id(r) in mgb_pairs:
            drop["integrity: protein pair = MGBench system"] += 1; continue
        if smiles(r) in mgb_ligs:
            drop["integrity: glue = MGBench glue"] += 1; continue
        if iface.get("grade") != "ok":
            drop["learnability: interface not ok"] += 1; continue
        if not iface.get("lig_bridges"):
            drop["relevance: ligand does not bridge"] += 1; continue
        if ccd in ADDITIVE:
            drop["relevance: crystallisation additive"] += 1; continue
        if ccd in LIPID:
            drop["relevance: membrane lipid"] += 1; continue
        if isinstance(hv, int) and not (MIN_HEAVY <= hv <= MAX_HEAVY):
            drop["relevance: heavy-atom count"] += 1; continue
        r["_pair"] = pair_id(r)
        r["_rel"] = release(r)
        r["_unseen"] = bool(r["_rel"] and r["_rel"] >= CUT)
        r["_cost"] = cost_gb(r)
        r["lig_class"] = lig_class(ccd, hv)
        kept.append(r)

    print(f"candidates {len(train)}  ->  eligible {len(kept)}")
    for k, v in drop.most_common():
        print(f"  dropped {v:>6}  {k}")
    print()

    # ---- rank: unseen first, then round-robin over protein pairs (diversity)
    by_pair = defaultdict(list)
    for r in kept:
        by_pair[r["_pair"]].append(r)
    for v in by_pair.values():
        v.sort(key=lambda r: (not r["_unseen"], r["_cost"]))

    order = sorted(by_pair, key=lambda p: (not any(r["_unseen"] for r in by_pair[p]),
                                           min(r["_cost"] for r in by_pair[p])))
    ranked, rnd = [], 0
    while any(by_pair[p] for p in order):
        for p in order:
            if by_pair[p]:
                ranked.append((rnd, by_pair[p].pop(0)))
        rnd += 1

    # unseen rows jump the queue regardless of round
    ranked.sort(key=lambda t: (not t[1]["_unseen"], t[0], t[1]["_cost"]))

    sel, used = [], 0.0
    for _, r in ranked:
        if used + r["_cost"] > args.budget:
            continue
        sel.append(r); used += r["_cost"]

    print(f"budget {args.budget:.0f} G  ->  selected {len(sel)} rows, {used:.0f} G")
    print(f"  unseen (released >= {CUT}): "
          f"{sum(1 for r in sel if r['_unseen'])}")
    print(f"  distinct protein pairs: {len({r['_pair'] for r in sel})} "
          f"(of {len(by_pair)} eligible)")
    tok = sorted(r["n_tokens"] for r in sel)
    print(f"  tokens: min {tok[0]} median {tok[len(tok)//2]} max {tok[-1]}")
    print(f"  rows per pair: {Counter(Counter(r['_pair'] for r in sel).values()).most_common(6)}")
    print()
    print("  chemical class (TAGGED, all cached -- dataloader decides):")
    cc = Counter(r["lig_class"] for r in sel)
    for k, v in cc.most_common():
        g = [r for r in sel if r["lig_class"] == k]
        print(f"    {k:<10} {v:>5} rows  {sum(x['_cost'] for x in g):>5.0f} G  "
              f"pairs {len({x['_pair'] for x in g}):>4}")

    with args.out.open("w", encoding="utf-8") as f:
        for r in sel:
            r.pop("_cost", None)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()

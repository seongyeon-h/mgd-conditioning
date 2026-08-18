#!/usr/bin/env python
"""Pick which of the 1,032 sweep rows are worth an MD ensemble.

MD augmentation changes the TARGET (many conformers of one complex); it does not
change the trunk's INPUT. Every gate below follows from that one asymmetry plus
measurements we already have, so the list is defensible rather than a guess.

GATE 1 — z must already carry an inter-chain signal   (zA >= Z_MIN)
    The denoiser is conditioned on z. Where z holds no inter-chain contact
    information the chains cannot be placed, so extra frames of an unplaceable
    complex add loss without adding learnable gradient; and the distogram loss
    gains nothing either, because an MD frame has essentially the same contact
    set as the crystal it started from. Measured on all 1,031 cached rows:
    20.7% empty (<0.02), 26.4% below 0.10 — confirming the 19.3% seen on the
    earlier 250-row sample.

GATE 2 — one row per (protein pair, glue)
    Measured: 92.7% of deposited structures of the SAME protein pair differ by
    <1 A regardless of glue. Crystal copies of the same (pair, glue) are
    therefore geometrically redundant and MD on a duplicate buys nothing the
    first copy does not already give. 6OCW alone contributes 136 rows over 10
    glues. The surviving copy is the one with the best zA (best-conditioned
    starting point), ties broken toward more interface contacts.

RANKING — value comes from congeneric series, and here is why
    The one within-pair experiment we tried is measured DEAD: contrastive
    learning across glues on the same pair cannot work, because the crystal
    poses are identical to within 1 A whatever the glue. An MD ensemble is the
    only way to give the same protein pair GLUE-DEPENDENT geometry. So a pair
    carrying several distinct glues is worth far more than a singleton: it turns
    a dead comparison into a live one. Post-cutoff rows rank above memorised
    ones because they are the target distribution (MGD-core interface count 26
    vs MGBench 29, against glue_like's 81).

    tier 1  MGD core, pair carries >=2 distinct glues   (post-cutoff + series)
    tier 2  MGD core, singleton pair                    (post-cutoff)
    tier 3  DeepTernary, pair carries >=3 distinct glues
    tier 4  DeepTernary pairs with 2 glues, and MGTBind
    tier 5  singletons — memorised by the backbone AND no within-pair comparison

COST — from the MD team's own five completed runs
    hours ~= 5.61e-6 * n_wet + 0.184   (5 ns + 0.6 ns equilibration, 100 frames)
    n_wet ~= 158.7 * n_tokens + 475    (R^2 0.685, fitted 260-929 tokens)
    => roughly 0.4 h at 270 tokens, 1.0 h at 900, 1.7 h at 1,743.

    NOTE for the MD team: `scripts/preflight2.py` estimates with 97778/n_wet,
    which is inverted — it makes small systems look expensive. Their five
    finished runs increase monotonically with n_wet (35.7k -> 0.287 h,
    164k -> 1.044 h), so the factor is n_wet/97778. The printed total is high by
    about 2.6x; MD is cheaper than their estimate, not dearer.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

Z_MIN = 0.10            # below this z holds no usable inter-chain signal
N_WET_A, N_WET_B = 158.7, 475.0
HOUR_A, HOUR_B = 5.613e-06, 0.184


def pair_key(r) -> tuple:
    return tuple(sorted(e["protein"]["sequence"]
                        for e in r["sequences"] if "protein" in e))


def est_hours(n_tokens: int) -> float:
    return HOUR_A * (N_WET_A * n_tokens + N_WET_B) + HOUR_B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path,
                    default=DATA / "boltz_cache_input" / "sweep_set.jsonl")
    ap.add_argument("--zrecall", type=Path, default=DATA / "sweep_zrecall.jsonl")
    ap.add_argument("--precheck", type=Path, default=DATA / "md" / "precheck_table.json")
    ap.add_argument("--passing", type=Path, default=DATA / "md" / "passing.txt")
    ap.add_argument("--fail-reasons", type=Path,
                    default=DATA / "md" / "fail_reasons.json")
    ap.add_argument("--done", type=Path, default=DATA / "md" / "results.jsonl")
    ap.add_argument("--out-dir", type=Path, default=DATA / "md")
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.rows.open(encoding="utf-8")]
    zr = {o["complex_id"]: o for o in
          (json.loads(l) for l in args.zrecall.open(encoding="utf-8"))}
    passing = set()
    if args.passing.exists():
        passing = {l.strip() for l in args.passing.read_text(encoding="utf-8").split() if l.strip()}
    pre = {}
    if args.precheck.exists():
        pre = {p["cid"]: p for p in json.loads(args.precheck.read_text(encoding="utf-8"))}
    freason = {}
    if args.fail_reasons.exists():
        freason = json.loads(args.fail_reasons.read_text(encoding="utf-8"))
    done = set()
    if args.done.exists():
        done = {json.loads(l)["complex_id"] for l in args.done.open(encoding="utf-8")}

    # ---- gate 1: z must carry an inter-chain signal --------------------------
    kept, drop_z, drop_nozr = [], [], []
    for r in rows:
        o = zr.get(r["complex_id"])
        if o is None or o.get("zA") is None:
            drop_nozr.append(r)
            continue
        r["_zA"], r["_zB"] = o["zA"], o.get("zB")
        r["_nA"] = o.get("n_A", 0)
        (kept if o["zA"] >= Z_MIN else drop_z).append(r)

    # ---- pair structure -----------------------------------------------------
    glues_of_pair = defaultdict(set)
    for r in rows:                       # counted over ALL rows, not just kept:
        glues_of_pair[pair_key(r)].add(r["ligand_ccd"])   # the series is a fact
                                                          # about the pair
    # ---- gate 2: one row per (pair, glue) ----------------------------------
    # Preference order: a copy the team's precheck already built, then the one
    # whose z is best conditioned, then the larger interface. Precheck FAILURE
    # is not a veto -- see the phospho note in the module docstring.
    def dedup_key(r):
        return (r["complex_id"] in passing, r["_zA"],
                r["qc"]["interface"]["n_contacts"])

    best: dict[tuple, dict] = {}
    dupes = 0
    for r in kept:
        k = (pair_key(r), r["ligand_ccd"])
        cur = best.get(k)
        if cur is None:
            best[k] = r
        else:
            dupes += 1
            if dedup_key(r) > dedup_key(cur):
                best[k] = r
    uniq = list(best.values())

    # ---- rank ---------------------------------------------------------------
    def tier(r):
        n_glue = len(glues_of_pair[pair_key(r)])
        core = r["cache_group"] == "mgd_core"
        if core:
            return 1 if n_glue >= 2 else 2
        if r["role"] == "train_mgtbind":
            return 4
        if n_glue >= 3:
            return 3
        if n_glue == 2:
            return 4
        return 5

    for r in uniq:
        r["_tier"] = tier(r)
        r["_nglue"] = len(glues_of_pair[pair_key(r)])
        r["_hours"] = round(est_hours(r["n_tokens"]), 2)
        r["_cif"] = r["structure_path"].endswith(".cif.gz")
        r["_precheck"] = ("pass" if r["complex_id"] in passing else
                          "fail" if r["complex_id"] in pre else "not_run")
        r["_fail_why"] = freason.get(r["complex_id"], "")
        r["_already_done"] = r["complex_id"] in done

    uniq.sort(key=lambda r: (r["_tier"], -r["_nglue"], r["n_tokens"], -r["_zA"]))
    for i, r in enumerate(uniq, 1):
        r["_rank"] = i

    # ---- write --------------------------------------------------------------
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jl = args.out_dir / "md_priority.jsonl"
    with jl.open("w", encoding="utf-8") as f:
        for r in uniq:
            o = {k: v for k, v in r.items() if not k.startswith("_")}
            o["md"] = {"rank": r["_rank"], "tier": r["_tier"],
                       "glues_on_pair": r["_nglue"], "zA": r["_zA"], "zB": r["_zB"],
                       "n_inter_contacts_gt": r["qc"]["interface"]["n_contacts"],
                       "est_gpu_hours": r["_hours"],
                       "structure_is_cif_gz": r["_cif"],
                       "team_precheck": r["_precheck"],
                       "team_precheck_fail_reason": r["_fail_why"],
                       "already_simulated": r["_already_done"]}
            f.write(json.dumps(o, ensure_ascii=False) + "\n")

    cs = args.out_dir / "md_priority.csv"
    with cs.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "tier", "complex_id", "pdb_id", "ligand_ccd",
                    "glues_on_pair", "n_tokens", "zA", "zB", "gt_inter_contacts",
                    "unseen_post_cutoff", "est_gpu_hours", "structure_cif_gz",
                    "team_precheck", "precheck_fail_reason", "already_simulated",
                    "source"])
        for r in uniq:
            w.writerow([r["_rank"], r["_tier"], r["complex_id"], r["pdb_id"],
                        r["ligand_ccd"], r["_nglue"], r["n_tokens"], r["_zA"],
                        r["_zB"], r["qc"]["interface"]["n_contacts"],
                        int(bool(r["unseen"])), r["_hours"], int(r["_cif"]),
                        r["_precheck"], r["source"]])

    # ---- report -------------------------------------------------------------
    print("input rows                       %5d" % len(rows))
    print("  no zA measurement (dropped)    %5d" % len(drop_nozr))
    print("  GATE 1  zA < %.2f  (dropped)    %5d" % (Z_MIN, len(drop_z)))
    print("  GATE 2  duplicate (pair,glue)  %5d" % dupes)
    print("  SELECTED                       %5d   est %.0f GPU-h"
          % (len(uniq), sum(r["_hours"] for r in uniq)))
    print()
    hdr = "%-6s %5s %5s %7s %7s %7s  %s"
    print(hdr % ("tier", "rows", "GPU-h", "med tok", "med zA", "unseen", "what"))
    names = {1: "MGD core, congeneric series", 2: "MGD core, singleton pair",
             3: "DeepTernary series (>=3 glues)", 4: "DeepTernary 2-glue + MGTBind",
             5: "singleton pair (lowest value)"}
    import statistics as st
    for t in sorted({r["_tier"] for r in uniq}):
        g = [r for r in uniq if r["_tier"] == t]
        print(hdr % (t, len(g), "%.0f" % sum(x["_hours"] for x in g),
                     "%d" % st.median(x["n_tokens"] for x in g),
                     "%.2f" % st.median(x["_zA"] for x in g),
                     "%d" % sum(bool(x["unseen"]) for x in g), names[t]))
    print()
    print("structure format - cif.gz %d, pdb-only %d (need an RCSB mmCIF fetch "
          "before the MD pipeline can read them)"
          % (sum(r["_cif"] for r in uniq), sum(not r["_cif"] for r in uniq)))
    print("team precheck   - " + ", ".join(
        "%s %d" % (k, v) for k, v in Counter(r["_precheck"] for r in uniq).most_common()))
    fw = [r for r in uniq if r["_precheck"] == "fail"]
    print("  of the precheck failures, %d are tier 1-2 (the phospho series). Two "
          "rows the precheck rejects (8C30, 8QS9) have ALREADY completed MD with "
          "pass=True, so this is not a reliable veto." % sum(r["_tier"] <= 2 for r in fw))
    print("already simulated by the team: %d" % sum(r["_already_done"] for r in uniq))
    print("\nwrote %s\nwrote %s" % (jl, cs))


if __name__ == "__main__":
    main()

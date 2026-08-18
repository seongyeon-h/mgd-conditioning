#!/usr/bin/env python
"""Assemble the final list of complexes to cache, with provenance tags.

Three groups, all cached together so the dataloader can switch between them
without anyone re-running a 12-hour job:

  selected   3,727  passed every integrity + relevance gate (rank_training_rows)
  unseen_x     636  released after Boltz-2's cutoff but dropped by a gate.
                    91% of all the headroom in our data sits here, so it is
                    worth 50 GB to keep the option of testing it.
  eval         319  dev(231) + mgbench88(88) - never trained on, but the cached
                    trunk is what evaluation reads.

Every row carries `cache_group`, and the training rows keep `lig_class` and
`unseen`, so any subset is a dataloader predicate rather than a re-cache.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rank_training_rows import (ADDITIVE, CUT, LIPID, cost_gb,   # noqa: E402
                                lig_class, pair_id, smiles)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "boltz_cache_input" / "cache_list.jsonl"


def main():
    rows = []
    for f in ("cache_input.jsonl", "cache_input_mgtbind.jsonl"):
        rows += [json.loads(l) for l in
                 (DATA / "boltz_cache_input" / f).open(encoding="utf-8")]
    dates = json.loads((DATA / "pdb_deposition_dates.json").read_text())
    sel = {r["complex_id"] for r in
           (json.loads(l) for l in
            (DATA / "boltz_cache_input" / "selected.jsonl").open(encoding="utf-8"))}

    TRAIN = {"train", "train_mgtbind", "holdout_seq_overlap"}
    mgb = [r for r in rows if r["role"] == "mgbench88"]
    mgb_pairs = {pair_id(r) for r in mgb}
    mgb_ligs = {smiles(r) for r in mgb} - {None}
    eval_pdb = {r["pdb_id"] for r in mgb} | {r["pdb_id"] for r in rows
                                             if r["role"] == "dev"}

    def release(r):
        return (dates.get((r.get("pdb_id") or "").upper()) or {}).get("date") or ""

    def gate(r):
        """Why a non-selected row was dropped — kept so the tag is auditable."""
        q = r.get("qc", {}); i = q.get("interface", {}); ccd = r.get("ligand_ccd")
        if r["pdb_id"] in eval_pdb:
            return "eval_pdb"
        if pair_id(r) in mgb_pairs:
            return "mgbench_pair"
        if smiles(r) in mgb_ligs:
            return "mgbench_glue"
        if i.get("grade") != "ok":
            return f"iface_{i.get('grade')}"
        if not i.get("lig_bridges"):
            return "no_bridge"
        if ccd in ADDITIVE:
            return "additive"
        if ccd in LIPID:
            return "lipid"
        return "heavy_atoms"

    out = []
    for r in rows:
        role = r["role"]
        if role in TRAIN:
            rel = release(r)
            unseen = bool(rel and rel >= CUT)
            if r["complex_id"] in sel:
                grp = "selected"
            elif unseen and gate(r) not in ("eval_pdb", "mgbench_pair", "mgbench_glue"):
                # never re-admit an integrity failure, however much headroom it has
                grp = "unseen_x"
            else:
                continue
            r["cache_group"] = grp
            r["unseen"] = unseen
            r["release_date"] = rel
            r["lig_class"] = lig_class(r.get("ligand_ccd"),
                                       r.get("qc", {}).get("smiles_heavy"))
            if grp == "unseen_x":
                r["dropped_by"] = gate(r)
            out.append(r)
        elif role in ("dev", "mgbench88"):
            r["cache_group"] = "eval"
            r["release_date"] = release(r)
            out.append(r)

    out.sort(key=lambda r: (r["cache_group"] != "eval", r["n_tokens"]))
    with OUT.open("w", encoding="utf-8") as f:
        for r in out:
            r.pop("_cost", None); r.pop("_pair", None)
            r.pop("_rel", None); r.pop("_unseen", None)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"total to cache: {len(out)} rows, {sum(cost_gb(r) for r in out):.0f} GB")
    for g, n in Counter(r["cache_group"] for r in out).most_common():
        sub = [r for r in out if r["cache_group"] == g]
        print(f"  {g:<10} {n:>5} rows  {sum(cost_gb(r) for r in sub):>5.0f} GB")
    print(f"  unseen overall: {sum(1 for r in out if r.get('unseen'))}")
    print("  lig_class:", dict(Counter(r.get("lig_class") for r in out
                                       if r["cache_group"] != "eval")))
    print("  unseen_x dropped_by:",
          dict(Counter(r.get("dropped_by") for r in out
                       if r["cache_group"] == "unseen_x")))

    msas = {Path(e["protein"]["msa"]).name for r in out
            for e in r["sequences"] if "protein" in e}
    json.dump(sorted(msas), (DATA / "boltz_cache_input" / "msa_needed.json").open("w"))
    print(f"\nunique MSA files needed: {len(msas)}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()

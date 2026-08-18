#!/usr/bin/env python
"""Select the MGD core out of the teammate's post-cutoff RCSB collection.

The collection is 6,579 rows and 83% of it is membrane lipid — post-2023-06 PDB
releases are dominated by cryo-EM membrane structures, which resolve large
numbers of bound lipids. CCD blacklists cannot catch them (`3PE` alone is 35% and
is absent from our 20-code LIPID list), so ligands are classified by STRUCTURE:
longest aliphatic run and aromatic atom count.

What survives is the part that matters: genuine CRBN-DDB1 / VHL-PROTAC / 14-3-3 /
TRIM21 ternary complexes, none of which the backbone has seen, with an interface
size that matches MGBench (27 vs 29) where our existing glue_like sits at 81.

Emits rows in `cache_list.jsonl` schema so caching and target-building need no
special casing, tagged `cache_group = mgd_core` and `role = train_newpdb` so the
dataloader can address them separately.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# titles that mark a genuine degrader / molecular-glue ternary complex
MGD_KW = ["cereblon", "crbn", "ddb1", "14-3-3", "vhl", "vcb", "cullin", "cul2",
          "ubiquitin", "degrad", "glue", "ikzf", "protac", "e3 ligase",
          "trim21", "gid4", "dcaf", "helios", "ikaros", "neosubstrate",
          "ternary"]


def smiles(r):
    s = [e["ligand"]["smiles"] for e in r["sequences"] if "ligand" in e]
    return s[0] if s else ""


def longest_chain(s):
    """Longest run of consecutive aliphatic carbons — 16+ means lipid."""
    flat = s.replace("(", "").replace(")", "")
    return max((len(m) for m in re.findall(r"C{4,}", flat)), default=0)


def n_aromatic(s):
    return len(re.findall(r"[a-z]", s))


def drug_like(r):
    s = smiles(r)
    return longest_chain(s) < 8 and n_aromatic(s) >= 6


def main():
    rows = [json.loads(l) for l in
            (DATA / "newpdb_rows.jsonl").open(encoding="utf-8")]
    titles = json.loads((DATA / "newpdb_titles.json").read_text())
    leaks = set(json.loads((DATA / "newpdb_leak_ids.json").read_text()))

    kept, drop = [], Counter()
    for r in rows:
        if r["complex_id"] in leaks:
            drop["integrity: leaks into MGBench/dev"] += 1
            continue
        if not drug_like(r):
            drop["structure: lipid / non-drug-like"] += 1
            continue
        t = (titles.get(r["pdb_id"].upper(), {}).get("t") or "").lower()
        if not t:
            drop["no title (unclassifiable)"] += 1
            continue
        if not any(w in t for w in MGD_KW):
            drop["title: not a degrader/glue system"] += 1
            continue
        r["cache_group"] = "mgd_core"
        r["role"] = "train_newpdb"
        r["lig_class"] = "glue_like"
        r["unseen"] = True
        r["release_date"] = r.get("qc", {}).get("release_date", "")
        r["source"] = "newpdb_rcsb"
        kept.append(r)

    print(f"{len(rows)} rows  ->  MGD core {len(kept)}")
    for k, v in drop.most_common():
        print(f"  dropped {v:>5}  {k}")

    out = DATA / "boltz_cache_input" / "cache_list_mgd_core.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    import numpy as np
    tok = np.array([r["n_tokens"] for r in kept])
    nc = [r.get("qc", {}).get("interface", {}).get("n_contacts") for r in kept]
    nc = [v for v in nc if isinstance(v, int)]
    print()
    print(f"  unique PDB {len({r['pdb_id'] for r in kept})}")
    print(f"  tokens  median {np.median(tok):.0f}  max {tok.max()}")
    print(f"  interface contacts median {np.median(nc):.0f}   (MGBench 29)")
    print(f"  cache cost {(tok.astype(float)**2*128*2*1.02/1e9).sum():.1f} GB")

    msas = {Path(e["protein"]["msa"]).name for r in kept
            for e in r["sequences"] if "protein" in e}
    json.dump(sorted(msas), (DATA / "mgd_core_msa_needed.json").open("w"))
    pdbs = sorted({r["pdb_id"] for r in kept})
    json.dump(pdbs, (DATA / "mgd_core_pdb_needed.json").open("w"))
    print(f"  MSA files needed {len(msas)}   structures needed {len(pdbs)}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()

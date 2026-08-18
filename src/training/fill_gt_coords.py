#!/usr/bin/env python
"""Write deposited coordinates into boltz's PROCESSED STRUCTURES.

The diffusion loss needs `feats["coords"]`, and the inference featuriser leaves
it all zeros because it never opens a deposited structure. Rather than patching
the featurised tensors — 138–286 GB if cached, and a tangle of one-hot index
remapping if cropped — the coordinates go in one level lower, in the processed
structure the featuriser reads from. Those are 0.01 MB each, and filling them
makes `feats["coords"]` and `atom_resolved_mask` come out right for free.

The processed structure gives us what we need to do the matching:

    chains    name, mol_type (0 protein, 3 ligand), atom_idx, atom_num
    residues  name, res_idx, atom_idx, atom_num          <- query positions
    atoms     name, coords, is_present                   <- CCD atom names

Protein atoms are matched by chain -> residue -> ATOM NAME against the deposit.
Ligand atoms have arbitrary names (`C50`, `C52`, …) but their ORDER is RDKit's
order from the input SMILES — verified 80/80 against denoised CIFs — so they are
filled by the same graph matching used for the token targets.

`is_present` is set honestly: an atom the deposit does not resolve is marked
absent, so `atom_resolved_mask` excludes it from the loss instead of teaching a
zero coordinate.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts_cache"))
from prep_targets import ligand_token_xyz                       # noqa: E402
from score_pilot import (DATA, coverage, expected_ligand,        # noqa: E402
                         iter_atoms, load_native, map_to_query,
                         pick_ligand)

CONTACT = 8.0


def native_atom_table(path: Path):
    """(chain, resid) -> {atom name: xyz}. `load()` keeps per-residue atoms but
    drops their names, and names are exactly what protein matching needs."""
    tab = defaultdict(dict)
    for rec, c, rn, si, an, xyz, el in iter_atoms(path):
        if el == "H":
            continue
        tab[(c, si)][an] = xyz
    return tab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", nargs="+", required=True)
    ap.add_argument("--processed", type=Path, required=True,
                    help="dir holding processed/structures/*.npz")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    src = args.processed / "processed" / "structures"
    args.out.mkdir(parents=True, exist_ok=True)

    rows, seen = [], set()
    for p in args.jsonl:
        for line in Path(p).open(encoding="utf-8"):
            r = json.loads(line)
            if r["complex_id"] in seen:
                continue
            seen.add(r["complex_id"])
            rows.append(r)
    if args.limit:
        rows = rows[: args.limit]
    print(f"rows: {len(rows)}")

    stat = Counter()
    frac_prot, frac_lig = [], []
    filled_ids = []
    for k, r in enumerate(rows):
        cid = r["complex_id"]
        f = src / f"{cid}.npz"
        if not f.exists():
            stat["no processed structure"] += 1
            continue
        native = DATA / r["structure_path"]
        if not native.exists():
            stat["no deposit"] += 1
            continue

        d = dict(np.load(f, allow_pickle=True))
        atoms = d["atoms"].copy()
        residues = d["residues"].copy()
        chains = d["chains"]
        atoms["coords"] = 0.0
        atoms["is_present"] = False

        try:
            nat, nhet = load_native(native)
            tab = native_atom_table(native)
        except Exception:                                      # noqa: BLE001
            stat["deposit parse failed"] += 1
            continue

        queries = [e["protein"]["sequence"] for e in r["sequences"]
                   if "protein" in e]
        prot_chains = [c for c in chains if c["mol_type"] == 0]
        if len(queries) < 2 or len(prot_chains) < 2:
            stat["not two protein chains"] += 1
            continue

        # chain assignment: same enumerate-copies logic as the token targets,
        # because assembly copies are 45 A apart and greedy matching mixes them
        cands = []
        for q in queries:
            c = [(coverage(v["seq"], q), n) for n, v in nat.items()
                 if len(v["seq"]) >= 4]
            cands.append([n for cov, n in sorted(c, reverse=True) if cov > 0.6])
        if not all(cands):
            stat["no chain match"] += 1
            continue
        best, nbest = None, -1
        for a in cands[0][:4]:
            for b in cands[1][:4]:
                if a == b:
                    continue
                dd = np.linalg.norm(nat[a]["rep"][:, None] - nat[b]["rep"][None],
                                    axis=-1)
                n = int((dd < CONTACT).sum())
                if n > nbest:
                    best, nbest = (a, b), n
        if best is None:
            stat["no chain pair"] += 1
            continue

        # ---- protein atoms, matched by name -----------------------------
        filled = total = 0
        for ci, (pc, q, nc) in enumerate(zip(prot_chains, queries, best)):
            inv = {qp: ni for ni, qp in map_to_query(nat[nc]["seq"], q).items()}
            r0, rn = int(pc["res_idx"]), int(pc["res_num"])
            for j in range(rn):
                res = residues[r0 + j]
                ni = inv.get(j)
                a0, an_ = int(res["atom_idx"]), int(res["atom_num"])
                total += an_
                if ni is None:
                    residues[r0 + j]["is_present"] = False
                    continue
                resid = nat[nc]["rid"][ni]
                names = tab.get((nc, resid), {})
                hit = 0
                for t in range(a0, a0 + an_):
                    nm = str(atoms[t]["name"]).strip()
                    if nm in names:
                        atoms[t]["coords"] = names[nm]
                        atoms[t]["is_present"] = True
                        hit += 1
                residues[r0 + j]["is_present"] = hit > 0
                filled += hit
        frac_prot.append(filled / max(total, 1))

        # ---- ligand atoms, matched by graph -----------------------------
        lig_chains = [c for c in chains if c["mol_type"] == 3]
        lfrac = 0.0
        if lig_chains:
            g = pick_ligand(nhet, nat[best[0]]["all"], nat[best[1]]["all"],
                            expected_ligand(r))
            lxyz, lmask, why = ligand_token_xyz(r, g)
            lc = lig_chains[0]
            a0, an_ = int(lc["atom_idx"]), int(lc["atom_num"])
            if lxyz is not None and len(lxyz) == an_:
                atoms["coords"][a0:a0 + an_] = lxyz
                atoms["is_present"][a0:a0 + an_] = lmask
                lfrac = float(np.mean(lmask))
                r0 = int(lc["res_idx"])
                for j in range(int(lc["res_num"])):
                    residues[r0 + j]["is_present"] = bool(lmask.any())
            else:
                stat[f"ligand: {why if lxyz is None else 'atom count differs'}"] += 1
                r0 = int(lc["res_idx"])
                for j in range(int(lc["res_num"])):
                    residues[r0 + j]["is_present"] = False
        frac_lig.append(lfrac)

        d["atoms"] = atoms
        d["residues"] = residues
        d["coords"] = np.array([(c,) for c in atoms["coords"]],
                               dtype=d["coords"].dtype)
        np.savez(args.out / f"{cid}.npz", **d)
        filled_ids.append(cid)
        stat["OK"] += 1
        if (k + 1) % 300 == 0:
            print(f"  {k+1}/{len(rows)}  ok={stat['OK']}", flush=True)

    (args.out / "_filled.json").write_text(json.dumps(filled_ids))
    print(f"\n=== filled {stat['OK']} / {len(rows)} ===")
    for kk, v in stat.most_common():
        if kk != "OK":
            print(f"  {kk:<40} {v}")
    if frac_prot:
        print(f"\nprotein atoms resolved: median "
              f"{100*np.median(frac_prot):.1f}%   p10 {100*np.percentile(frac_prot,10):.1f}%")
    if frac_lig:
        print(f"ligand atoms supervised: median {100*np.median(frac_lig):.1f}%   "
              f"complexes with none: {100*np.mean(np.array(frac_lig)==0):.1f}%")


if __name__ == "__main__":
    main()

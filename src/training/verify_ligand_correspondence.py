#!/usr/bin/env python
"""Can we put REAL ground-truth coordinates on the ligand tokens?

Today the ligand receives no supervision at all: `prep_targets.py` leaves
`token_xyz` NaN for ligand tokens, so `token_mask` is False, and the distogram
loss drops masked pairs entirely. For an MGD-specialised model that is the
strangest fact in the setup.

The reason it was left that way is that the deposited ligand and our ligand
tokens share no atom ordering. The deposit uses the CCD entry (`0AN`) with CCD
atom names; our tokens come from parsing the input SMILES. Measured on 8PPZ:
38 atoms and identical composition on both sides, but the deposit starts with a
chlorine and the prediction with a carbon.

Two facts suggest the correspondence is recoverable:

  1. the ligand-RMSD work established that graph matching over all automorphisms
     recovers deposit -> prediction reliably (80/88, zero fallbacks)
  2. a spot check found RDKit's atom order from SMILES equals the order boltz
     writes, i.e. the token order (12/12)

If both hold at scale, then at target-build time we can map deposit atoms into
token order and give the ligand real coordinates — and then the EXISTING
distogram loss supervises protein-ligand and intra-ligand distances, with no new
loss term and no new hyperparameter.

This script tests exactly that, and reports the two things that would break it:
missing/failed graph matches, and symmetric molecules where the mapping is not
unique (for a loss the choice must be FIXED at build time, not re-picked每 step).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts_cache"))
from score_pilot import (DATA, _elem_list, expected_ligand,        # noqa: E402
                         load, load_native, pick_ligand)


def flat_mol(mol):
    """Strip bond orders and aromaticity so a SMILES-derived mol and a
    coordinate-derived mol can be compared on connectivity alone. Perceiving
    bond orders from coordinates needs formal charges and fails on metals, so
    the two sides would otherwise never agree."""
    from rdkit import Chem
    rw = Chem.RWMol()
    for a in mol.GetAtoms():
        na = Chem.Atom(a.GetAtomicNum())
        na.SetNoImplicit(True)
        na.SetIsAromatic(False)
        rw.AddAtom(na)
    for b in mol.GetBonds():
        rw.AddBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), Chem.BondType.SINGLE)
    return rw.GetMol()


def mol_from_xyz(xyz, elems):
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds
    rw = Chem.RWMol()
    conf = Chem.Conformer(len(xyz))
    for i, (e, p) in enumerate(zip(elems, xyz)):
        sym = e.capitalize() if len(e) > 1 else e.upper()
        try:
            at = Chem.Atom(sym)
        except Exception:                                      # noqa: BLE001
            return None
        at.SetNoImplicit(True)
        rw.AddAtom(at)
        conf.SetAtomPosition(i, [float(c) for c in p])
    m = rw.GetMol()
    m.AddConformer(conf)
    try:
        rdDetermineBonds.DetermineConnectivity(m)
    except Exception:                                          # noqa: BLE001
        return None
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", nargs="+", required=True)
    ap.add_argument("--preds", type=Path, default=None,
                    help="dir with denoised CIFs; enables the order check")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    from rdkit import Chem
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    rows = []
    for p in args.jsonl:
        rows += [json.loads(l) for l in Path(p).open(encoding="utf-8")]
    seen = set()
    rows = [r for r in rows if not (r["complex_id"] in seen or seen.add(r["complex_id"]))]
    if args.limit:
        rows = rows[: args.limit]
    print(f"rows: {len(rows)}\n")

    stat = Counter()
    autos, order_ok, order_tot, mapped = [], 0, 0, []
    for k, r in enumerate(rows):
        cid = r["complex_id"]
        smi = [e["ligand"]["smiles"] for e in r["sequences"] if "ligand" in e]
        if not smi:
            stat["no SMILES"] += 1
            continue
        rd = Chem.MolFromSmiles(smi[0])
        if rd is None:
            stat["SMILES unparseable"] += 1
            continue
        n_rd = rd.GetNumAtoms()

        # token-count consistency: n_tokens - lenA - lenB must equal the heavy
        # atom count, otherwise the token layout is not what we assume
        q = [len(e["protein"]["sequence"]) for e in r["sequences"] if "protein" in e]
        if len(q) >= 2:
            n_lig_tok = r["n_tokens"] - q[0] - q[1]
            if n_lig_tok != n_rd:
                stat[f"token count mismatch"] += 1
                continue

        native = DATA / r["structure_path"]
        if not native.exists():
            stat["no structure"] += 1
            continue
        try:
            nat, nhet = load_native(native)
        except Exception:                                      # noqa: BLE001
            stat["structure parse failed"] += 1
            continue
        chains = [c for c in nat if len(nat[c]["seq"]) >= 4]
        if len(chains) < 2:
            stat["fewer than 2 chains"] += 1
            continue
        g = pick_ligand(nhet, nat[chains[0]]["all"], nat[chains[1]]["all"],
                        expected_ligand(r))
        if g is None:
            stat["no ligand in deposit"] += 1
            continue
        ne = _elem_list(g)
        if len(g["xyz"]) != n_rd or sorted(e.upper() for e in ne) != \
                sorted(a.GetSymbol().upper() for a in rd.GetAtoms()):
            stat["composition differs from SMILES"] += 1
            continue

        nm = mol_from_xyz(g["xyz"], ne)
        if nm is None:
            stat["connectivity perception failed"] += 1
            continue
        try:
            m = nm.GetSubstructMatches(flat_mol(rd), uniquify=False,
                                       useChirality=False, maxMatches=20000)
        except Exception:                                      # noqa: BLE001
            m = ()
        if not m:
            stat["graph match failed"] += 1
            continue
        stat["OK"] += 1
        autos.append(len(m))
        mapped.append(cid)

        # order check, only where a denoised CIF exists
        if args.preds:
            cif = args.preds / cid / f"{cid}_model_0.cif"
            if cif.exists():
                try:
                    _, phet = load(cif)
                except Exception:                              # noqa: BLE001
                    phet = {}
                cands = [v for v in phet.values() if len(v["xyz"]) == n_rd]
                if cands:
                    order_tot += 1
                    pe = [e.upper() for e in _elem_list(cands[0])]
                    if pe == [a.GetSymbol().upper() for a in rd.GetAtoms()]:
                        order_ok += 1
        if (k + 1) % 250 == 0:
            print(f"  {k+1}/{len(rows)}  OK={stat['OK']}", flush=True)

    print("\n=== deposit -> token-order mapping ===")
    tot = sum(stat.values())
    for kk, v in stat.most_common():
        print(f"  {kk:<34} {v:>5}  ({100*v/tot:.1f}%)")

    if autos:
        a = np.array(autos)
        print(f"\nautomorphisms per ligand: median {np.median(a):.0f}  "
              f"unique(=1) {100*np.mean(a == 1):.1f}%  "
              f"max {a.max()}")
        print("  (>1 means the mapping is not unique; the loss must FIX one "
              "choice at build time)")
    if order_tot:
        print(f"\nRDKit-from-SMILES order == denoised CIF order: "
              f"{order_ok}/{order_tot}  ({100*order_ok/order_tot:.1f}%)")
        print("  this is the assumption that RDKit order == cache token order")

    if args.out:
        args.out.write_text(json.dumps(
            {"ok": stat["OK"], "total": tot, "reasons": dict(stat),
             "order_ok": order_ok, "order_total": order_tot,
             "mapped": mapped}, indent=1), encoding="utf-8")
        print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()

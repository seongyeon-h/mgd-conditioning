#!/usr/bin/env python
"""Does z know where the glue sits on EACH protein?

The protein-protein probe showed z is wrong about the interface whenever the
denoiser fails. The follow-up question is whether the raw material for fixing it
is present: Pairformer's triangle update computes

    z_ij  <-  sum_k f(z_ik, z_jk)

so if z knows "ligand token k is close to residue i" AND "close to residue j",
the i-j contact is derivable. An adapter could then *construct* the interface
even though z does not currently state it. If z only knows one side, it cannot.

Atom correspondence between the deposited ligand and our SMILES-derived ligand
tokens does not exist (different naming, different order — the reason L-RMSD was
abandoned). So the question is posed correspondence-free:

    for each protein residue, how far is the NEAREST ligand atom / token?

ground truth  : min over deposited ligand heavy atoms of |CB_res - atom|
head prediction: min over ligand TOKENS of the head's predicted distance

Both are "distance to the nearest bit of ligand", which needs no matching.
Emits token indices only; the server side never sees a structure.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_pilot import (DATA, coverage, expected_ligand,       # noqa: E402
                         load_native, map_to_query, pick_ligand)

POCKET = 8.0        # residue counts as pocket if a ligand atom is within this
FAR = 20.0
MAX_PER_SET = 400


def main():
    rows = [json.loads(l) for l in
            (DATA / "pilot" / "pilot_cache_input.jsonl").open(encoding="utf-8")]
    scores = {s["complex_id"]: s for s in
              (json.loads(l) for l in
               (DATA / "pilot" / "scores.jsonl").open(encoding="utf-8"))}

    out, skipped = [], 0
    for r in rows:
        cid = r["complex_id"]
        native = DATA / r["structure_path"]
        if cid not in scores or not native.exists():
            skipped += 1
            continue
        queries = [e["protein"]["sequence"] for e in r["sequences"]
                   if "protein" in e]
        if len(queries) < 2:
            skipped += 1
            continue
        n_lig = r["n_tokens"] - len(queries[0]) - len(queries[1])
        if n_lig < 3:                      # no ligand tokens to look at
            skipped += 1
            continue
        try:
            nat, nhet = load_native(native)
        except Exception:                                       # noqa: BLE001
            skipped += 1
            continue

        cands = []
        for q in queries:
            c = [(coverage(d["seq"], q), n) for n, d in nat.items()
                 if len(d["seq"]) >= 4]
            cands.append([n for cov, n in sorted(c, reverse=True) if cov > 0.6])
        if not all(cands):
            skipped += 1
            continue
        best, nbest = None, -1
        for a in cands[0][:4]:
            for b in cands[1][:4]:
                if a == b:
                    continue
                d = np.linalg.norm(nat[a]["rep"][:, None] - nat[b]["rep"][None],
                                   axis=-1)
                n = int((d < POCKET).sum())
                if n > nbest:
                    best, nbest = (a, b), n
        if best is None:
            skipped += 1
            continue
        _lg = pick_ligand(nhet, nat[best[0]]["all"], nat[best[1]]["all"],
                          expected_ligand(r))
        lig = _lg["xyz"] if _lg is not None else None
        if lig is None or len(lig) < 3:
            skipped += 1
            continue

        rec = {"complex_id": cid, "role": r["role"], "n_tokens": r["n_tokens"],
               "lig_start": len(queries[0]) + len(queries[1]),
               "n_lig_tokens": n_lig, "dockq": scores[cid]["dockq"],
               "fnat": scores[cid]["fnat"], "chains": {}}
        ok = True
        # token layout is [chain A residues][chain B residues][ligand atoms],
        # so chain B's query positions must be shifted by len(A)
        offsets = [0, len(queries[0])]
        for ci, (chain, q) in enumerate(zip(best, queries)):
            off = offsets[ci]
            m = map_to_query(nat[chain]["seq"], q)
            idx = np.array(sorted(m)); qp = np.array([m[i] for i in idx])
            cb = nat[chain]["rep"][idx]
            dmin = np.linalg.norm(cb[:, None] - lig[None], axis=-1).min(1)
            pk = np.where(dmin < POCKET)[0]
            fr = np.where(dmin > FAR)[0]
            if len(pk) < 3:
                ok = False
                break
            if len(pk) > MAX_PER_SET:
                pk = pk[np.linspace(0, len(pk) - 1, MAX_PER_SET).astype(int)]
            if len(fr) > MAX_PER_SET:
                fr = fr[np.linspace(0, len(fr) - 1, MAX_PER_SET).astype(int)]
            rec["chains"][f"chain{ci}"] = {
                "pocket_tokens": [int(off + qp[i]) for i in pk],
                "pocket_true_d": [round(float(dmin[i]), 2) for i in pk],
                "far_tokens": [int(off + qp[i]) for i in fr],
            }
        if not ok:
            skipped += 1
            continue
        out.append(rec)

    p = DATA / "pilot" / "ligand_probe_input.json"
    json.dump(out, p.open("w"), separators=(",", ":"))
    print(f"complexes {len(out)}  skipped {skipped}")
    print(f"  failed (DockQ<0.10): {sum(1 for x in out if x['dockq'] < 0.10)}")
    tot = sum(len(c['pocket_tokens']) for x in out for c in x['chains'].values())
    print(f"  pocket residues total: {tot}")
    print(f"-> {p}  ({p.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()

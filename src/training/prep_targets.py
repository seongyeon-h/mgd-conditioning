#!/usr/bin/env python
"""Precompute ground-truth targets aligned to the CACHED tokenisation.

The cache was built through the inference path (sequence + SMILES), so its
tokens are `[chain A residues][chain B residues][ligand atoms]` in query order —
verified 8/8 against `n_tokens`. Boltz's own training featuriser tokenises from
the deposited structure instead, which drops unresolved residues and would
silently misalign against the cache. So targets are built here, keyed to the
cache's tokenisation, by aligning each deposited chain to its query sequence.

Per complex this writes a few KB:

  token_xyz    (N,3) f32  distogram reference atom per token: CB, CA for GLY
                          (`res_to_disto_atom_id`). NaN where unresolved.
  token_mask   (N,)  bool tokens with a usable coordinate
  is_protein   (N,)  bool
  lig_nearest  (N,)  f32  distance from each protein token to the NEAREST
                          deposited ligand atom. Correspondence-free, which is
                          the only way to supervise glue placement: deposited
                          ligand atoms and our SMILES-derived ligand tokens
                          share no ordering (the reason L-RMSD was abandoned).
  lig_slice    (2,)  i32  [start, end) of ligand tokens

The distogram loss uses `token_xyz`; the pocket loss uses `lig_nearest`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts_cache"))
from score_pilot import (DATA, coverage, expected_ligand,        # noqa: E402
                         load_native, map_to_query, pick_ligand)

CONTACT = 8.0



LIG_AMBIG = 1.0     # A; atoms whose position depends on the automorphism choice


def ligand_token_xyz(row, group):
    """Ground-truth coordinates for the LIGAND tokens, in token order.

    The deposit names its ligand by CCD entry with CCD atom names; our tokens
    come from parsing the input SMILES, so atom i is not atom i (measured on
    8PPZ: same 38 atoms, deposit starts with Cl, tokens start with C). The
    correspondence is recovered by matching the two molecular graphs, the same
    machinery that fixed L-RMSD.

    Two facts make this safe, both measured over 1,120 rows:
      * graph matching succeeds on 86.6%; the rest keep NaN and are simply not
        supervised, exactly as before
      * RDKit's atom order from SMILES equals the order boltz writes (80/80 on
        every MGBench row that has a denoised CIF), i.e. the token order

    Symmetric molecules have several valid mappings (median 4). A loss cannot
    re-pick one each step, so one is fixed here — and per-atom, any atom whose
    position moves more than LIG_AMBIG between mappings is masked out rather
    than taught an arbitrary choice. Measured: that affects almost nothing for
    90% of ligands (p90 displacement 0.07 A) and only the genuinely symmetric
    9.2% lose atoms.

    Returns (xyz, mask, reason) with xyz/mask of length n_lig, or (None, None,
    reason) when no mapping exists.
    """
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    smi = [e["ligand"]["smiles"] for e in row["sequences"] if "ligand" in e]
    if not smi:
        return None, None, "no SMILES"
    rd = Chem.MolFromSmiles(smi[0])
    if rd is None:
        return None, None, "SMILES unparseable"
    n = rd.GetNumAtoms()
    if group is None or len(group["xyz"]) != n:
        return None, None, "atom count differs"
    ne = [e.upper() for e in _elem_list_local(group)]
    if sorted(ne) != sorted(a.GetSymbol().upper() for a in rd.GetAtoms()):
        return None, None, "composition differs"

    def flat(mol):
        rw = Chem.RWMol()
        for a in mol.GetAtoms():
            na = Chem.Atom(a.GetAtomicNum())
            na.SetNoImplicit(True)
            na.SetIsAromatic(False)
            rw.AddAtom(na)
        for b in mol.GetBonds():
            rw.AddBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(),
                       Chem.BondType.SINGLE)
        return rw.GetMol()

    X = np.asarray(group["xyz"], float)
    rw = Chem.RWMol()
    conf = Chem.Conformer(n)
    for i, (e, pos) in enumerate(zip(ne, X)):
        try:
            at = Chem.Atom(e.capitalize() if len(e) > 1 else e)
        except Exception:                                      # noqa: BLE001
            return None, None, "element unknown"
        at.SetNoImplicit(True)
        rw.AddAtom(at)
        conf.SetAtomPosition(i, [float(c) for c in pos])
    nm = rw.GetMol()
    nm.AddConformer(conf)
    try:
        rdDetermineBonds.DetermineConnectivity(nm)
        maps = nm.GetSubstructMatches(flat(rd), uniquify=False,
                                      useChirality=False, maxMatches=2000)
    except Exception:                                          # noqa: BLE001
        return None, None, "graph match failed"
    if not maps:
        return None, None, "graph match failed"

    P = np.stack([X[list(mp)] for mp in maps])        # (A, n, 3) per token
    xyz = P[0]
    disp = np.linalg.norm(P - xyz[None], axis=-1).max(0) if len(P) > 1 \
        else np.zeros(n)
    return xyz.astype(np.float32), (disp <= LIG_AMBIG), "ok"


def _elem_list_local(g):
    e = g.get("elem_list")
    return list(e) if e and len(e) == len(g["xyz"]) else [""] * len(g["xyz"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=Path,
                    default=DATA / "boltz_cache_input" / "cache_list.jsonl")
    ap.add_argument("--out", type=Path, default=DATA / "train_targets")
    ap.add_argument("--groups", default="selected,unseen_x,eval",
                    help="cache_group values to build targets for")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    want = set(args.groups.split(","))

    rows = [json.loads(l) for l in args.jsonl.open(encoding="utf-8")]
    rows = [r for r in rows if r.get("cache_group", "selected") in want]
    if args.limit:
        rows = rows[: args.limit]
    print(f"targets to build: {len(rows)}")

    # Windows paths are case-insensitive, so `4UM3_k_l_09R.npz` and
    # `4UM3_K_L_09R.npz` are the SAME file. The `dst.exists()` skip then counts
    # the second row as already built and writes nothing, and on the
    # case-sensitive server that row simply has no target and is dropped by the
    # loader. 182 such groups exist in `cache_list.jsonl` (370 rows), all
    # training rows. It is data loss rather than corruption — a file only ever
    # holds the content of the row that names it exactly — but it is silent, so
    # refuse to run instead.
    import os
    from collections import defaultdict as _dd
    if os.name == "nt":
        seen = _dd(set)
        for r in rows:
            seen[r["complex_id"].lower()].add(r["complex_id"])
        clash = {k: v for k, v in seen.items() if len(v) > 1}
        if clash:
            ex = list(clash.values())[:3]
            raise SystemExit(
                f"{len(clash)} complex_id groups differ only by case and would "
                f"collide on this filesystem, e.g. {ex}. Build them in separate "
                f"batches (or on the server) so each output name is unique.")

    manifest, fail = [], {}
    from collections import Counter as _C
    lig_sup, lig_skip = {}, _C()
    for k, r in enumerate(rows):
        cid = r["complex_id"]
        dst = args.out / f"{cid}.npz"
        if dst.exists():
            manifest.append(cid)
            continue
        native = DATA / r["structure_path"]
        if not native.exists():
            fail[cid] = "no structure"
            continue
        queries = [e["protein"]["sequence"] for e in r["sequences"]
                   if "protein" in e]
        if len(queries) < 2:
            fail[cid] = "not 2 proteins"
            continue
        N = r["n_tokens"]
        la, lb = len(queries[0]), len(queries[1])
        if la + lb > N:
            fail[cid] = "token layout mismatch"
            continue
        try:
            nat, nhet = load_native(native)
        except Exception as e:                                   # noqa: BLE001
            fail[cid] = f"parse: {type(e).__name__}"
            continue

        cands = []
        for q in queries:
            c = [(coverage(d["seq"], q), n) for n, d in nat.items()
                 if len(d["seq"]) >= 4]
            cands.append([n for cov, n in sorted(c, reverse=True) if cov > 0.6])
        if not all(cands):
            fail[cid] = "no chain match"
            continue
        # enumerate copies: greedy matching mixes assembly copies that never touch
        best, nbest = None, -1
        for a in cands[0][:4]:
            for b in cands[1][:4]:
                if a == b:
                    continue
                d = np.linalg.norm(nat[a]["rep"][:, None] - nat[b]["rep"][None],
                                   axis=-1)
                n = int((d < CONTACT).sum())
                if n > nbest:
                    best, nbest = (a, b), n
        if best is None:
            fail[cid] = "no chain pair"
            continue

        xyz = np.full((N, 3), np.nan, dtype=np.float32)
        mask = np.zeros(N, dtype=bool)
        is_prot = np.zeros(N, dtype=bool)
        is_prot[: la + lb] = True
        for ci, (chain, q) in enumerate(zip(best, queries)):
            off = 0 if ci == 0 else la
            m = map_to_query(nat[chain]["seq"], q)
            for ni, qp in m.items():
                t = off + qp
                if t < (la if ci == 0 else la + lb):
                    xyz[t] = nat[chain]["rep"][ni]
                    mask[t] = True

        lig_near = np.full(N, np.nan, dtype=np.float32)
        _lg = pick_ligand(nhet, nat[best[0]]["all"], nat[best[1]]["all"],
                          expected_ligand(r))
        lig = _lg["xyz"] if _lg is not None else None
        if lig is not None and len(lig) >= 3:
            good = np.where(mask)[0]
            d = np.linalg.norm(xyz[good][:, None] - lig[None], axis=-1).min(1)
            lig_near[good] = d.astype(np.float32)

        # ligand tokens: real coordinates where the graph match succeeds
        lxyz, lmask, why = ligand_token_xyz(r, _lg)
        n_lig = N - (la + lb)
        if lxyz is not None and len(lxyz) == n_lig:
            xyz[la + lb:] = lxyz
            mask[la + lb:] = lmask
            lig_sup[cid] = int(lmask.sum())
        else:
            lig_skip[why if lxyz is None else "token count differs"] += 1

        np.savez_compressed(
            dst, token_xyz=xyz, token_mask=mask, is_protein=is_prot,
            lig_nearest=lig_near,
            lig_slice=np.array([la + lb, N], dtype=np.int32),
            n_resolved=np.array([int(mask.sum())], dtype=np.int32),
            n_interface=np.array([nbest], dtype=np.int32))
        manifest.append(cid)
        if (k + 1) % 400 == 0:
            print(f"  {k+1}/{len(rows)}  ok={len(manifest)} fail={len(fail)}",
                  flush=True)

    if lig_sup or lig_skip:
        tot = len(lig_sup) + sum(lig_skip.values())
        n_at = sum(lig_sup.values())
        print(f"\nligand supervision: {len(lig_sup)}/{tot} complexes "
              f"({100*len(lig_sup)/max(tot,1):.1f}%), {n_at} atoms with GT")
        for kk, v in lig_skip.most_common():
            print(f"  skipped {v:>5}  {kk}")

    (args.out / "_manifest.json").write_text(json.dumps(manifest))
    print(f"\nbuilt {len(manifest)}, failed {len(fail)}")
    from collections import Counter
    for reason, n in Counter(fail.values()).most_common():
        print(f"  {n:>5}  {reason}")
    tot = sum(f.stat().st_size for f in args.out.glob("*.npz"))
    print(f"-> {args.out}  ({tot/1e6:.1f} MB)")


if __name__ == "__main__":
    main()

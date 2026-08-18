#!/usr/bin/env python
"""Final gate on the depth-sweep dataset — run this immediately before training.

`build_sweep_set.py` decides what SHOULD be in the set; this checks what the
dataloader can actually load and what the loss will actually see. The two have
diverged before: rows survived selection but had no cached trunk (OOM from
another team's job) or no GT target (missing source structure), and the dataset
drops those silently, so the run would have trained on fewer rows than reported.

Checks, in order of how badly they would corrupt the sweep:

  loadable       cache npz + target npz both present, token counts agree
  integrity      no PDB / protein-pair / ligand overlap with MGBench-88 or dev
  supervision    every row has inter-chain contacts to supervise
  composition    interface and token distributions, unseen share, per group
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mgd_module1 import CONTACT                                     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--target-dir", type=Path, required=True)
    ap.add_argument("--jsonl", type=Path, required=True)
    ap.add_argument("--held-jsonl", type=Path, required=True,
                    help="cache_list.jsonl — source of the dev / mgbench88 rows")
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.jsonl.open(encoding="utf-8")]
    allr = [json.loads(l) for l in args.held_jsonl.open(encoding="utf-8")]
    held = [r for r in allr if r.get("role") in ("dev", "mgbench88")]

    def pair(r):
        return tuple(sorted(e["protein"]["sequence"] for e in r["sequences"]
                            if "protein" in e))

    held_pdb = {r["pdb_id"].upper() for r in held}
    held_pair = {pair(r) for r in held}
    held_lig = {(r.get("ligand_ccd") or "").upper() for r in held} - {""}

    # ---- loadable ---------------------------------------------------------
    ok, bad = [], Counter()
    for r in rows:
        cid = r["complex_id"]
        cp = args.cache_dir / f"{cid}.npz"
        tp = args.target_dir / f"{cid}.npz"
        if not cp.exists():
            bad["no cached trunk"] += 1
            continue
        if not tp.exists():
            bad["no GT target"] += 1
            continue
        ok.append(r)

    print(f"selected {len(rows)}  ->  loadable {len(ok)}")
    for k, v in bad.most_common():
        print(f"  unusable {v:>4}  {k}")

    # ---- integrity --------------------------------------------------------
    viol = Counter()
    for r in ok:
        if r["pdb_id"].upper() in held_pdb:
            viol["PDB id shared with MGBench/dev"] += 1
        if pair(r) in held_pair:
            viol["protein pair shared with MGBench/dev"] += 1
        if (r.get("ligand_ccd") or "").upper() in held_lig:
            viol["ligand CCD shared with MGBench/dev"] += 1
    print("\nintegrity vs MGBench-88 + dev "
          f"({len(held)} rows, {len(held_pdb)} PDB, {len(held_lig)} ligands):")
    if viol:
        for k, v in viol.most_common():
            print(f"  !! {v:>4}  {k}")
    else:
        print("  clean on all three axes (PDB id / protein pair / ligand CCD)")

    # ---- supervision + composition ----------------------------------------
    n_inter, tok_mismatch, no_inter = [], 0, []
    for r in ok:
        cid = r["complex_id"]
        t = dict(np.load(args.target_dir / f"{cid}.npz"))
        c = np.load(args.cache_dir / f"{cid}.npz")
        if int(c["s"].shape[0]) != len(t["token_mask"]):
            tok_mismatch += 1
            continue
        q = [len(e["protein"]["sequence"]) for e in r["sequences"]
             if "protein" in e]
        chain = np.full(len(t["token_mask"]), 2, dtype=np.int64)
        chain[: q[0]] = 0
        chain[q[0]: q[0] + q[1]] = 1
        m, xyz = t["token_mask"], t["token_xyz"]
        a = np.where(m & (chain == 0))[0]
        b = np.where(m & (chain == 1))[0]
        k = 0
        if len(a) and len(b):
            d = np.linalg.norm(xyz[a][:, None] - xyz[b][None], axis=-1)
            k = int((d < CONTACT).sum())
        n_inter.append(k)
        if k == 0:
            no_inter.append(cid)

    print(f"\nsupervision: token-count mismatch {tok_mismatch}, "
          f"zero inter-chain contacts {len(no_inter)}")
    if no_inter:
        print("  ", no_inter[:8])
    if n_inter:
        v = np.array(n_inter)
        print(f"  inter-chain contacts  median {np.median(v):.0f}  "
              f"p10 {np.percentile(v, 10):.0f}  p90 {np.percentile(v, 90):.0f}")

    print("\ncomposition:")
    for g in sorted({r.get("cache_group") for r in ok}):
        sub = [r for r in ok if r.get("cache_group") == g]
        tok = np.array([r["n_tokens"] for r in sub])
        nc = [r.get("qc", {}).get("interface", {}).get("n_contacts") for r in sub]
        nc = [x for x in nc if isinstance(x, int)]
        print(f"  {g:<16} {len(sub):>5} rows  "
              f"{len({pair(r) for r in sub}):>4} pairs  "
              f"PDB {len({r['pdb_id'] for r in sub}):>4}  "
              f"tok med {np.median(tok):>4.0f}  "
              f"over384 {100 * (tok > 384).mean():>4.0f}%  "
              f"iface med {np.median(nc) if nc else float('nan'):>4.0f}  "
              f"unseen {sum(1 for r in sub if r.get('unseen')):>4}")
    tok = np.array([r["n_tokens"] for r in ok])
    print(f"  {'TOTAL':<16} {len(ok):>5} rows  "
          f"{len({pair(r) for r in ok}):>4} pairs  "
          f"PDB {len({r['pdb_id'] for r in ok}):>4}  "
          f"tok med {np.median(tok):>4.0f}  "
          f"over384 {100 * (tok > 384).mean():>4.0f}%")


if __name__ == "__main__":
    main()

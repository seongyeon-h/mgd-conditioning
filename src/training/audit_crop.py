#!/usr/bin/env python
"""Audit the finalized crop against the real sweep set before training runs.

Three things have to hold, and the first two have already failed once:

  1. the ligand survives  — the first crop ranked tokens by distance, and ligand
     tokens have no coordinate, so 91% of long complexes lost the glue entirely
  2. BOTH proteins survive — a crop centred in one chain's pocket is only useful
     if the partner chain comes with it; otherwise the inter-chain distogram
     loss, the only term that matters, has nothing to supervise
  3. the crop actually varies across epochs, or it is not augmentation

Nothing here is inferred from the code; every number is measured by running the
dataset's own `_select` on the cached targets.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mgd_module1 import CONTACT, CachedTrunkDataset                     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--target-dir", type=Path, required=True)
    ap.add_argument("--jsonl", type=Path, required=True)
    ap.add_argument("--groups", default="sweep_existing,mgd_core")
    ap.add_argument("--crop", type=int, default=384)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    ds = CachedTrunkDataset(args.cache_dir, args.target_dir, args.jsonl,
                        groups=tuple(args.groups.split(",")),
                        lig_classes=("glue_like",), crop=args.crop)
    print(f"rows visible to the loader: {len(ds)}")

    long_n = 0
    no_lig, no_a, no_b, no_inter = 0, 0, 0, 0
    lig_kept, pocket_frac, inter_kept, distinct = [], [], [], []

    for i, r in enumerate(ds.rows):
        cid = r["complex_id"]
        t = dict(np.load(args.target_dir / f"{cid}.npz"))
        n_tok = len(t["token_mask"])
        q = [e["protein"]["sequence"] for e in r["sequences"] if "protein" in e]
        chain = np.full(n_tok, 2, dtype=np.int64)
        if len(q) >= 2:
            chain[: len(q[0])] = 0
            chain[len(q[0]): len(q[0]) + len(q[1])] = 1
        if n_tok <= args.crop:
            continue
        long_n += 1

        xyz, mask, lign = t["token_xyz"], t["token_mask"], t["lig_nearest"]
        # reference: pocket residues and true inter-chain contacts, uncropped
        pocket_all = np.where(mask & (chain != 2) &
                              np.isfinite(lign) & (lign < CONTACT))[0]
        a = np.where(mask & (chain == 0))[0]
        b = np.where(mask & (chain == 1))[0]
        inter_all = 0
        if len(a) and len(b):
            d = np.linalg.norm(xyz[a][:, None] - xyz[b][None], axis=-1)
            ia, ib = np.where(d < CONTACT)
            inter_all = set(zip(a[ia].tolist(), b[ib].tolist()))

        sels = []
        for _ in range(args.repeats):
            sels.append(ds._select(n_tok, t, chain))
        distinct.append(len({s.tobytes() for s in sels}))

        s0 = set(sels[0].tolist())
        nl = sum(1 for j in sels[0] if chain[j] == 2)
        lig_kept.append(nl)
        if nl == 0:
            no_lig += 1
        if not any(chain[j] == 0 for j in sels[0]):
            no_a += 1
        if not any(chain[j] == 1 for j in sels[0]):
            no_b += 1
        if len(pocket_all):
            pocket_frac.append(len(s0 & set(pocket_all.tolist())) / len(pocket_all))
        if inter_all:
            k = sum(1 for (u, v) in inter_all if u in s0 and v in s0)
            inter_kept.append(k / len(inter_all))
            if k == 0:
                no_inter += 1

    def pc(x, n):
        return f"{x}/{n} ({100 * x / max(n, 1):.1f}%)"

    print(f"\ncomplexes longer than crop {args.crop}: {long_n}")
    print(f"  lost the ligand            {pc(no_lig, long_n)}")
    print(f"  lost chain A               {pc(no_a, long_n)}")
    print(f"  lost chain B               {pc(no_b, long_n)}")
    print(f"  lost every inter contact   {pc(no_inter, long_n)}")
    if lig_kept:
        print(f"\n  ligand tokens kept      median {np.median(lig_kept):.0f}")
    if pocket_frac:
        print(f"  pocket residues kept    median {np.median(pocket_frac):.3f}"
              f"   min {np.min(pocket_frac):.3f}")
    if inter_kept:
        print(f"  inter-chain contacts kept  median {np.median(inter_kept):.3f}"
              f"   min {np.min(inter_kept):.3f}")
    if distinct:
        print(f"  distinct crops in {args.repeats} draws  "
              f"median {np.median(distinct):.0f}  "
              f"(1 would mean no augmentation)")


if __name__ == "__main__":
    main()

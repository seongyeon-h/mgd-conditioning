#!/usr/bin/env python
"""Do different glues on the SAME protein pair actually produce different arrangements?

This decides whether the 230 multi-ligand pairs in the selected set are useful
as contrastive examples. The concern: the training loss only asks for correct
coordinates, so a model can satisfy it by learning "this protein pair -> this
arrangement" and ignoring the ligand entirely. That shortcut generalises to
nothing, and it is exactly the failure we measured on MGBench (both proteins
known, new glue -> 76% total failure).

Multi-ligand pairs can only block the shortcut IF the arrangement really varies
with the ligand. If every analog gives the same pose, memorising the pair is
still a perfect solution and the contrast is illusory.

Measure, per pair, between every pair of its ground-truth structures:
  pair_rmsd  superpose on the larger chain, RMSD of the smaller chain.
             This is DockQ's L_rms applied between two NATIVE structures.
  fnat_xy    fraction of structure X's interface contacts also present in Y.

Small pair_rmsd + high fnat  => same arrangement  => no contrastive value.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_pilot import (DATA, coverage, kabsch,        # noqa: E402
                         load_native, map_to_query)

CONTACT = 8.0
MAX_ROWS_PER_PAIR = 6


def pair_id(r):
    seqs = sorted(e["protein"]["sequence"] for e in r["sequences"] if "protein" in e)
    return hashlib.sha1("|".join(seqs).encode()).hexdigest()[:10]


def smiles(r):
    s = [e["ligand"]["smiles"] for e in r["sequences"] if "ligand" in e]
    return s[0] if s else None


def best_chains(nat, queries):
    """Chain pair matching the two queries with the most CB-CB contacts.

    Enumerating copies matters: asymmetric units hold several copies of the
    assembly and greedy matching happily takes chain A from copy 1 and chain B
    from copy 2, which of course never touch.
    """
    cands = []
    for q in queries:
        c = [(coverage(d["seq"], q), n) for n, d in nat.items() if len(d["seq"]) >= 4]
        cands.append([n for cov, n in sorted(c, reverse=True) if cov > 0.6])
    best, score = None, -1
    for a in cands[0][:4]:
        for b in cands[1][:4]:
            if a == b:
                continue
            d = np.linalg.norm(nat[a]["rep"][:, None] - nat[b]["rep"][None], axis=-1)
            n = int((d < CONTACT).sum())
            if n > score:
                best, score = (a, b), n
    return best, score


def aligned(nat, ch, queries):
    """Per-query CB coords, indexed consistently across structures via the query."""
    out = []
    for qi in range(2):
        m = map_to_query(nat[ch[qi]]["seq"], queries[qi])
        items = sorted(m.items(), key=lambda t: t[1])       # order by query pos
        idx = np.array([i for i, _ in items])
        qpos = np.array([p for _, p in items])
        out.append((nat[ch[qi]]["rep"][idx], qpos))
    return out


def compare(A, B):
    """A, B are [(coords, qpos), (coords, qpos)] for the two chains."""
    arrs = []
    for qi in range(2):
        ca, pa = A[qi]; cb, pb = B[qi]
        common = np.intersect1d(pa, pb)
        if len(common) < 10:
            return None
        ia = np.searchsorted(pa, common); ib = np.searchsorted(pb, common)
        arrs.append((ca[ia], cb[ib]))
    (a0, b0), (a1, b1) = arrs
    # superpose on the larger chain, then measure the smaller one
    if len(a0) >= len(a1):
        rec_a, rec_b, lig_a, lig_b = a0, b0, a1, b1
    else:
        rec_a, rec_b, lig_a, lig_b = a1, b1, a0, b0
    R, pc, qc = kabsch(rec_b, rec_a)
    moved = (lig_b - pc) @ R.T + qc
    rmsd = float(np.sqrt(((moved - lig_a) ** 2).sum(1).mean()))

    da = np.linalg.norm(a0[:, None] - a1[None], axis=-1) < CONTACT
    db = np.linalg.norm(b0[:, None] - b1[None], axis=-1) < CONTACT
    inter = float((da & db).sum())
    fnat = inter / max(da.sum(), 1)
    return rmsd, fnat, int(da.sum())


def main():
    sel = [json.loads(l) for l in
           (DATA / "boltz_cache_input" / "selected.jsonl").open(encoding="utf-8")]
    g = defaultdict(list)
    for r in sel:
        g[pair_id(r)].append(r)
    multi = {k: v for k, v in g.items() if len({smiles(r) for r in v}) >= 2}
    print(f"multi-ligand pairs: {len(multi)}  "
          f"(rows {sum(len(v) for v in multi.values())})")

    results, skipped = [], 0
    for k, rows in multi.items():
        seen_lig, use = set(), []
        for r in rows:                       # one row per distinct ligand
            s = smiles(r)
            if s not in seen_lig:
                seen_lig.add(s); use.append(r)
            if len(use) >= MAX_ROWS_PER_PAIR:
                break
        queries = [e["protein"]["sequence"] for e in use[0]["sequences"]
                   if "protein" in e]
        if len(queries) < 2:
            skipped += 1; continue
        parsed = []
        for r in use:
            p = DATA / r["structure_path"]
            if not p.exists():
                continue
            try:
                nat, _ = load_native(p)
                ch, nc = best_chains(nat, queries)
                if ch is None or nc < 5:
                    continue
                parsed.append((r, aligned(nat, ch, queries)))
            except Exception:                                # noqa: BLE001
                continue
        if len(parsed) < 2:
            skipped += 1; continue
        for (ra, A), (rb, B) in combinations(parsed, 2):
            c = compare(A, B)
            if c:
                results.append({"pair": k, "a": ra["pdb_id"], "b": rb["pdb_id"],
                                "lig_a": ra.get("ligand_ccd"),
                                "lig_b": rb.get("ligand_ccd"),
                                "rmsd": c[0], "fnat": c[1], "n_contacts": c[2]})

    print(f"comparisons: {len(results)}   pairs skipped: {skipped}")
    if not results:
        return
    rm = np.array([r["rmsd"] for r in results])
    fn = np.array([r["fnat"] for r in results])
    print()
    print("=== how different are two GT structures of the same protein pair? ===")
    print(f"  chain-B RMSD after superposing chain A:")
    print(f"    median {np.median(rm):.2f} A   p25 {np.percentile(rm,25):.2f}   "
          f"p75 {np.percentile(rm,75):.2f}   max {rm.max():.1f}")
    print(f"  interface contact overlap (fnat between the two natives):")
    print(f"    median {np.median(fn):.3f}   p25 {np.percentile(fn,25):.3f}")
    print()
    print("=== interpretation buckets ===")
    for lo, hi, lab in [(0, 1, "< 1 A     identical pose - no contrastive value"),
                        (1, 3, "1-3 A     near-identical"),
                        (3, 8, "3-8 A     meaningfully shifted"),
                        (8, 1e9, "> 8 A     different arrangement")]:
        n = int(((rm >= lo) & (rm < hi)).sum())
        print(f"  {lab:<48} {n:>5}  ({100*n/len(rm):>5.1f}%)")
    print()
    byp = defaultdict(list)
    for r in results:
        byp[r["pair"]].append(r["rmsd"])
    varied = sum(1 for v in byp.values() if np.median(v) >= 3)
    print(f"pairs whose median shift >= 3 A: {varied}/{len(byp)}")
    out = DATA / "contrastive_check.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"-> {out}")
    print()
    print("largest shifts:")
    for r in sorted(results, key=lambda x: -x["rmsd"])[:6]:
        print(f"  {r['a']}({r['lig_a']}) vs {r['b']}({r['lig_b']}): "
              f"{r['rmsd']:.1f} A, fnat {r['fnat']:.2f}")


if __name__ == "__main__":
    main()

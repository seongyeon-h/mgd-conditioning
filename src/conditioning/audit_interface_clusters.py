#!/usr/bin/env python
"""Interface-similarity leakage audit — does an MGBench/dev interface also appear
in the training set?

Our existing integrity check compares PDB id, EXACT protein-pair sequence, and
ligand CCD. That is string identity, and it cannot see the case that actually
worries us: the same biological interface arriving under a different construct
length, a different species ortholog, or a homolog. MGD makes this acute because
the E3 side is a small family — CRBN, VHL, 14-3-3, TRIM21 — so "different PDB,
different sequence, same interface" is the normal case, not an edge case.

Method, following the PINDER strategy that the Human Bindome adapted:

  1. interface residues are defined per chain from the deposited structure
     (CB within 8 A of the partner chain), in QUERY sequence coordinates so they
     line up with the manifest
  2. two chains get an edge when a sequence alignment (a) reaches the identity
     threshold and (b) SPANS AT LEAST 50% of one side's interface residue set —
     the interface filter, without which a long protein sharing an unrelated
     domain would link
  3. chains are clustered by connected components; a complex is labelled by its
     PAIRED cluster {C_a, C_b}
  4. an eval complex "shares an interface with training" when its paired cluster
     also occurs in the training set

LIMITATION, stated up front: PINDER builds TWO graphs — this sequence one and a
Foldseek STRUCTURAL one. Foldseek has no Windows build, so only the sequence
graph is computed here. What that misses is interfaces that are structurally
analogous between sequence-divergent proteins. For MGD leakage that is the less
likely route (the concern is CRBN-vs-CRBN, not CRBN-vs-something-that-folds-like-CRBN),
but the audit is therefore a LOWER BOUND on interface sharing.

Nothing is deleted. The output is a label per eval complex, for stratifying the
benchmark rather than pruning the training set.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

CONTACT = 8.0
KMER = 5


def load_rows(p):
    return [json.loads(l) for l in Path(p).open(encoding="utf-8")]


def interface_sets(row, target_dir: Path):
    """Interface residue indices per chain, in query-sequence coordinates."""
    f = target_dir / f"{row['complex_id']}.npz"
    if not f.exists():
        return None
    d = np.load(f)
    xyz, mask = d["token_xyz"], d["token_mask"]
    q = [e["protein"]["sequence"] for e in row["sequences"] if "protein" in e]
    if len(q) < 2:
        return None
    la, lb = len(q[0]), len(q[1])
    if la + lb > len(mask):
        return None
    ia = np.arange(la)[mask[:la]]
    ib = np.arange(lb)[mask[la:la + lb]]
    if len(ia) == 0 or len(ib) == 0:
        return None
    d2 = np.linalg.norm(xyz[ia][:, None] - xyz[la + ib][None], axis=-1)
    ca, cb = np.where((d2 < CONTACT).any(1))[0], np.where((d2 < CONTACT).any(0))[0]
    return (q[0], set(ia[ca].tolist())), (q[1], set(ib[cb].tolist()))


def kmers(s):
    return {s[i:i + KMER] for i in range(len(s) - KMER + 1)}


def identity_and_span(a, b, iface_a, iface_b):
    """Return (identity over the aligned region, span of a's interface,
    span of b's interface). Spans are the fraction of each interface residue set
    that the alignment actually covers."""
    sm = SequenceMatcher(None, a, b, autojunk=False)
    blocks = sm.get_matching_blocks()
    matched = sum(n for _, _, n in blocks)
    if matched == 0:
        return 0.0, 0.0, 0.0
    ident = matched / min(len(a), len(b))
    cov_a = {i + k for i, _, n in blocks for k in range(n)}
    cov_b = {j + k for _, j, n in blocks for k in range(n)}
    span_a = len(iface_a & cov_a) / max(len(iface_a), 1)
    span_b = len(iface_b & cov_b) / max(len(iface_b), 1)
    return ident, span_a, span_b


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--held-jsonl", required=True,
                    help="cache_list.jsonl — source of dev / mgbench88")
    ap.add_argument("--target-dir", type=Path, required=True)
    ap.add_argument("--identity", type=float, nargs="+",
                    default=[0.95, 0.90, 0.70, 0.50])
    ap.add_argument("--span", type=float, default=0.50)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    train = load_rows(args.train_jsonl)
    allr = load_rows(args.held_jsonl)
    groups = {"train": train,
              "mgbench88": [r for r in allr if r.get("role") == "mgbench88"],
              "dev": [r for r in allr if r.get("role") == "dev"]}

    # --- gather chains with their interface sets -------------------------
    chain_id, chains, ifaces = {}, [], []
    complexes = []          # (group, complex_id, cidx_a, cidx_b)
    skipped = Counter()
    for g, rs in groups.items():
        for r in rs:
            got = interface_sets(r, args.target_dir)
            if got is None:
                skipped[g] += 1
                continue
            ids = []
            for seq, iface in got:
                key = seq
                if key not in chain_id:
                    chain_id[key] = len(chains)
                    chains.append(seq)
                    ifaces.append(set())
                ifaces[chain_id[key]] |= iface
                ids.append(chain_id[key])
            complexes.append((g, r["complex_id"], ids[0], ids[1]))

    print(f"complexes: " + "  ".join(
        f"{g} {sum(1 for c in complexes if c[0] == g)}" for g in groups))
    if skipped:
        print(f"  skipped (no target / layout): {dict(skipped)}")
    print(f"unique chains: {len(chains)}   "
          f"median interface size: {np.median([len(s) for s in ifaces]):.0f}\n")

    # --- candidate pairs by k-mer containment ----------------------------
    idx = defaultdict(list)
    ksets = [kmers(s) for s in chains]
    for i, ks in enumerate(ksets):
        for k in ks:
            idx[k].append(i)
    cand = set()
    for k, lst in idx.items():
        if len(lst) > 200:                     # ubiquitous k-mer, uninformative
            continue
        for a in range(len(lst)):
            for b in range(a + 1, len(lst)):
                cand.add((lst[a], lst[b]))
    print(f"candidate chain pairs after k-mer prefilter: {len(cand)}")

    scored = []
    for i, j in cand:
        if not ksets[i] or not ksets[j]:
            continue
        cont = len(ksets[i] & ksets[j]) / min(len(ksets[i]), len(ksets[j]))
        if cont < 0.15:
            continue
        ident, sa, sb = identity_and_span(chains[i], chains[j],
                                          ifaces[i], ifaces[j])
        if max(sa, sb) >= args.span:
            scored.append((i, j, ident))
    print(f"pairs passing the {args.span:.0%} interface-span filter: {len(scored)}\n")

    # --- cluster at several identity thresholds --------------------------
    report = {}
    for thr in sorted(args.identity, reverse=True):
        dsu = DSU(len(chains))
        for i, j, ident in scored:
            if ident >= thr:
                dsu.union(i, j)
        pc = {}
        for g, cid, a, b in complexes:
            key = tuple(sorted((dsu.find(a), dsu.find(b))))
            pc[(g, cid)] = key
        train_pairs = {v for (g, _), v in pc.items() if g == "train"}
        train_chain = {dsu.find(a) for g, _, a, b in complexes if g == "train"} | \
                      {dsu.find(b) for g, _, a, b in complexes if g == "train"}

        line = {}
        for g in ("mgbench88", "dev"):
            ev = [(cid, v) for (gg, cid), v in pc.items() if gg == g]
            both = [cid for cid, v in ev if v in train_pairs]
            one = [cid for cid, v in ev
                   if v not in train_pairs and (v[0] in train_chain or v[1] in train_chain)]
            line[g] = (len(ev), both, one)
        report[thr] = line
        n_cl = len({dsu.find(i) for i in range(len(chains))})
        print(f"identity >= {thr:.0%}   chain clusters {n_cl}")
        for g, (n, both, one) in line.items():
            print(f"    {g:<10} {len(both):>3}/{n} 계면쌍 공유"
                  f"   {len(one):>3}/{n} 한쪽 체인만 공유")

    if args.out:
        thr = max(args.identity)
        out = {"threshold": thr, "span": args.span,
               "shared": {g: report[thr][g][1] for g in ("mgbench88", "dev")},
               "one_chain": {g: report[thr][g][2] for g in ("mgbench88", "dev")}}
        args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()

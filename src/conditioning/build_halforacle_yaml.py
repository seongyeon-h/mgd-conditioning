#!/usr/bin/env python
"""The decisive ablation for why Predicted-Pocket Self-Conditioning came out null.

WHAT WE KNOW
  oracle, GT pockets on both chains   PPI 22/47, ligand 23.1 -> 2.5 A
  PPSC, predicted pockets both chains PPI  1/49, no effect
and the reason is now measured: the frozen head's pocket knowledge is **entirely
one-sided**. Top-3 precision per chain over the 49 failures:

    chain A   median 0.000   (exactly 0.0 on 35 of 49; on ALL 20 of 8BU*)
    chain B   median 1.000   (exactly 1.0 on 46 of 49; on ALL 20 of 8BU*)

The glue's tight-binding side is known perfectly and the other side not at all.
The bridge needs both, so it cannot be built from `z` alone.

WHAT THIS SCRIPT TESTS
  gtA_predB   GT pockets on chain A + the head's own prediction on chain B
              -> "is the weak side the ONLY thing missing?"  If this recovers the
                 oracle, the whole method reduces to a well-posed subproblem:
                 find the weak-side pocket.
  predA_gtB   the mirror: the head's (wrong) chain A + GT chain B
              -> "does a wrong weak side actively poison the constraint?"
                 Predicted yes, and it separates 'missing' from 'harmful'.

Both arms keep everything else identical to the oracle run: same 49 complexes,
same `pocket` form, same 6 A max_distance, templates OFF, 200 steps, 1 sample.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

MIN_DIST, MAX_DIST, NUM_BINS = 2.0, 22.0, 64
CONTACT = 8.0


def load_head(ckpt: Path):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    W = [v for k, v in sd.items()
         if k.endswith("distogram_module.distogram.weight")][0].float().numpy()
    b = [v for k, v in sd.items()
         if k.endswith("distogram_module.distogram.bias")]
    B = b[0].float().numpy() if b else np.zeros(W.shape[0], np.float32)
    bd = torch.linspace(MIN_DIST, MAX_DIST, NUM_BINS - 1)
    h = bd[1] - bd[0]
    cen = torch.cat([bd[:1] - h / 2, (bd[:-1] + bd[1:]) / 2, bd[-1:] + h / 2])
    return W, B, cen.numpy()


def load_z(p: Path):
    d = np.load(p)
    dt = str(d["_dtype"][0]) if "_dtype" in d else "bf16"
    a = d["z"]
    t = torch.from_numpy(a).view(torch.bfloat16) if dt == "bf16" else torch.from_numpy(a)
    return t.float().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--target-dir", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--yaml-src", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prob", type=float, default=0.5)
    ap.add_argument("--pocket-cut", type=float, default=8.0)
    ap.add_argument("--max-per-chain", type=int, default=45)
    ap.add_argument("--min-per-chain", type=int, default=3)
    ap.add_argument("--fallback-topk", type=int, default=8)
    ap.add_argument("--max-distance", type=float, default=6.0)
    args = ap.parse_args()

    W, B, CEN = load_head(args.ckpt)
    rows = {r["complex_id"]: r for r in
            (json.loads(l) for l in args.rows.open(encoding="utf-8"))}
    ids = [l.strip() for l in args.ids.read_text(encoding="utf-8").split() if l.strip()]
    dirs = {k: args.out_dir / k for k in ("gtA_predB", "predA_gtB")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    stat, skip = [], []
    for cid in ids:
        r = rows.get(cid)
        src = args.yaml_src / (cid + ".yaml")
        zf = args.cache_dir / (cid + ".npz")
        tf = args.target_dir / (cid + ".npz")
        if r is None or not src.exists() or not zf.exists() or not tf.exists():
            skip.append((cid, "inputs missing"))
            continue
        prot = [e["protein"] for e in r["sequences"] if "protein" in e]
        lig = [e["ligand"] for e in r["sequences"] if "ligand" in e]
        if len(prot) != 2 or len(lig) != 1:
            skip.append((cid, "chains"))
            continue
        na, nb = len(prot[0]["sequence"]), len(prot[1]["sequence"])
        ca, cb, cl = prot[0]["id"], prot[1]["id"], lig[0]["id"]

        tg = np.load(tf)
        near = tg["lig_nearest"]
        ok = tg["token_mask"] & tg["is_protein"] & np.isfinite(near) \
            & (near < args.pocket_cut)
        gtA = sorted(int(i) + 1 for i in np.where(ok)[0] if i < na)
        gtB = sorted(int(i) - na + 1 for i in np.where(ok)[0] if na <= i < na + nb)

        z = load_z(zf)
        n = z.shape[0]
        if n < na + nb + 1:
            skip.append((cid, "z too small"))
            continue
        pi = np.arange(na + nb)
        lj = np.arange(na + nb, n)
        zs = z[np.ix_(pi, lj)] + z[np.ix_(lj, pi)].transpose(1, 0, 2)
        lo = zs @ W.T + B
        lo -= lo.max(-1, keepdims=True)
        pp = np.exp(lo)
        pp /= pp.sum(-1, keepdims=True)
        score = pp[..., CEN < CONTACT].sum(-1).max(-1)

        def pred(lo_, hi_):
            s = score[lo_:hi_]
            idx = np.where(s > args.prob)[0]
            if len(idx) < args.min_per_chain:
                idx = np.argsort(-s)[:args.fallback_topk]
            elif len(idx) > args.max_per_chain:
                idx = idx[np.argsort(-s[idx])[:args.max_per_chain]]
            return sorted(int(i) + 1 for i in idx)

        prA, prB = pred(0, na), pred(na, na + nb)
        if not gtA or not gtB or not prA or not prB:
            skip.append((cid, "empty pocket"))
            continue

        body = src.read_text(encoding="utf-8").rstrip("\n")
        for tag, (pa, pb) in (("gtA_predB", (gtA, prB)),
                              ("predA_gtB", (prA, gtB))):
            c = ", ".join(["[%s, %d]" % (ca, i) for i in pa]
                          + ["[%s, %d]" % (cb, j) for j in pb])
            (dirs[tag] / (cid + ".yaml")).write_text(
                body + ("\nconstraints:\n  - pocket:\n      binder: %s\n"
                        "      contacts: [%s]\n      max_distance: %g\n"
                        % (cl, c, args.max_distance)), encoding="utf-8")
        stat.append(dict(complex_id=cid, n_gtA=len(gtA), n_gtB=len(gtB),
                         n_predA=len(prA), n_predB=len(prB)))

    (args.out_dir / "halforacle_stats.jsonl").write_text(
        "".join(json.dumps(s) + "\n" for s in stat), encoding="utf-8")
    print("built %d complexes x 2 arms" % len(stat))
    for k, d in dirs.items():
        print("  %-10s %d yaml" % (k, len(list(d.glob("*.yaml")))))
    if stat:
        import statistics as st
        print("  pocket sizes: GT A %d / pred A %d   GT B %d / pred B %d (medians)"
              % (st.median(s["n_gtA"] for s in stat),
                 st.median(s["n_predA"] for s in stat),
                 st.median(s["n_gtB"] for s in stat),
                 st.median(s["n_predB"] for s in stat)))
    if skip:
        from collections import Counter
        print("  skipped: " + ", ".join("%s x%d" % kv for kv in
                                        Counter(w for _, w in skip).most_common()))


if __name__ == "__main__":
    main()

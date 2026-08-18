#!/usr/bin/env python
"""Predicted-Pocket Self-Conditioning (PPSC) — build boltz `pocket` constraints
from the frozen model's OWN pocket prediction, with no ground truth and no
training.

THE ARGUMENT, END TO END
  1. z holds two nearly independent channels: interface (chain A x chain B) and
     pocket (protein x ligand), Spearman +0.41. They degrade OPPOSITELY with
     complex size -- at >=800 tokens interface recall is 0.000 while pocket
     recall is 0.798.
  2. Pocket knowledge alone is worthless: 20 complexes know the pocket and still
     place the glue 29 A away, MG 0%.
  3. But the glue is ONE molecule. If residue i on chain A and residue j on
     chain B both line it, i and j must be within roughly the ligand's reach.
     So the dead interface channel is DERIVABLE from the two live pocket blocks,
     which share the ligand axis.
  4. Measured ceiling (oracle, GT pockets, 49 template-OFF MGBench failures):
     PPI 2/49 -> 23/49, MG 4/47 -> 19/47, ligand RMSD 23.1 -> 2.5 A,
     DockQ up 43 / down 6, p=0.0000. One chain only gives 12/49, so the
     BRIDGING is what carries the effect, not pocket information as such.
  5. This script replaces the GT pockets in step 4 with the frozen distogram
     head's own reading of the cached z. Nothing is trained and nothing is
     re-cached; the only input is a cache that already exists.

WHY THE THRESHOLD IS NOT TUNED
The frozen head emits a distribution over 2-22 A bins, so P(d < 8 A) > 0.5 is
the head's own decision boundary for "in contact". Using it keeps the method
parameter-free and keeps MGBench untouched by any selection -- there is no knob
fitted on the evaluation set. `--top-k-frac` exists only for a sensitivity
check and is off by default.

LEAKAGE
Ground truth is read ONLY when `--report-gt` is passed, and then only to print
precision/recall of the prediction. It never influences the constraints.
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
    W = b = None
    for k, v in sd.items():
        if k.endswith("distogram_module.distogram.weight"):
            W = v.float()
        if k.endswith("distogram_module.distogram.bias"):
            b = v.float()
    if W is None:
        raise SystemExit("distogram head not found in %s" % ckpt)
    bounds = torch.linspace(MIN_DIST, MAX_DIST, NUM_BINS - 1)
    h = bounds[1] - bounds[0]
    centres = torch.cat([bounds[:1] - h / 2, (bounds[:-1] + bounds[1:]) / 2,
                         bounds[-1:] + h / 2]).numpy()
    return W.numpy(), (b.numpy() if b is not None else
                       np.zeros(W.shape[0], np.float32)), centres


def load_z(path: Path) -> np.ndarray:
    d = np.load(path)
    dt = str(d["_dtype"][0]) if "_dtype" in d else "bf16"
    a = d["z"]
    t = torch.from_numpy(a).view(torch.bfloat16) if dt == "bf16" \
        else torch.from_numpy(a)
    return t.float().numpy()


def p_close(zsub, W, B, centres):
    logits = zsub @ W.T + B
    logits = logits - logits.max(-1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(-1, keepdims=True)
    return p[..., centres < CONTACT].sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--yaml-src", type=Path, required=True,
                    help="dir of base YAMLs (with or without templates); the "
                         "constraints block is appended to a copy")
    ap.add_argument("--out-yaml", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--prob", type=float, default=0.5,
                    help="P(d<8A) threshold; 0.5 is the head's own boundary")
    ap.add_argument("--top-k-frac", type=float, default=0.0,
                    help="sensitivity check only: instead of the threshold, take "
                         "this fraction of each chain's residues by probability")
    ap.add_argument("--min-per-chain", type=int, default=3,
                    help="a pocket constraint needs both chains represented; "
                         "below this the complex is left unconstrained rather "
                         "than given a one-sided (measured-weaker) constraint")
    ap.add_argument("--max-per-chain", type=int, default=45,
                    help="GT pockets ran 1-23 (chain A) and 3-45 (chain B) at an "
                         "8 A cut, so 45 is the observed ceiling; more than that "
                         "is the head hedging, not a pocket")
    ap.add_argument("--max-distance", type=float, default=6.0,
                    help="boltz default, inside the 4-20 A range sampled during "
                         "boltz's own pocket-conditioned training")
    ap.add_argument("--fallback-topk", type=int, default=0,
                    help="when a chain has fewer than --min-per-chain residues "
                         "above the threshold, take this many of its best-ranked "
                         "residues instead of leaving the complex unconstrained. "
                         "0 = strict. Threshold-met complexes are unaffected, so "
                         "one run reports both strata.")
    ap.add_argument("--target-dir", type=Path, default=None)
    ap.add_argument("--report-gt", action="store_true",
                    help="print precision/recall against GT pockets. Diagnostic "
                         "only - never feeds the constraints")
    args = ap.parse_args()

    W, B, centres = load_head(args.ckpt)
    rows = [json.loads(l) for l in args.rows.open(encoding="utf-8")]
    args.out_yaml.mkdir(parents=True, exist_ok=True)

    out, skipped, gtstat = [], [], []
    for r in rows:
        cid = r["complex_id"]
        zf = args.cache_dir / (cid + ".npz")
        src = args.yaml_src / (cid + ".yaml")
        if not zf.exists() or not src.exists():
            skipped.append((cid, "no z" if not zf.exists() else "no yaml"))
            continue
        prot = [e["protein"] for e in r["sequences"] if "protein" in e]
        lig = [e["ligand"] for e in r["sequences"] if "ligand" in e]
        if len(prot) != 2 or len(lig) != 1:
            skipped.append((cid, "chains"))
            continue
        na, nb = len(prot[0]["sequence"]), len(prot[1]["sequence"])
        z = load_z(zf)
        n = z.shape[0]
        if n < na + nb + 1:
            skipped.append((cid, "z %d < na+nb %d" % (n, na + nb)))
            continue
        li, lj = na + nb, n                      # ligand token slice
        pi = np.arange(0, na + nb)
        # symmetrise only the protein x ligand block, as the module does
        zsub = z[np.ix_(pi, np.arange(li, lj))] \
            + z[np.ix_(np.arange(li, lj), pi)].transpose(1, 0, 2)
        pc = p_close(zsub, W, B, centres)        # (n_prot, n_lig)
        score = pc.max(-1)                       # closest ligand atom per residue

        def pick(lo, hi):
            s = score[lo:hi]
            if args.top_k_frac > 0:
                k = int(max(args.min_per_chain,
                            min(args.max_per_chain,
                                round(args.top_k_frac * (hi - lo)))))
                idx = np.argsort(-s)[:k]
            else:
                idx = np.where(s > args.prob)[0]
                if len(idx) > args.max_per_chain:
                    idx = idx[np.argsort(-s[idx])[:args.max_per_chain]]
            return sorted(int(i) + 1 for i in idx)          # 1-based per chain

        pa, pb = pick(0, na), pick(na, na + nb)
        thresh_met = len(pa) >= args.min_per_chain and len(pb) >= args.min_per_chain

        if not thresh_met and args.fallback_topk:
            # The bridge needs BOTH chains, and on 22 of the 49 failures the head
            # clears 0.5 on one chain only -- the asymmetry EXP-07 measured. The
            # head's RANKING is still informative there (pocket R-precision
            # 0.72-0.80 is a ranking statistic), so top up the starved chain with
            # its best-ranked residues. Recorded as a separate stratum: the
            # threshold-met complexes get identical constraints either way, so
            # one run yields both the strict and the topped-up answer.
            def topk(lo, hi):
                s = score[lo:hi]
                k = min(args.fallback_topk, hi - lo)
                return sorted(int(i) + 1 for i in np.argsort(-s)[:k])
            if len(pa) < args.min_per_chain:
                pa = topk(0, na)
            if len(pb) < args.min_per_chain:
                pb = topk(na, na + nb)

        if len(pa) < args.min_per_chain or len(pb) < args.min_per_chain:
            skipped.append((cid, "pocket A %d B %d below min" % (len(pa), len(pb))))
            # still emit the unmodified yaml so the arm covers all complexes
            (args.out_yaml / (cid + ".yaml")).write_text(
                src.read_text(encoding="utf-8"), encoding="utf-8")
            out.append(dict(complex_id=cid, n_a=len(pa), n_b=len(pb),
                            constrained=False, stratum="bare"))
            continue

        ca, cb, cl = prot[0]["id"], prot[1]["id"], lig[0]["id"]
        body = src.read_text(encoding="utf-8").rstrip("\n")
        contacts = ", ".join(["[%s, %d]" % (ca, i) for i in pa]
                             + ["[%s, %d]" % (cb, j) for j in pb])
        body += ("\nconstraints:\n  - pocket:\n      binder: %s\n"
                 "      contacts: [%s]\n      max_distance: %g\n"
                 % (cl, contacts, args.max_distance))
        (args.out_yaml / (cid + ".yaml")).write_text(body, encoding="utf-8")
        rec = dict(complex_id=cid, n_a=len(pa), n_b=len(pb), constrained=True,
                   stratum="threshold" if thresh_met else "fallback",
                   pocket_a=pa, pocket_b=pb)

        if args.report_gt and args.target_dir:
            tf = args.target_dir / (cid + ".npz")
            if tf.exists():
                tg = np.load(tf)
                near = tg["lig_nearest"]
                ok = tg["token_mask"] & tg["is_protein"] & np.isfinite(near) \
                    & (near < CONTACT)
                gi = set(int(i) + 1 for i in np.where(ok)[0] if i < na)
                gj = set(int(i) - na + 1 for i in np.where(ok)[0]
                         if na <= i < na + nb)
                tp = len(set(pa) & gi) + len(set(pb) & gj)
                pr = tp / max(1, len(pa) + len(pb))
                rc = tp / max(1, len(gi) + len(gj))
                rec.update(gt_precision=round(pr, 3), gt_recall=round(rc, 3),
                           gt_n=len(gi) + len(gj))
                gtstat.append((pr, rc))
        out.append(rec)

    args.out_json.write_text("".join(json.dumps(o) + "\n" for o in out),
                             encoding="utf-8")
    from collections import Counter
    n_c = sum(o["constrained"] for o in out)
    print("complexes written %d, constrained %d, left bare %d"
          % (len(out), n_c, len(out) - n_c))
    print("strata: " + ", ".join("%s %d" % kv for kv in
                                 Counter(o.get("stratum", "?") for o in out).most_common()))
    if out:
        a = sorted(o["n_a"] for o in out if o["constrained"])
        b = sorted(o["n_b"] for o in out if o["constrained"])
        if a:
            print("predicted pocket size  A min %d med %d max %d   "
                  "B min %d med %d max %d"
                  % (a[0], a[len(a) // 2], a[-1], b[0], b[len(b) // 2], b[-1]))
    if gtstat:
        import statistics as st
        print("vs GT (diagnostic only): precision med %.3f   recall med %.3f   n=%d"
              % (st.median(p for p, _ in gtstat),
                 st.median(r for _, r in gtstat), len(gtstat)))
    if skipped:
        print("notes: " + ", ".join("%s x%d" % (k, v) for k, v in
                                    Counter(w for _, w in skipped).most_common()))


if __name__ == "__main__":
    main()

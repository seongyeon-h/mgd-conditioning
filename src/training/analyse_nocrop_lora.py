#!/usr/bin/env python
"""EXP-13 analysis: did matching the crop rescue the diffusion signal, and does LoRA help?

Three runs share every setting except the LoRA flags, so `nocrop_a` is the control:

    nocrop_a   uncropped, w_diffusion 22.5, no LoRA
    lora_r8    + plain LoRA rank 8
    lora_sig   + sigma-conditioned LoRA rank 8

Two comparisons come out of that:

  13a   nocrop_a  vs  diff_a (crop 384, EXP-11)     -> does crop matter
  13b   lora_*    vs  nocrop_a                      -> does LoRA add anything

13a cannot be a paired per-complex test because the two runs validate on the same
dev set but at different crops, so the per-complex losses are not commensurable.
It is read as a curve comparison and, decisively, from gate C.

13b IS paired at matched steps: the runs share seed, data order and schedule, so
the same validation step is the same data in the same order.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
from math import comb

import numpy as np


def latest_version(run: str, root: str = "runs") -> str | None:
    vs = glob.glob(os.path.join(root, run, "version_*"))
    if not vs:
        return None
    return max(vs, key=lambda d: int(re.search(r"version_(\d+)", d).group(1)))


def curve(run: str, key: str, root: str = "runs"):
    v = latest_version(run, root)
    if not v or not os.path.exists(os.path.join(v, "metrics.csv")):
        return []
    rows = list(csv.DictReader(open(os.path.join(v, "metrics.csv"))))
    return [(int(r["step"]), float(r[key])) for r in rows
            if r.get(key) not in ("", None)]


def sign_test(a: np.ndarray, b: np.ndarray, tol=1e-9):
    d = a - b
    w = int((d > tol).sum()); l = int((d < -tol).sum()); n = w + l
    if n == 0:
        return w, l, float("nan")
    p = min(1.0, 2 * sum(comb(n, k) for k in range(0, min(w, l) + 1)) / 2 ** n)
    return w, l, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs")
    ap.add_argument("--ctl", default="nocrop_a")
    ap.add_argument("--conds", default="lora_r8,lora_sig")
    ap.add_argument("--ref", default="diff_a",
                    help="the crop-384 run 13a is compared against")
    args = ap.parse_args()

    conds = [c for c in args.conds.split(",") if c]

    # ---------- 13a: crop --------------------------------------------------
    print("=" * 74)
    print("13a  crop matched to inference  (nocrop_a, uncropped)  vs  "
          f"{args.ref} (crop 384)")
    print("=" * 74)
    for run in (args.ctl, args.ref):
        d = curve(run, "val/held_diffusion", args.root)
        r = curve(run, "val/held_contact_recall_inter_mean", args.root)
        if not d and not r:
            print(f"  {run:10s} no metrics"); continue
        bd = min(d, key=lambda t: t[1]) if d else (0, float("nan"))
        br = max(r, key=lambda t: t[1]) if r else (0, float("nan"))
        print(f"  {run:10s} {latest_version(run, args.root) or '-':<22}"
              f" diffusion min {bd[1]:.5f} @{bd[0]:<5d}"
              f" recall max {br[1]:.4f} @{br[0]:<5d} n_val {len(d or r)}")
    print("\n  NOTE the two runs validate at DIFFERENT crops, so the absolute "
          "losses are not\n  commensurable. Gate C is the arbiter; these numbers "
          "only say whether each run\n  learned at all.")

    # ---------- 13b: LoRA, paired at matched steps -------------------------
    print("\n" + "=" * 74)
    print("13b  LoRA  vs  no-LoRA control, paired at matched validation steps")
    print("=" * 74)
    base_d = dict(curve(args.ctl, "val/held_diffusion", args.root))
    base_r = dict(curve(args.ctl, "val/held_contact_recall_inter_mean", args.root))
    if not base_d:
        print("  control has no diffusion curve yet"); return
    print(f"  control {args.ctl}: {len(base_d)} validations, "
          f"steps {sorted(base_d)[:6]}{'...' if len(base_d) > 6 else ''}")
    for c in conds:
        cd = dict(curve(c, "val/held_diffusion", args.root))
        cr = dict(curve(c, "val/held_contact_recall_inter_mean", args.root))
        shared = sorted(set(cd) & set(base_d))
        if not shared:
            print(f"  {c:10s} no overlapping steps with the control yet")
            continue
        a = np.array([cd[s] for s in shared])
        b = np.array([base_d[s] for s in shared])
        w, l, p = sign_test(b, a)          # win = cond LOWER than control
        ar = np.array([cr[s] for s in shared if s in cr])
        br_ = np.array([base_r[s] for s in shared if s in cr])
        print(f"  {c:10s} steps {len(shared):2d}  "
              f"diffusion  cond {np.median(a):.5f}  ctl {np.median(b):.5f}  "
              f"delta {np.median(a - b):+.5f}  better/worse {w}/{l}  p={p:.3f}")
        if len(ar):
            print(f"  {'':10s}            recall     cond {np.median(ar):.4f}  "
                  f"ctl {np.median(br_):.4f}  delta {np.median(ar - br_):+.4f}")
        print(f"  {'':10s}            per-step delta: "
              + " ".join(f"{s}:{cd[s]-base_d[s]:+.4f}" for s in shared[:8]))

    # ---------- gate C, if scored ------------------------------------------
    scored = sorted(glob.glob("data/m0_on_*.jsonl"))
    tgt = [p for p in scored
           if any(k in p for k in [args.ctl] + conds)]
    if not tgt:
        print("\n(no gate C scores for these runs yet)")
        return
    print("\n" + "=" * 74)
    print("gate C  (model_0 only, so nothing is best-of-N inflated)")
    print("=" * 74)

    def load(p):
        out = {}
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("dockq") is not None:
                out[r["complex_id"]] = r
        return out

    froz = load("data/m0_off.jsonl") if os.path.exists("data/m0_off.jsonl") else None
    print(f"{'condition':<28}{'DockQ':>8}{'vsFrozen':>10}{'w/l':>8}{'p':>7}"
          f"{'med+':>7}{'succ':>8}{'fail':>8}{'MG%':>7}")
    for p in tgt:
        d = load(p)
        name = os.path.basename(p)[len("m0_on_"):-len(".jsonl")]
        lig = [d[k].get("lig_rmsd") for k in d if d[k].get("lig_rmsd") is not None]
        mg = 100 * np.mean([x < 2.0 for x in lig]) if lig else float("nan")
        med = np.median([d[k]["dockq"] for k in d])
        mplus = 100 * np.mean([d[k]["dockq"] >= 0.49 for k in d])
        if froz:
            ks = sorted(set(d) & set(froz))
            a = np.array([d[k]["dockq"] for k in ks])
            b = np.array([froz[k]["dockq"] for k in ks])
            w, l, pv = sign_test(a, b)
            s_ = b >= 0.49; f_ = b < 0.10
            print(f"{name:<28}{med:>8.4f}{np.median(a-b):>+10.4f}"
                  f"{f'{w}/{l}':>8}{pv:>7.3f}{mplus:>6.1f}%"
                  f"{(a-b)[s_].mean():>+8.4f}{(a-b)[f_].mean():>+8.4f}{mg:>6.1f}%")
        else:
            print(f"{name:<28}{med:>8.4f}{'-':>10}{'-':>8}{'-':>7}"
                  f"{mplus:>6.1f}%{'-':>8}{'-':>8}{mg:>6.1f}%")
    print("\n  succ = mean delta where the frozen model already scored >=0.49 "
          "(must not go negative)\n  fail = mean delta where it scored <0.10 "
          "(where the headroom is)")


if __name__ == "__main__":
    main()

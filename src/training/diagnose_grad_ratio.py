#!/usr/bin/env python
"""Choose `w_diffusion` by measuring gradients, not by copying a number.

Boltz's stock ratio is diffusion 4.0 : distogram 3e-2, i.e. 133:1. That is not
transferable here: their 4.0 also has to train the denoiser itself, ours is
frozen, and a loss weight is only meaningful relative to the loss's natural
scale in a given setup. The scale of the diffusion term on cropped complexes
with a frozen denoiser has never been measured.

What actually matters is how much each term moves the adapter, so this measures
exactly that — the norm of each loss's gradient with respect to the ADAPTER
parameters — with one forward and two separate backward passes per complex.

    g_disto = ||d L_disto / d theta_adapter||
    g_diff  = ||d L_diff  / d theta_adapter||

`w_diffusion = g_disto / g_diff` makes the two contribute equally. That is a
starting point, not an answer: the diffusion term is stochastic (fresh sigma and
noise every step) while the distogram term is deterministic, so equal norms do
not mean equal usefulness. Sweep around it.
"""
from __future__ import annotations

import os
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from boltz_feats import BoltzFeaturiser                          # noqa: E402
from mgd_module1 import CachedTrunkDataset, collate              # noqa: E402
from train_module1 import Module1                                # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--target-dir", type=Path, required=True)
    ap.add_argument("--jsonl", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--boltz-processed", type=Path, required=True)
    ap.add_argument("--mol-dir", type=Path,
                    default=Path(os.environ.get("BOLTZ_CACHE", "checkpoints")) / "mols")
    ap.add_argument("--groups", default="sweep_existing,mgd_core")
    ap.add_argument("--lig-classes", default="glue_like")
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--crop", type=int, default=384)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--multiplicity", type=int, default=16)
    ap.add_argument("--w-inter", type=float, default=4.0)
    ap.add_argument("--w-contact", type=float, default=8.0)
    args = ap.parse_args()

    feat = BoltzFeaturiser(args.boltz_processed, args.mol_dir)
    ds = CachedTrunkDataset(
        args.cache_dir, args.target_dir, args.jsonl,
        groups=tuple(args.groups.split(",")),
        lig_classes=tuple(args.lig_classes.split(",")),
        crop=args.crop or None, max_tokens=args.max_tokens, seed=0,
        featuriser=feat)
    print(f"rows available: {len(ds)}")

    model = Module1(ckpt=args.ckpt, blocks=args.blocks,
                    w_disto=1.0, w_pocket=0.0, w_diffusion=1.0,
                    w_inter=args.w_inter, w_contact=args.w_contact,
                    diffusion_multiplicity=args.multiplicity).cuda().train()
    params = [p for p in model.adapter.parameters() if p.requires_grad]

    rng = np.random.default_rng(0)
    idx = rng.choice(len(ds), size=min(args.n, len(ds)), replace=False)

    rows = []
    for k, i in enumerate(idx):
        batch = collate([ds[int(i)]])
        cid = batch["complex_id"]

        # One forward per loss, not one forward with retain_graph=True.
        # Holding two graphs at once needs roughly double the memory and OOM'd
        # twice at full size (77.8 GiB at multiplicity 1), which then wrongly
        # suggested that full-size TRAINING would not fit either - training does
        # a single backward and runs in 29 GiB. The distogram term does not
        # depend on the noise draw, and the diffusion term is measured on its own
        # draw, so separate forwards change nothing that matters here.
        def one(which):
            torch.manual_seed(1234 + int(i))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(1234 + int(i))
            model.zero_grad(set_to_none=True)
            _, parts, _ = model._losses(batch)
            if which not in parts:
                return None, None
            val = float(parts[which])
            parts[which].backward()
            g = float(torch.sqrt(sum((p.grad ** 2).sum() for p in params
                                     if p.grad is not None)))
            model.zero_grad(set_to_none=True)
            del parts
            torch.cuda.empty_cache()
            return val, g

        try:
            ld_, gd = one("disto")
            lf_, gf = one("diffusion")
        except Exception as e:                                  # noqa: BLE001
            print(f"  ! {cid}: {type(e).__name__}: {str(e)[:90]}")
            torch.cuda.empty_cache()
            continue
        if gd is None or gf is None:
            print(f"  ! {cid}: a term was missing")
            continue

        rows.append((cid, ld_, lf_, gd, gf))
        print(f"  [{k+1}/{len(idx)}] {cid:<22} "
              f"L_disto {ld_:6.3f}  L_diff {lf_:7.3f}  "
              f"|g_disto| {gd:9.3e}  |g_diff| {gf:9.3e}  "
              f"ratio {gd/max(gf,1e-30):7.2f}", flush=True)

    if not rows:
        raise SystemExit("no usable complexes")
    ld = np.array([r[1] for r in rows])
    lf = np.array([r[2] for r in rows])
    gd = np.array([r[3] for r in rows])
    gf = np.array([r[4] for r in rows])
    ratio = gd / np.maximum(gf, 1e-12)

    print(f"\ncomplexes measured: {len(rows)}")
    print(f"  L_disto   median {np.median(ld):.4f}   spread {ld.min():.3f}–{ld.max():.3f}")
    print(f"  L_diff    median {np.median(lf):.4f}   spread {lf.min():.3f}–{lf.max():.3f}")
    print(f"  |g_disto| median {np.median(gd):.4e}")
    print(f"  |g_diff|  median {np.median(gf):.4e}")
    print(f"\n  gradient ratio g_disto/g_diff: median {np.median(ratio):.3f}   "
          f"IQR {np.percentile(ratio,25):.3f}–{np.percentile(ratio,75):.3f}")
    eq = float(np.median(ratio))
    print(f"\n  w_diffusion for equal gradient contribution: {eq:.3f}")
    print(f"  suggested sweep (diffusion:distogram gradient share)")
    for mult, lab in ((1, "1:1"), (4, "4:1"), (10, "10:1")):
        print(f"    {lab:>5}   --w-diffusion {eq*mult:.3f}")
    print(f"\n  (Boltz stock 133:1 would be --w-diffusion {eq*133:.1f}, which "
          f"effectively turns the distogram term off)")


if __name__ == "__main__":
    main()

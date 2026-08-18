#!/usr/bin/env python
"""Where does the diffusion gradient get lost — inside the denoiser, or before it?

The adapter-parameter measurement said the distogram term pushes ~22x harder
(3.06e-2 vs 2.05e-3). Two different mechanisms explain that and they need
different fixes:

  attenuation      the signal is fine at z but decays climbing back through the
                   24 frozen DiffusionTransformer layers -> raising w_diffusion
                   is the right correction
  low sensitivity  the output genuinely barely depends on z (it enters as an
                   additive attention bias, and at high sigma noise dominates
                   while at low sigma the current coordinates do) -> raising the
                   weight only amplifies noise, and the answer is a different
                   axis entirely

Measuring the gradient AT `z_out` separates them. If |dL_diff/dz_out| is also
~20x smaller than |dL_disto/dz_out|, the loss itself is weakly coupled to z and
the decay is not the denoiser's depth. If the two are comparable at z_out but
diverge at the adapter parameters, the decay is inside the denoiser.

`_adapt` is monkeypatched rather than edited so the production module stays as it
runs in training.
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
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--crop", type=int, default=384)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()

    cap = {}
    orig = Module1._adapt

    def patched(self, batch):
        s, z = orig(self, batch)
        s.retain_grad()
        z.retain_grad()
        cap["s"], cap["z"] = s, z
        return s, z

    Module1._adapt = patched

    feat = BoltzFeaturiser(args.boltz_processed, args.mol_dir)
    ds = CachedTrunkDataset(
        args.cache_dir, args.target_dir, args.jsonl,
        groups=tuple(args.groups.split(",")), lig_classes=("glue_like",),
        crop=args.crop or None, max_tokens=args.max_tokens, seed=0,
        featuriser=feat)
    model = Module1(ckpt=args.ckpt, blocks=args.blocks,
                    w_disto=1.0, w_pocket=0.0, w_diffusion=1.0).cuda().train()
    params = [p for p in model.adapter.parameters() if p.requires_grad]
    print(f"rows available: {len(ds)}")

    rng = np.random.default_rng(0)
    idx = rng.choice(len(ds), size=min(args.n, len(ds)), replace=False)

    R = []
    for k, i in enumerate(idx):
        batch = collate([ds[int(i)]])
        cid = batch["complex_id"]
        try:
            _, parts, _ = model._losses(batch)
        except Exception as e:                                  # noqa: BLE001
            print(f"  ! {cid}: {type(e).__name__}: {e}")
            continue
        if "diffusion" not in parts:
            continue

        def measure(loss, retain):
            model.zero_grad(set_to_none=True)
            cap["z"].grad = None
            cap["s"].grad = None
            loss.backward(retain_graph=retain)
            gz = float(cap["z"].grad.norm()) if cap["z"].grad is not None else 0.0
            gs = float(cap["s"].grad.norm()) if cap["s"].grad is not None else 0.0
            gp = float(torch.sqrt(sum((p.grad ** 2).sum() for p in params
                                      if p.grad is not None)))
            return gz, gs, gp

        dz, dsz, dp = measure(parts["disto"], True)
        fz, fsz, fp = measure(parts["diffusion"], False)
        zn = float(cap["z"].norm())
        R.append((cid, dz, fz, dsz, fsz, dp, fp, zn))
        print(f"  [{k+1}/{len(idx)}] {cid:<22} "
              f"|dL/dz| disto {dz:9.3e} diff {fz:9.3e}  ratio {dz/max(fz,1e-30):7.2f}"
              f"   |dL/ds| disto {dsz:9.3e} diff {fsz:9.3e}", flush=True)
        del parts
        torch.cuda.empty_cache()

    if not R:
        raise SystemExit("nothing measured")
    dz = np.array([r[1] for r in R]); fz = np.array([r[2] for r in R])
    dsz = np.array([r[3] for r in R]); fsz = np.array([r[4] for r in R])
    dp = np.array([r[5] for r in R]); fp = np.array([r[6] for r in R])
    zn = np.array([r[7] for r in R])
    rz = dz / np.maximum(fz, 1e-30)
    rp = dp / np.maximum(fp, 1e-30)

    print(f"\ncomplexes: {len(R)}")
    print(f"{'':<26}{'disto':>12}{'diffusion':>12}{'ratio':>9}")
    print(f"{'|dL/dz_out|  median':<26}{np.median(dz):>12.3e}"
          f"{np.median(fz):>12.3e}{np.median(rz):>9.2f}")
    print(f"{'|dL/ds_out|  median':<26}{np.median(dsz):>12.3e}"
          f"{np.median(fsz):>12.3e}{np.median(dsz)/max(np.median(fsz),1e-30):>9.2f}")
    print(f"{'|dL/dtheta_adapter| med':<26}{np.median(dp):>12.3e}"
          f"{np.median(fp):>12.3e}{np.median(rp):>9.2f}")
    print(f"\n  |z_out| median {np.median(zn):.3e}   so relative sensitivity "
          f"|dL/dz|/|z|: disto {np.median(dz/zn):.3e}, diff {np.median(fz/zn):.3e}")

    print("\n  reading:")
    print(f"    ratio at z_out       {np.median(rz):7.2f}")
    print(f"    ratio at parameters  {np.median(rp):7.2f}")
    if np.median(rz) > 0.5 * np.median(rp):
        print("    -> the gap is ALREADY there at z_out, so it is not the "
              "denoiser's depth attenuating a healthy signal; the loss is "
              "weakly coupled to z. Raising w_diffusion rescales a genuinely "
              "small sensitivity.")
    else:
        print("    -> the signal is comparable at z_out and diverges by the "
              "time it reaches the parameters, i.e. attenuation happens on the "
              "way back. Reweighting is the right correction.")


if __name__ == "__main__":
    main()

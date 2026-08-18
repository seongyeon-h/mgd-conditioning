#!/usr/bin/env python
"""Is the diffusion loss flat because nothing was learned, or because the metric is blind?

EXP-11's monitored `val/held_diffusion` did not move: 0.2565 -> 0.2568 across every
validation of both w=22.5 and w=90, and the w=0 control scored 0.25653 post hoc.
Two very different things produce that:

  no signal    the adapter's correction to z genuinely does not change the
               denoiser's one-step reconstruction -> the diffusion axis is dead
               for a z-level intervention

  blind metric the EDM objective draws sigma at random, and at high sigma the
               target is nearly unpredictable. If most of 0.2565 is that
               irreducible floor, a real improvement confined to low sigma would
               be averaged away and invisible

These are separated by evaluating the SAME loss at FIXED sigma values instead of
marginalising over the noise distribution. `AtomDiffusion.noise_distribution` is
monkeypatched to return a constant, so nothing else in the loss path changes.

The noise draw itself is seeded identically for every condition and every complex,
so a difference between conditions at a given sigma is the model and nothing else.

Conditions
----------
  frozen      an untrained Module1. Its Pairformer output projections are
              zero-initialised, so it is the EXACT identity (EXP-09 verified
              |dz|max = 0.000e+00) and therefore the frozen backbone.
  <name>:<ckpt>  any trained adapter, loaded by --cond

Reading
-------
If the adapted conditions beat `frozen` at low sigma while the marginal loss was
flat, the monitor was blind and the axis is still open (with a sigma-weighted
objective). If they match `frozen` at every sigma, the flat curve was honest.
"""
from __future__ import annotations

import os
import argparse
import json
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
    ap.add_argument("--groups", default="eval")
    ap.add_argument("--roles", default="dev")
    ap.add_argument("--cond", action="append", default=[],
                    help="name=path/to/ckpt, repeatable. 'frozen' is always added")
    ap.add_argument("--sigmas", default="0.2,0.5,1.0,2.0,4.0,8.0,16.0,40.0,100.0")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--multiplicity", type=int, default=8)
    ap.add_argument("--crop", type=int, default=384)
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20260810)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    sigmas = [float(x) for x in args.sigmas.split(",")]
    feat = BoltzFeaturiser(args.boltz_processed, args.mol_dir)
    ds = CachedTrunkDataset(
        args.cache_dir, args.target_dir, args.jsonl,
        groups=tuple(args.groups.split(",")),
        lig_classes=None, roles=tuple(args.roles.split(",")),
        crop=args.crop or None, max_tokens=1024, seed=0, featuriser=feat)
    idx = np.random.default_rng(0).permutation(len(ds))[:args.n]
    print(f"dev complexes available {len(ds)}, using {len(idx)}")
    print(f"sigmas: {sigmas}")

    conds = [("frozen", None)]
    for c in args.cond:
        name, _, path = c.partition("=")
        conds.append((name, Path(path)))
    print("conditions: " + ", ".join(n for n, _ in conds))

    # one model, weights swapped per condition, so the graph and the featuriser
    # are identical everywhere
    model = Module1(ckpt=args.ckpt, blocks=args.blocks, w_disto=1.0,
                    w_pocket=0.0, w_diffusion=1.0,
                    diffusion_multiplicity=args.multiplicity).cuda().eval()
    model._ensure_denoiser()
    sm = model.structure_module
    base_state = {k: v.clone() for k, v in model.adapter.state_dict().items()}

    # ---- freeze sigma -------------------------------------------------------
    fixed = {"value": None}
    orig_nd = type(sm).noise_distribution

    def patched(self, batch_size):
        if fixed["value"] is None:
            return orig_nd(self, batch_size)
        return torch.full((batch_size,), fixed["value"],
                          device=next(self.parameters()).device)

    type(sm).noise_distribution = patched

    def load(path):
        if path is None:
            model.adapter.load_state_dict(base_state)
            return "identity"
        sd = torch.load(path, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        a = {k[len("adapter."):]: v for k, v in sd.items()
             if k.startswith("adapter.")}
        miss, unexp = model.adapter.load_state_dict(a, strict=False)
        if miss or unexp:
            raise SystemExit(f"{path}: state_dict mismatch {list(miss)[:3]}")
        return (f"g_z={float(model.adapter.g_z.mean()):.4f} "
                f"g_s={float(model.adapter.g_s.mean()):.4f}")

    rows = []
    for name, path in conds:
        info = load(path)
        print(f"\n=== {name}  ({info}) ===")
        for sg in sigmas:
            fixed["value"] = sg
            vals = []
            for i in idx:
                batch = collate([ds[int(i)]])
                # identical noise for every condition at this sigma
                torch.manual_seed(args.seed + int(i))
                torch.cuda.manual_seed_all(args.seed + int(i))
                try:
                    with torch.no_grad():
                        _, parts, _ = model._losses(batch)
                except Exception as e:                          # noqa: BLE001
                    print(f"    ! {batch['complex_id']}: {type(e).__name__}: {e}")
                    continue
                if "diffusion" in parts:
                    vals.append(float(parts["diffusion"]))
                del parts
            if not vals:
                continue
            v = np.array(vals)
            print(f"  sigma {sg:7.2f}   L_diff median {np.median(v):.5f}"
                  f"   mean {v.mean():.5f}   n={len(v)}", flush=True)
            rows.append(dict(cond=name, sigma=sg, median=float(np.median(v)),
                             mean=float(v.mean()), n=len(v),
                             values=[float(x) for x in v]))
    type(sm).noise_distribution = orig_nd

    # ---- paired comparison against frozen, per sigma ------------------------
    print("\n" + "=" * 70)
    base = {r["sigma"]: r for r in rows if r["cond"] == "frozen"}
    names = [n for n, _ in conds if n != "frozen"]
    print(f"{'sigma':>8}  {'frozen':>9}  " +
          "  ".join(f"{n:>16}" for n in names))
    for sg in sigmas:
        if sg not in base:
            continue
        b = np.array(base[sg]["values"])
        cells = []
        for n in names:
            r = next((x for x in rows if x["cond"] == n and x["sigma"] == sg),
                     None)
            if r is None:
                cells.append(f"{'-':>16}")
                continue
            a = np.array(r["values"])
            m = min(len(a), len(b))
            d = a[:m] - b[:m]
            win = int((d < 0).sum())
            cells.append(f"{np.median(d):+8.5f} {win:2d}/{m - win:<2d}")
        print(f"{sg:8.2f}  {np.median(b):9.5f}  " + "  ".join(cells))
    print("\n  (each cell: median paired difference vs frozen, then "
          "better/worse complex count. Negative = the adapter reduces the loss.)")

    if names and base:
        lo = [sg for sg in sigmas if sg <= 2.0 and sg in base]
        hi = [sg for sg in sigmas if sg >= 16.0 and sg in base]

        def band(n, band_sigmas):
            ds = []
            for sg in band_sigmas:
                r = next((x for x in rows if x["cond"] == n
                          and x["sigma"] == sg), None)
                if r is None:
                    continue
                a, b = np.array(r["values"]), np.array(base[sg]["values"])
                m = min(len(a), len(b))
                ds.extend((a[:m] - b[:m]).tolist())
            return float(np.median(ds)) if ds else float("nan")

        print("\n  reading:")
        for n in names:
            l, h = band(n, lo), band(n, hi)
            print(f"    {n:>16}  low sigma (<=2) {l:+.5f}   "
                  f"high sigma (>=16) {h:+.5f}")
        best = min((band(n, lo), n) for n in names)
        if best[0] < -0.002:
            print(f"\n    -> BLIND METRIC. {best[1]} reduces the loss at low "
                  f"sigma ({best[0]:+.5f}) even though the sigma-marginal "
                  f"monitor was flat. The diffusion axis is still open, but the "
                  f"objective must be sigma-weighted toward the informative band.")
        else:
            print(f"\n    -> HONEST FLAT CURVE. No condition improves the loss at "
                  f"any sigma (best low-sigma delta {best[0]:+.5f}). The "
                  f"z-level intervention does not change what the frozen "
                  f"denoiser reconstructs; reweighting cannot rescue it.")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()

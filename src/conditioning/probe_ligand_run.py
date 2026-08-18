#!/usr/bin/env python
"""Server side of the ligand-pocket probe: what does z say about glue placement?

For each protein token, take the head's predicted distance to the NEAREST ligand
token. Compare against the deposited structure's nearest-ligand-atom distance.
No atom correspondence is needed on either side.

Reported per complex and per chain, because the interesting failure mode is
asymmetric: the glue's first pocket is ordinary drug binding the backbone has
seen many times, while the second face is the interface the glue creates.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

MIN_DIST, MAX_DIST, NUM_BINS = 2.0, 22.0, 64
POCKET = 8.0


def load_z(path: Path):
    d = np.load(path)
    dt = str(d["_dtype"][0]) if "_dtype" in d else "bf16"
    a = d["z"]
    t = torch.from_numpy(a).view(torch.bfloat16) if dt == "bf16" \
        else torch.from_numpy(a)
    return t.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--probe", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    W = next(v.float() for k, v in sd.items()
             if k.endswith("distogram_module.distogram.weight"))
    b = next((v.float() for k, v in sd.items()
              if k.endswith("distogram_module.distogram.bias")), None)
    head = torch.nn.Linear(W.shape[1], W.shape[0], bias=b is not None)
    head.weight.data = W
    if b is not None:
        head.bias.data = b
    head = head.eval().to(args.device)

    bounds = torch.linspace(MIN_DIST, MAX_DIST, NUM_BINS - 1)
    centres = torch.cat([bounds[:1] - (bounds[1] - bounds[0]) / 2,
                         (bounds[:-1] + bounds[1:]) / 2,
                         bounds[-1:] + (bounds[1] - bounds[0]) / 2]).to(args.device)

    probe = json.loads(args.probe.read_text())
    res, missing = [], 0
    for k, rec in enumerate(probe):
        f = args.cache_dir / f"{rec['complex_id']}.npz"
        if not f.exists():
            missing += 1
            continue
        z = load_z(f)
        if z.shape[0] != rec["n_tokens"]:
            missing += 1
            continue
        z = z.to(args.device)
        ls, nl = rec["lig_start"], rec["n_lig_tokens"]
        lig_idx = torch.arange(ls, ls + nl, device=args.device)

        def nearest_lig(tokens):
            """Distance to the nearest ligand token, three ways.

            The expected value sum(p*centre) drifts high whenever the head is
            merely uncertain, which understates what z knows. The protein-protein
            probe used the argmax bin, so report both plus the probability mass
            under the contact cutoff, and keep the readouts consistent.
            """
            if not tokens:
                return {}
            t = torch.tensor(tokens, dtype=torch.long, device=args.device)
            zz = z[t][:, lig_idx] + z[lig_idx][:, t].transpose(0, 1)
            with torch.no_grad():
                p = torch.softmax(head(zz).float(), dim=-1)   # (n_tok, n_lig, B)
                exp_d = (p * centres).sum(-1)
                arg_d = centres[p.argmax(-1)]
                p_close = p[..., centres < POCKET].sum(-1)
            return {"exp": exp_d.min(1).values.cpu().numpy(),
                    "arg": arg_d.min(1).values.cpu().numpy(),
                    "pclose": p_close.max(1).values.cpu().numpy()}

        out = {"complex_id": rec["complex_id"], "role": rec["role"],
               "dockq": rec["dockq"], "fnat": rec["fnat"], "chains": {}}
        for cname, c in rec["chains"].items():
            pred = nearest_lig(c["pocket_tokens"])
            far = nearest_lig(c["far_tokens"])
            true = np.array(c["pocket_true_d"])
            out["chains"][cname] = {
                "n_pocket": len(true),
                "recall_arg": float((pred["arg"] < POCKET).mean()),
                "recall_exp": float((pred["exp"] < POCKET).mean()),
                "p_close_mean": float(pred["pclose"].mean()),
                "pocket_mae_exp": float(np.abs(pred["exp"] - true).mean()),
                "pocket_pred_median_arg": float(np.median(pred["arg"])),
                "pocket_true_median": float(np.median(true)),
                "far_false_close_arg": (float((far["arg"] < POCKET).mean())
                                        if far else None),
                "far_p_close_mean": float(far["pclose"].mean()) if far else None,
            }
        res.append(out)
        del z
        if (k + 1) % 40 == 0:
            print(f"  {k+1}/{len(probe)}", flush=True)

    with args.out.open("w", encoding="utf-8") as fh:
        for x in res:
            fh.write(json.dumps(x) + "\n")
    print(f"\ndone: {len(res)} complexes, {missing} missing -> {args.out}")


if __name__ == "__main__":
    main()

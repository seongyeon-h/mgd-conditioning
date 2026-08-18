#!/usr/bin/env python
"""Apply the FROZEN distogram head to the cached z and see what z already knows.

Settles the question left open by the axis comparison: when the denoiser fails,
is the pair representation wrong, or is it right and the denoiser ignores it?

The distogram head is a single `Linear(token_z, num_bins)` read straight off z
(`trunkv2.py:794`), so it is a direct decoder of z that never touches the
denoiser. Replicated exactly, including the symmetrisation the module does:

    z = z + z.transpose(1, 2)
    logits = Linear(z)                 # (N, N, 64)

Bins are 64 buckets over 2–22 A (`structure.yaml`), assigned by
`(d > boundaries).sum()`, so bin k covers roughly 2 + k*(20/63) A.

Reads `distogram_probe_input.json` (token-index pairs computed from ground truth
on the local machine) and only needs the npz cache here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

MIN_DIST, MAX_DIST, NUM_BINS = 2.0, 22.0, 64
CONTACT = 8.0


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
    ap.add_argument("--device", default="cpu",
                    help="cpu by default: the caching job owns the GPUs, and a "
                         "single Linear over a few thousand gathered pairs is "
                         "cheap enough that the GPU buys nothing")
    args = ap.parse_args()

    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    W = b = None
    for k, v in sd.items():
        if k.endswith("distogram_module.distogram.weight"):
            W = v.float()
        if k.endswith("distogram_module.distogram.bias"):
            b = v.float()
    if W is None:
        raise SystemExit("distogram head not found in checkpoint")
    print(f"distogram head: weight {tuple(W.shape)}, bias "
          f"{tuple(b.shape) if b is not None else None}")
    head = torch.nn.Linear(W.shape[1], W.shape[0], bias=b is not None)
    head.weight.data = W
    if b is not None:
        head.bias.data = b
    head = head.eval().to(args.device)

    # bin centres, so a distribution can be turned into an expected distance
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
            print(f"  ! {rec['complex_id']}: z has {z.shape[0]} tokens, "
                  f"expected {rec['n_tokens']} — skipping")
            missing += 1
            continue
        z = z.to(args.device)
        pairs = torch.tensor(rec["pairs"], dtype=torch.long,
                             device=args.device)
        i, j = pairs[:, 0], pairs[:, 1]
        with torch.no_grad():
            zz = z[i, j] + z[j, i]                    # the module's symmetrisation
            logits = head(zz)                          # (P, 64)
            p = torch.softmax(logits.float(), dim=-1)
            exp_d = (p * centres).sum(-1)
            p_close = p[:, centres < CONTACT].sum(-1)
            argmax_d = centres[p.argmax(-1)]
        kind = np.array(rec["is_contact"], dtype=bool)
        true_d = np.array(rec["true_dist"])
        exp_d = exp_d.cpu().numpy(); p_close = p_close.cpu().numpy()
        argmax_d = argmax_d.cpu().numpy()

        res.append({
            "complex_id": rec["complex_id"], "role": rec["role"],
            "dockq": rec["dockq"], "fnat": rec["fnat"], "lrms": rec["lrms"],
            "n_contact": int(kind.sum()), "n_far": int((~kind).sum()),
            # "does the head recover the native contacts?" — the distogram
            # analogue of fnat, computed without ever running the denoiser
            "head_contact_recall": float((argmax_d[kind] < CONTACT).mean()),
            "head_p_close_contact": float(p_close[kind].mean()),
            "head_exp_d_contact": float(np.median(exp_d[kind])),
            "true_d_contact": float(np.median(true_d[kind])),
            # control: pairs that really are far must NOT be called close
            "head_p_close_far": float(p_close[~kind].mean()) if (~kind).any() else None,
            "head_exp_d_far": float(np.median(exp_d[~kind])) if (~kind).any() else None,
            "mae_contact": float(np.abs(exp_d[kind] - true_d[kind]).mean()),
        })
        del z
        if (k + 1) % 40 == 0:
            print(f"  {k+1}/{len(probe)}", flush=True)

    with args.out.open("w", encoding="utf-8") as f:
        for x in res:
            f.write(json.dumps(x) + "\n")
    print(f"\ndone: {len(res)} complexes, {missing} missing -> {args.out}")


if __name__ == "__main__":
    main()

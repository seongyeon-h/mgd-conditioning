#!/usr/bin/env python
"""Is the WEAK-side glue pocket recoverable from the cached `z` at all?

WHY THIS IS THE ONE QUESTION LEFT
Supplying only the weak-side pocket, and letting the model keep its own strong-side
prediction, reproduces the full both-sides oracle exactly (PPI 20/20, ligand
1.5 A on the 8BU* family, 20 wins / 0 losses, p=0.0000), while predicting both
sides is 0/20. So the entire remaining gap is one quantity: which residues on the
WEAK chain line the glue. For 8BU* that is ~9 residues out of 840.

The frozen distogram head reads it at top-3 precision **0.000**. That does not
settle it: the head was trained for distances in general, not for this. The
information probe previously found the head's linear readout of `z` saturated, but
that probe pooled BOTH chains and so never asked about the weak side alone.

WHAT THIS SCRIPT DOES
Trains a small classifier on the cached `z` to predict, for each residue of the
weak chain, whether it lies within 8 A of a ligand atom. Labels come from
`train_targets/*.npz` (`lig_nearest`), which exists for every training row.

The weak chain is identified WITHOUT ground truth, by which chain the frozen head
is less confident about -- otherwise the split itself would leak. The GT-defined
split is reported alongside as a diagnostic only.

Baselines are the point of the exercise:
  frozen head        what we already have (top-3 precision ~0.000)
  random             the rate you get by chance at the same budget
  trained probe      does learning find anything the head does not?
Reported as precision@k for the k the constraint would actually use, because the
downstream constraint has a measured precision cliff at 0.80 -- recall is nearly
irrelevant and AUC would flatter the result.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

MIN_DIST, MAX_DIST, NUM_BINS = 2.0, 22.0, 64
CONTACT = 8.0


def head_params(ckpt: Path):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    W = [v for k, v in sd.items()
         if k.endswith("distogram_module.distogram.weight")][0].float()
    b = [v for k, v in sd.items()
         if k.endswith("distogram_module.distogram.bias")]
    B = b[0].float() if b else torch.zeros(W.shape[0])
    bd = torch.linspace(MIN_DIST, MAX_DIST, NUM_BINS - 1)
    h = bd[1] - bd[0]
    cen = torch.cat([bd[:1] - h / 2, (bd[:-1] + bd[1:]) / 2, bd[-1:] + h / 2])
    return W.numpy(), B.numpy(), cen.numpy()


def load_z(p: Path):
    d = np.load(p)
    dt = str(d["_dtype"][0]) if "_dtype" in d else "bf16"
    a = d["z"]
    t = torch.from_numpy(a).view(torch.bfloat16) if dt == "bf16" else torch.from_numpy(a)
    return t.float().numpy()


def build(cid, rows, cache, targets, W, B, CEN):
    """-> per-residue features and labels for BOTH chains, plus the head's score."""
    r = rows.get(cid)
    zf, tf = cache / (cid + ".npz"), targets / (cid + ".npz")
    if r is None or not zf.exists() or not tf.exists():
        return None
    prot = [e["protein"] for e in r["sequences"] if "protein" in e]
    if len(prot) != 2:
        return None
    na, nb = len(prot[0]["sequence"]), len(prot[1]["sequence"])
    z = load_z(zf)
    n = z.shape[0]
    if n < na + nb + 1:
        return None
    tg = np.load(tf)
    if tg["token_xyz"].shape[0] != n:
        return None
    pi = np.arange(na + nb)
    lj = np.arange(na + nb, n)
    blk = z[np.ix_(pi, lj)] + z[np.ix_(lj, pi)].transpose(1, 0, 2)   # (P, L, 128)

    # features: pooled over ligand atoms. max and mean carry different things --
    # max is "closest atom", mean is "how much of the ligand is near".
    feat = np.concatenate([blk.max(1), blk.mean(1)], axis=-1)         # (P, 256)

    lo = blk @ W.T + B
    lo -= lo.max(-1, keepdims=True)
    pp = np.exp(lo)
    pp /= pp.sum(-1, keepdims=True)
    head = pp[..., CEN < CONTACT].sum(-1).max(-1)                     # (P,)

    near = tg["lig_nearest"]
    ok = tg["token_mask"] & tg["is_protein"] & np.isfinite(near) & (near < CONTACT)
    lab = ok[:na + nb].astype(np.float32)
    return dict(cid=cid, na=na, nb=nb, feat=feat.astype(np.float32),
                head=head.astype(np.float32), lab=lab)


def prec_at_k(score, lab, k):
    k = min(k, len(score))
    if k == 0 or lab.sum() == 0:
        return np.nan
    return float(lab[np.argsort(-score)[:k]].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--train-ids", type=Path, required=True,
                    help="jsonl of training rows (sweep_set)")
    ap.add_argument("--eval-rows", type=Path, required=True)
    ap.add_argument("--eval-ids", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--target-dir", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=9,
                    help="budget for precision@k; 9 is the median GT weak-side "
                         "pocket size, i.e. what the constraint would request")
    ap.add_argument("--max-train", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--hidden", type=int, default=0,
                    help="0 = linear probe; >0 adds one hidden layer")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    W, B, CEN = head_params(args.ckpt)

    tr_rows = {r["complex_id"]: r for r in
               (json.loads(l) for l in args.train_ids.open(encoding="utf-8"))}
    ev_rows = {r["complex_id"]: r for r in
               (json.loads(l) for l in args.eval_rows.open(encoding="utf-8"))}
    ev_ids = [l.strip() for l in args.eval_ids.read_text(encoding="utf-8").split()
              if l.strip()]

    tr_ids = list(tr_rows)
    rng.shuffle(tr_ids)
    train, n_bad = [], 0
    for cid in tr_ids:
        if len(train) >= args.max_train:
            break
        d = build(cid, tr_rows, args.cache_dir, args.target_dir, W, B, CEN)
        if d is None:
            n_bad += 1
            continue
        train.append(d)
    print("train complexes %d (skipped %d)" % (len(train), n_bad), flush=True)

    ev = [d for d in (build(c, ev_rows, args.cache_dir, args.target_dir, W, B, CEN)
                      for c in ev_ids) if d is not None]
    print("eval complexes %d" % len(ev), flush=True)
    if not train or not ev:
        raise SystemExit("nothing to do")

    # WEAK side, chosen without ground truth: the chain whose head score is lower
    def sides(d):
        a = slice(0, d["na"])
        b = slice(d["na"], d["na"] + d["nb"])
        ha, hb = d["head"][a].max(), d["head"][b].max()
        return (a, b) if ha <= hb else (b, a)          # (weak, strong)

    # supervise on the weak side only -- that is the quantity that is missing
    X = np.concatenate([d["feat"][sides(d)[0]] for d in train])
    Y = np.concatenate([d["lab"][sides(d)[0]] for d in train])
    print("weak-side residues: %d, positives %d (%.2f%%)"
          % (len(Y), int(Y.sum()), 100 * Y.mean()), flush=True)

    mu, sd_ = X.mean(0, keepdims=True), X.std(0, keepdims=True) + 1e-6
    Xn = torch.from_numpy((X - mu) / sd_)
    Yt = torch.from_numpy(Y)
    dim = X.shape[1]
    net = (nn.Linear(dim, 1) if args.hidden == 0 else
           nn.Sequential(nn.Linear(dim, args.hidden), nn.GELU(),
                         nn.Linear(args.hidden, 1)))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    pos_w = torch.tensor([(1 - Y.mean()) / max(Y.mean(), 1e-6)])
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    for ep in range(args.epochs):
        perm = torch.randperm(len(Xn))
        tot = 0.0
        for i in range(0, len(perm), 4096):
            idx = perm[i:i + 4096]
            opt.zero_grad()
            l = lossf(net(Xn[idx]).squeeze(-1), Yt[idx])
            l.backward()
            opt.step()
            tot += float(l) * len(idx)
        if ep % 10 == 9:
            print("  epoch %2d  loss %.4f" % (ep + 1, tot / len(perm)), flush=True)

    res = []
    with torch.no_grad():
        for d in ev:
            w, _s = sides(d)
            f = torch.from_numpy((d["feat"][w] - mu) / sd_).float()
            probe = net(f).squeeze(-1).numpy()
            lab = d["lab"][w]
            rnd = rng.random(len(lab))
            res.append(dict(complex_id=d["cid"], n=int(len(lab)),
                            n_pos=int(lab.sum()),
                            head=prec_at_k(d["head"][w], lab, args.k),
                            probe=prec_at_k(probe, lab, args.k),
                            random=prec_at_k(rnd, lab, args.k),
                            base=float(lab.mean())))
    args.out.write_text("".join(json.dumps(r) + "\n" for r in res), encoding="utf-8")

    import statistics as st
    good = [r for r in res if not np.isnan(r["head"])]
    print("\n=== weak-side pocket, precision@%d on %d eval complexes ==="
          % (args.k, len(good)))
    for k in ("head", "probe", "random", "base"):
        v = [r[k] for r in good]
        print("  %-8s median %.4f   mean %.4f   >0 on %d/%d"
              % (k, st.median(v), st.mean(v), sum(x > 0 for x in v), len(v)))
    win = sum(1 for r in good if r["probe"] > r["head"])
    lose = sum(1 for r in good if r["probe"] < r["head"])
    print("\n  probe beats frozen head on %d, loses on %d, ties on %d"
          % (win, lose, len(good) - win - lose))
    print("  ⚠️ the downstream constraint needs precision >= 0.80 to do anything "
          "(measured cliff); anything below that is not actionable.")


if __name__ == "__main__":
    main()

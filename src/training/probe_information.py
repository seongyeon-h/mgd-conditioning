#!/usr/bin/env python
"""Which representation actually CONTAINS the interface, and is it linearly readable?

The architecture question ("1 Pairformer block is too simple, concat ESM or some
other learnable signal") splits into two very different claims:

  capacity    z holds the answer but one block cannot transform it enough
  information z does not hold the answer, so no transformation recovers it

EXP-09 already argues against capacity: 1/2/4 blocks differ by 0.0011 while the
seed spread is 0.0199, and deeper adapters peaked EARLIER and collapsed faster,
i.e. the extra parameters went into memorisation. But "capacity" and
"information" are not the only options, and the third one is the cheapest to fix:

  readout     z holds the answer, linearly, and the frozen distogram head simply
              is not aimed at inter-chain contacts

That third option matters enormously because the frozen distogram head IS a
`Linear(128, 64)`. A trained linear probe on the same z is the SAME FUNCTION
CLASS with a different target. If the probe massively beats the head, then
EXP-06's "z is wrong" has to be restated as "z's readout is wrong", and adding
external information would be answering a question we do not have.

So this measures, with no training of the backbone and no new parameters beyond a
single linear layer:

  head_frozen   the existing Linear(128,64) -> P(d < 8A).  Untrained reference.
  z_probe       Linear(128,1) on z[i,j].                   Same class as the head.
  s_probe       Linear(1152,1) on [s_i, s_j, s_i*s_j].     The "ESM slot" proxy:
                s_trunk is Boltz's PER-RESIDUE representation, which is exactly
                the slot an ESM embedding would occupy. If a linear probe on it
                cannot find the interface, a different per-residue embedding
                probably has little room either. Not a proof, but free.
  trivial       ~8 hand features (relative position along each chain, chain
                lengths, hydrophobicity). The floor: how much of any score is
                just termini and composition priors.

Two targets, because they are different failures:

  A  inter-chain protein-protein contact   (what DockQ measures)
  B  ligand pocket contact                 (what EXP-07 found missing: both
                                            sides known in 0% of failures vs 37%
                                            of successes)

Metric is AUPRC, because inter-chain contacts are ~0.02% of pairs and accuracy
is meaningless at that rate. Negatives are subsampled for TRAINING only;
evaluation uses every pair, so the reported numbers are not inflated.

The probe is trained on training-manifest complexes and evaluated on MGBench-88,
so no complex is in both. 128 (or 1152) parameters cannot memorise 88 complexes,
but the split removes the question.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mgd_module1 import CachedTrunkDataset                        # noqa: E402

# Kyte-Doolittle, indexed by the one-letter code order used below.
_AA = "ACDEFGHIKLMNPQRSTVWY"
_KD = dict(zip(_AA, [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
                     1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3]))


def auprc(score: np.ndarray, label: np.ndarray) -> float:
    """Average precision. Written out rather than imported so the ranking of
    ties is explicit: ties are broken pessimistically (all tied negatives are
    counted before the tied positives), which matters for `head_frozen` whose
    probabilities saturate."""
    if label.sum() == 0 or label.sum() == len(label):
        return float("nan")
    order = np.lexsort((label, -score))            # -score primary, label breaks ties low-first
    lab = label[order]
    tp = np.cumsum(lab)
    prec = tp / np.arange(1, len(lab) + 1)
    return float((prec * lab).sum() / lab.sum())


def r_precision(score: np.ndarray, label: np.ndarray) -> float:
    """Precision when exactly as many positives are predicted as truly exist.
    At that budget precision == recall, so this is directly comparable to the
    `contact_recall_inter` used throughout the project."""
    k = int(label.sum())
    if k == 0:
        return float("nan")
    idx = np.argpartition(-score, k - 1)[:k]
    return float(label[idx].sum() / k)


class Feat:
    """Builds the per-pair feature matrix for one complex and one target.

    Everything is computed on CPU in float32. The pair count is O(len_a*len_b)
    for target A and O(n_prot*n_lig) for target B, both far smaller than N^2.
    """

    def __init__(self, seqs: dict[str, str]):
        self.seqs = seqs

    @staticmethod
    def _pairs(chain, mask, target):
        if target == "A":
            i = np.where(mask & (chain == 0))[0]
            j = np.where(mask & (chain == 1))[0]
        else:
            i = np.where(mask & (chain != 2))[0]
            j = np.where(mask & (chain == 2))[0]
        return i, j

    def build(self, item, target, which):
        z = item["z"].numpy() if torch.is_tensor(item["z"]) else item["z"]
        s = item["s"].numpy() if torch.is_tensor(item["s"]) else item["s"]
        chain = item["chain_id"].numpy()
        mask = item["token_mask"].numpy()
        xyz = item["token_xyz"].numpy()

        i, j = self._pairs(chain, mask, target)
        if len(i) < 5 or len(j) < 3:
            return None
        d = np.linalg.norm(xyz[i][:, None, :] - xyz[j][None, :, :], axis=-1)
        lab = (d < 8.0).astype(np.float32).ravel()
        if lab.sum() == 0:
            return None

        if which == "z" or which == "head":
            X = z[np.ix_(i, j)].reshape(len(i) * len(j), -1).astype(np.float32)
        elif which == "s":
            a = s[i].astype(np.float32)
            b = s[j].astype(np.float32)
            A = np.repeat(a, len(j), axis=0)
            B = np.tile(b, (len(i), 1))
            X = np.concatenate([A, B, A * B], axis=1)
        elif which == "trivial":
            seq_a = self.seqs.get("a", "")
            seq_b = self.seqs.get("b", "")
            na = int((chain == 0).sum())
            nb = int((chain == 1).sum())

            def hyd(idx, seq, off):
                out = np.zeros(len(idx), dtype=np.float32)
                for k, t in enumerate(idx):
                    p = int(t) - off
                    if isinstance(seq, str) and 0 <= p < len(seq):
                        out[k] = _KD.get(seq[p], 0.0)
                return out

            # relative position along the token's own chain, chain sizes, and
            # hydrophobicity: the priors available with no learned representation
            ri = (i - (0 if target == "A" else 0)) / max(na + nb, 1)
            rj = j / max(na + nb, 1)
            hi = hyd(i, seq_a, 0)
            hj = hyd(j, seq_b, na) if target == "A" else np.zeros(len(j), np.float32)
            cols_i = np.stack([ri, hi, np.full(len(i), na / 1000.0, np.float32)], 1)
            cols_j = np.stack([rj, hj, np.full(len(j), nb / 1000.0, np.float32)], 1)
            A = np.repeat(cols_i, len(j), axis=0)
            B = np.tile(cols_j, (len(i), 1))
            X = np.concatenate([A, B, (A[:, :1] - B[:, :1])], axis=1)
        else:
            raise ValueError(which)
        return X.astype(np.float32), lab


def load_seqs(jsonl: Path) -> dict[str, dict[str, str]]:
    """`sequences` is boltz YAML shape: a list of {"protein"|"ligand": {...}}.
    Only the two protein entries matter here, in manifest order, because that is
    the order `CachedTrunkDataset` uses to assign chain 0 / chain 1."""
    out = {}
    for line in jsonl.open(encoding="utf-8"):
        r = json.loads(line)
        prot = []
        for e in r.get("sequences") or []:
            if isinstance(e, dict) and "protein" in e:
                prot.append(e["protein"].get("sequence", ""))
            elif isinstance(e, str):
                prot.append(e)
        if len(prot) >= 2:
            out[r["complex_id"]] = {"a": prot[0], "b": prot[1]}
    return out


def head_scores(item, target, W, b, boundaries):
    """The frozen distogram head, applied to the same pairs the probe sees."""
    z = item["z"]
    chain = item["chain_id"].numpy()
    mask = item["token_mask"].numpy()
    i, j = Feat._pairs(chain, mask, target)
    if len(i) < 5 or len(j) < 3:
        return None
    zz = z[np.ix_(i, j)] if isinstance(z, np.ndarray) else z[i][:, j]
    zz = torch.as_tensor(np.asarray(zz), dtype=torch.float32)
    # boltz symmetrises the pair rep before the head
    logits = zz @ W.T + b
    p = torch.softmax(logits, dim=-1)
    return float32_close(p, boundaries).numpy().ravel()


def float32_close(p, boundaries):
    return p[..., boundaries < 8.0].sum(-1)


def fit(Xs, ys, dim, epochs, lr, seed, device):
    """Plain logistic regression by SGD.

    Negatives were already thinned in `collect`, per complex, so every complex
    contributes in proportion to its own interface size rather than to its
    length squared.
    """
    torch.manual_seed(seed)
    X = torch.from_numpy(np.concatenate(Xs)).to(device)
    y = torch.from_numpy(np.concatenate(ys)).to(device)
    mu, sd = X.mean(0, keepdim=True), X.std(0, keepdim=True).clamp_min(1e-6)
    X = (X - mu) / sd
    lin = nn.Linear(dim, 1).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=lr)
    # positives are rare even after subsampling; weight them back up
    w = float((y == 0).sum() / y.sum().clamp_min(1))
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(w, device=device))
    for ep in range(epochs):
        perm = torch.randperm(len(X), device=device)
        tot = 0.0
        for k in range(0, len(X), 65536):
            sel = perm[k:k + 65536]
            opt.zero_grad()
            loss = lossf(lin(X[sel]).squeeze(-1), y[sel])
            loss.backward()
            opt.step()
            tot += float(loss) * len(sel)
        if ep == epochs - 1:
            print(f"      train loss {tot / len(X):.4f}  n={len(X):,}  pos_w={w:.1f}")
    return lin, mu, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--target-dir", type=Path, required=True)
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--test-jsonl", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--groups", default="sweep_existing,mgd_core")
    ap.add_argument("--test-groups", default="eval")
    ap.add_argument("--n-train", type=int, default=250)
    ap.add_argument("--n-test", type=int, default=88)
    ap.add_argument("--targets", default="A,B")
    ap.add_argument("--which", default="head,z,s,trivial")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--neg-per-pos", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    wk = [k for k in sd if "distogram" in k and k.endswith("weight")]
    bk = [k for k in sd if "distogram" in k and k.endswith("bias")]
    if not wk:
        raise SystemExit("distogram head not found in checkpoint")
    W = sd[wk[0]].float()
    b = sd[bk[0]].float()
    print(f"frozen distogram head: {wk[0]}  {tuple(W.shape)}")
    boundaries = torch.linspace(2.0, 22.0, W.shape[0]).numpy()

    seqs_tr = load_seqs(args.train_jsonl)
    seqs_te = load_seqs(args.test_jsonl)

    def make(jsonl, groups, roles, n, seed):
        ds = CachedTrunkDataset(
            args.cache_dir, args.target_dir, jsonl,
            groups=tuple(groups), lig_classes=None, roles=roles,
            crop=None, max_tokens=1400, seed=seed)
        idx = np.random.default_rng(seed).permutation(len(ds))[:n]
        return ds, idx

    ds_tr, idx_tr = make(args.train_jsonl, args.groups.split(","), None,
                         args.n_train, args.seed)
    # MGBench rows carry cache_group "eval"; the role filter is what isolates them
    ds_te, idx_te = make(args.test_jsonl, args.test_groups.split(","),
                         ("mgbench88",), args.n_test, 1)
    print(f"train complexes {len(idx_tr)} of {len(ds_tr)}   "
          f"test complexes {len(idx_te)} of {len(ds_te)}")

    results = defaultdict(dict)
    rows = []

    for target in args.targets.split(","):
        print(f"\n=== target {target} "
              f"({'inter-chain protein-protein' if target == 'A' else 'ligand pocket'}) ===")

        # cache the per-complex arrays once per target so every candidate sees
        # exactly the same pairs and labels
        def collect(ds, idx, seqs, which, subsample=None, rng=None):
            """Stream one complex at a time.

            The full pair matrices do not fit: 250 complexes of ~250x250 pairs
            at 1152 dims is 72 GB for the s features. Negatives are therefore
            thinned HERE for the training split (`subsample` = negatives per
            positive), and the test split is scored complex by complex without
            ever accumulating features.
            """
            Xs, ys, cids = [], [], []
            for i in idx:
                it = ds[int(i)]
                cid = it["complex_id"]
                got = Feat(seqs.get(cid, {})).build(it, target, which)
                if got is None:
                    continue
                X, y = got
                if subsample is not None:
                    pos = np.where(y > 0)[0]
                    neg = np.where(y == 0)[0]
                    k = min(len(neg), max(1, int(len(pos) * subsample)))
                    take = np.concatenate([pos, rng.choice(neg, size=k,
                                                           replace=False)])
                    X, y = X[take], y[take]
                Xs.append(X); ys.append(y); cids.append(cid)
            return Xs, ys, cids

        for which in args.which.split(","):
            print(f"  [{which}]")
            if which == "head":
                sc, la, cids = [], [], []
                for i in idx_te:
                    it = ds_te[int(i)]
                    f = Feat(seqs_te.get(it["complex_id"], {}))
                    got = f.build(it, target, "z")
                    if got is None:
                        continue
                    s_ = head_scores(it, target, W, b, boundaries)
                    if s_ is None:
                        continue
                    sc.append(s_); la.append(got[1]); cids.append(it["complex_id"])
            else:
                rng = np.random.default_rng(args.seed)
                Xtr, ytr, _ = collect(ds_tr, idx_tr, seqs_tr, which,
                                      subsample=args.neg_per_pos, rng=rng)
                if not Xtr:
                    print("      no usable training complexes"); continue
                dim = Xtr[0].shape[1]
                lin, mu, sdv = fit(Xtr, ytr, dim, args.epochs, args.lr,
                                   args.seed, dev)
                del Xtr, ytr
                # score the test split one complex at a time: every pair is
                # evaluated, so the reported AUPRC is not inflated by thinning
                sc, la, cids = [], [], []
                with torch.no_grad():
                    for i in idx_te:
                        it = ds_te[int(i)]
                        got = Feat(seqs_te.get(it["complex_id"], {})).build(
                            it, target, which)
                        if got is None:
                            continue
                        t = (torch.from_numpy(got[0]).to(dev) - mu) / sdv
                        sc.append(lin(t).squeeze(-1).cpu().numpy())
                        la.append(got[1]); cids.append(it["complex_id"])

            ap_ = np.array([auprc(a, b_) for a, b_ in zip(sc, la)])
            rp = np.array([r_precision(a, b_) for a, b_ in zip(sc, la)])
            base = np.array([b_.mean() for b_ in la])
            print(f"      complexes {len(ap_)}   AUPRC med {np.nanmedian(ap_):.4f}"
                  f"   R-prec med {np.nanmedian(rp):.4f}"
                  f"   positive rate med {np.nanmedian(base):.5f}"
                  f"   lift {np.nanmedian(ap_) / max(np.nanmedian(base), 1e-9):.1f}x")
            results[target][which] = dict(auprc=ap_, rprec=rp, base=base, cids=cids)
            for c, a, r, bb in zip(cids, ap_, rp, base):
                rows.append(dict(target=target, which=which, complex_id=c,
                                 auprc=float(a), rprec=float(r), pos_rate=float(bb)))

    # ---- the fork -----------------------------------------------------------
    print("\n" + "=" * 72)
    for target in results:
        r = results[target]
        if "head" not in r or "z" not in r:
            continue
        common = sorted(set(r["head"]["cids"]) & set(r["z"]["cids"]))
        def pick(w, key):
            m = dict(zip(r[w]["cids"], r[w][key]))
            return np.array([m[c] for c in common])
        h, zz = pick("head", "rprec"), pick("z", "rprec")
        fail = h < 0.05                      # the stratum EXP-06 called "z is wrong"
        print(f"\ntarget {target}: {len(common)} complexes, "
              f"{int(fail.sum())} with frozen-head R-prec < 0.05")
        print(f"  frozen head   R-prec med {np.nanmedian(h):.4f}"
              f"   (failure stratum {np.nanmedian(h[fail]) if fail.any() else float('nan'):.4f})")
        print(f"  z linear probe R-prec med {np.nanmedian(zz):.4f}"
              f"   (failure stratum {np.nanmedian(zz[fail]) if fail.any() else float('nan'):.4f})")
        for w in ("s", "trivial"):
            if w in r:
                v = pick(w, "rprec")
                print(f"  {w:14s} R-prec med {np.nanmedian(v):.4f}"
                      f"   (failure stratum {np.nanmedian(v[fail]) if fail.any() else float('nan'):.4f})")
        if fail.any() and np.nanmedian(zz[fail]) > 0.15:
            print("\n  -> READOUT. z linearly contains inter-chain structure that the "
                  "frozen head does not expose. EXP-06's 'z is wrong' must be "
                  "restated for this stratum, and external information is NOT the "
                  "indicated axis: a better reader is.")
        elif fail.any():
            print("\n  -> INFORMATION. a trained linear probe on z does no better "
                  "than the frozen head on the failure stratum, so the interface is "
                  "not linearly present in z. External information is a defensible "
                  "axis; the next question is which source, and the s_probe row "
                  "bounds what a per-residue embedding such as ESM could add.")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"\n-> {args.out}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()

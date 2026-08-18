#!/usr/bin/env python
"""Module 1 — gated Pairformer adapter over the cached, frozen Boltz-2 trunk.

    z_out = z + g_z * (z' - z)          (s', z') = PairformerAdapter(s, z)
    s_out = s + g_s * (s' - s)

Trunk, denoiser, distogram head all stay frozen. Only the adapter (and an
optional LoRA inside the denoiser) train.

Losses, chosen from what the probes measured:

  distogram  the frozen head is a single Linear read off z, so this reaches the
             adapter WITHOUT passing through the denoiser: dense (N^2 targets),
             deterministic, and aimed at exactly the quantity that is broken —
             all 56 denoiser failures also had head contact recall 0.000.
  pocket     per protein token, distance to the NEAREST ligand token. The probe
             found the failures never know both pockets, and triangle inference
             needs both. Correspondence-free, so it works despite deposited and
             SMILES-derived ligand atoms sharing no ordering.
  diffusion  the real objective, but it runs the 24-layer denoiser at
             multiplicity 16. Skipped ENTIRELY when its weight is 0.

⚠️ Gate initialisation is not free. A fresh Pairformer block is an *exact*
identity — every sublayer output projection is zero-initialised, so Δ = 0 at
step 0 (verified: |Δz|max = 0.000e+00). Therefore with g = 0:

    dL/dg      = <dL/dz_out, Δ>              = 0   because Δ = 0
    dL/dW_pf   = g * <dL/dz_out, ∂Δ/∂W>      = 0   because g = 0

Both gradients vanish exactly and weight decay pins g at zero — the model can
never start. Identity at init is already guaranteed by Δ = 0, so the gate does
NOT need to start closed. Default `gate_init = 1.0`.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset

from boltz.model.layers.pairformer import PairformerModule

MIN_DIST, MAX_DIST, NUM_BINS = 2.0, 22.0, 64
CONTACT = 8.0

# Roles that must never reach training through a group filter alone.
HELD_ROLES = {"dev", "mgbench88", "holdout_seq_overlap"}


# --------------------------------------------------------------------- data
def _unpack(arr, dtype: str):
    """cache_trunk.py stores bf16 as an int16 view to fit npz."""
    t = torch.from_numpy(arr)
    return (t.view(torch.bfloat16) if dtype == "bf16" else t).float()


class CachedTrunkDataset(Dataset):
    """Cached (s_inputs, s, z) plus ground-truth targets keyed to the same tokens.

    Group selection is a constructor argument so an experiment can be defined by
    which populations it feeds, without re-caching:

        glue_like   ~2.5k  passed every integrity/relevance gate, drug-like glue
        cofactor    ~0.7k  ATP/FAD/NAD… bridges two chains but sits in a
                           PRE-FORMED pocket rather than creating an interface
        unseen_x    ~0.6k  released after Boltz-2's cutoff but dropped by a
                           relevance gate — 91% of all headroom lives here
    """

    def __init__(self, cache_dir, target_dir, jsonl, groups=("selected",),
                 lig_classes=("glue_like",), roles=None, crop=None, seed=0,
                 max_tokens=None, feats_dir=None, featuriser=None):
        self.cache_dir = Path(cache_dir)
        self.target_dir = Path(target_dir)
        self.feats_dir = Path(feats_dir) if feats_dir else None
        # boltz featurisation happens on the fly; caching the tensors was
        # measured at 138-286 GB for 1,019 rows
        self.featuriser = featuriser
        self.crop = crop
        self.rng = np.random.default_rng(seed)

        rows = [json.loads(l) for l in Path(jsonl).open(encoding="utf-8")]
        keep = []
        for r in rows:
            g = r.get("cache_group", "selected")
            if g not in groups:
                continue
            # MGBench-88 must never be visible during training: it selects the
            # checkpoint if it appears in validation, which is model selection
            # on the final scorecard.
            if roles and r["role"] not in roles:
                continue
            # Deny-list, independent of the group filter. `cache_list.jsonl`
            # keeps 34 `holdout_seq_overlap` rows inside the TRAINING groups
            # (28 in `selected`, 6 in `unseen_x`) — they were held out for
            # sequence overlap with the eval sets but never moved out of the
            # group. `--groups selected` alone would pull them in. Only an
            # explicit `roles=` naming them lets them through.
            if not roles and r["role"] in HELD_ROLES:
                continue
            # lig_class only gates training rows; eval rows carry no class
            if g != "eval" and lig_classes and r.get("lig_class") not in lig_classes:
                continue
            if max_tokens and r["n_tokens"] > max_tokens:
                continue
            if not (self.cache_dir / f"{r['complex_id']}.npz").exists():
                continue
            if not (self.target_dir / f"{r['complex_id']}.npz").exists():
                continue
            # with the diffusion loss on, a row without written ground truth
            # would be trained toward all-zero coordinates
            if featuriser is not None and not featuriser.has(r["complex_id"]):
                continue
            keep.append(r)
        self.rows = keep
        # Protein-pair identity, recomputed here because `build_cache_list.py`
        # strips `_pair` from the manifest. Needed because rows are NOT
        # independent: 1,031 sweep rows cover only 500 pairs, and same-pair
        # structures were measured to differ by under 1 A in 92.7% of cases
        # regardless of which glue is bound. Sampling per row would show a
        # 9-copy assembly nine times more often than a singleton for no extra
        # information.
        for r in self.rows:
            r["_pair"] = "|".join(sorted(e["protein"]["sequence"]
                                         for e in r["sequences"]
                                         if "protein" in e))

    def pair_weights(self):
        """1/(rows sharing this protein pair) — for a WeightedRandomSampler."""
        n = Counter(r["_pair"] for r in self.rows)
        return [1.0 / n[r["_pair"]] for r in self.rows]

    def __len__(self):
        return len(self.rows)

    def _select(self, n_tok, tgt, chain):
        """Interface-biased spatial crop that ALWAYS keeps the ligand.

        Two bugs the first version had, both silent:

        1. Ligand tokens carry no coordinate in the targets (only protein CB is
           filled), so ranking by distance pushed them to the very end and the
           crop dropped them. Measured: **91% of complexes over 384 tokens ended
           up with zero ligand tokens**, and 77% of the training set is over 384
           — so roughly 70% of examples would have contained no glue at all. The
           pocket loss would have been identically zero and the model would never
           have seen a glue-protein pair.
        2. The chain boundary was taken as `la // 2`, i.e. half of the *total*
           protein length, not the end of chain A. On an asymmetric complex
           (840 + 344) that puts the "interface" centre between two halves of the
           same chain.

        Now: reserve every ligand token first, then spend the remaining budget on
        the protein tokens nearest a centre sampled from the glue pocket. Pocket
        residues are read off `lig_nearest`, which is distance to the nearest
        deposited ligand atom — the glue sits at the interface by construction
        (`lig_bridges`), so this is the most direct interface bias available, and
        sampling among them rather than taking a single argmin gives the crop
        real augmentation value.
        """
        if not self.crop or n_tok <= self.crop:
            return np.arange(n_tok)
        xyz = tgt["token_xyz"]
        mask = tgt["token_mask"]
        lign = tgt["lig_nearest"]

        lig = np.where(chain == 2)[0]
        lig = lig[: self.crop // 2]                 # guard: never let the ligand
        budget = self.crop - len(lig)               # crowd out the protein
        prot_ok = np.where(mask & (chain != 2))[0]
        if budget <= 0 or len(prot_ok) == 0:
            return np.sort(np.concatenate([lig, prot_ok])[: self.crop])

        pocket = prot_ok[np.isfinite(lign[prot_ok]) & (lign[prot_ok] < CONTACT)]
        if len(pocket):
            centre = xyz[self.rng.choice(pocket)]
        else:
            a = prot_ok[chain[prot_ok] == 0]
            b = prot_ok[chain[prot_ok] == 1]
            if len(a) and len(b):
                d = np.linalg.norm(xyz[a][:, None] - xyz[b][None], axis=-1)
                ia, ib = np.unravel_index(np.argmin(d), d.shape)
                centre = xyz[a[ia]] if self.rng.random() < 0.5 else xyz[b[ib]]
            else:
                centre = xyz[self.rng.choice(prot_ok)]

        d = np.linalg.norm(xyz[prot_ok] - centre, axis=-1)
        keep = prot_ok[np.argsort(d)[:budget]]
        # unresolved protein tokens still carry a representation; fill any
        # leftover budget with them rather than shrinking the crop
        if len(keep) < budget:
            rest = np.setdiff1d(np.where(chain != 2)[0],
                                np.concatenate([keep, lig]))
            keep = np.concatenate([keep, rest[: budget - len(keep)]])
        return np.sort(np.concatenate([lig, keep]))

    def __getitem__(self, i):
        r = self.rows[i]
        cid = r["complex_id"]
        c = np.load(self.cache_dir / f"{cid}.npz")
        dt = str(c["_dtype"][0]) if "_dtype" in c else "bf16"
        t = dict(np.load(self.target_dir / f"{cid}.npz"))
        n_tok = int(c["s"].shape[0])
        if n_tok != len(t["token_mask"]):
            raise RuntimeError(f"{cid}: cache {n_tok} tokens vs target "
                               f"{len(t['token_mask'])} — misaligned")
        # chain identity per token, derived from the query lengths rather than
        # stored, so the targets built earlier stay valid.
        # 0 = chain A, 1 = chain B, 2 = ligand. Needed BEFORE cropping so the
        # crop can reserve the ligand and find the real chain boundary.
        q = [e["protein"]["sequence"] for e in r["sequences"] if "protein" in e]
        chain = np.full(n_tok, 2, dtype=np.int64)
        if len(q) >= 2:
            chain[: len(q[0])] = 0
            chain[len(q[0]): len(q[0]) + len(q[1])] = 1

        sel = self._select(n_tok, t, chain)
        ts = torch.from_numpy(sel)

        z = _unpack(c["z"], dt)[ts][:, ts]
        s = _unpack(c["s"], dt)[ts]
        si = _unpack(c["s_inputs"], dt)[ts]

        out = {
            "complex_id": cid, "role": r["role"],
            "cache_group": r.get("cache_group", "selected"),
            "lig_class": r.get("lig_class"), "pair_id": r.get("_pair"),
            "s": s, "z": z, "s_inputs": si,
            "token_xyz": torch.from_numpy(t["token_xyz"][sel]).float(),
            "token_mask": torch.from_numpy(t["token_mask"][sel]),
            "is_protein": torch.from_numpy(t["is_protein"][sel]),
            "lig_nearest": torch.from_numpy(t["lig_nearest"][sel]).float(),
            "is_ligand": torch.from_numpy(~t["is_protein"][sel]),
            "chain_id": torch.from_numpy(chain[sel]),
        }
        if self.featuriser is not None:
            # Atom features are built from the SAME token selection that sliced
            # the cached z. Boltz crops before featurising, so the featuriser
            # rebuilds `atom_to_token` and every one-hot map from the cropped
            # token set — nothing is re-indexed by hand. `token_idx` survives
            # the subset, which is what lets the two views be checked against
            # each other here rather than trusted.
            got = self.featuriser.get(cid, keep_idx=sel)
            if got is None:
                out["feats"] = None
            else:
                feats, kept = got
                if len(kept) != len(sel) or not np.array_equal(
                        np.sort(np.asarray(kept)), np.sort(sel)):
                    raise RuntimeError(
                        f"{cid}: featuriser returned {len(kept)} tokens for a "
                        f"{len(sel)}-token selection — z and atom features "
                        f"would be misaligned")
                out["feats"] = feats
        elif self.feats_dir is not None:
            f = self.feats_dir / f"{cid}.pt"
            out["feats"] = torch.load(f, map_location="cpu") if f.exists() else None
        return out


def collate(batch):
    """Pad to the longest item in the batch and carry a padding mask.

    Batching does not reduce FLOPs here: the triangle ops are O(N^3), so a padded
    batch costs B * N_max^3 while running the items one at a time costs
    sum(N_i^3). Padding is pure waste whenever the lengths differ.

    It is still worth doing, for two reasons:
      * with a fixed `--crop`, every example longer than the crop becomes
        exactly `crop` tokens (selected-set median 522, p25 390), so lengths
        barely differ and the waste is small;
      * at these sizes a step is dominated by kernel-launch and data-loading
        overhead rather than arithmetic - the smoke test ran ~100 ms/step for
        work worth well under a millisecond of A100 compute - and batching
        amortises exactly that overhead.

    Validation runs uncropped, where lengths genuinely vary, so it stays at 1.
    """
    if len(batch) == 1:
        b = batch[0]
        b["pad_mask"] = torch.ones(b["s"].shape[0], dtype=torch.bool)
        b["_lens"] = [b["s"].shape[0]]
        return b

    if any(x.get("feats") is not None for x in batch):
        raise RuntimeError(
            "feats are only supported at batch size 1 — atom counts differ "
            "between complexes and padding them here would silently misalign "
            "atom_to_token. Use --batch 1 --accum N when --w-diffusion > 0.")

    n = max(x["s"].shape[0] for x in batch)
    B = len(batch)
    out = {"_lens": [x["s"].shape[0] for x in batch],
           "complex_id": [x["complex_id"] for x in batch],
           "role": [x["role"] for x in batch],
           "cache_group": [x["cache_group"] for x in batch],
           "lig_class": [x["lig_class"] for x in batch]}
    pad = torch.zeros(B, n, dtype=torch.bool)
    for k, x in enumerate(batch):
        pad[k, : x["s"].shape[0]] = True
    out["pad_mask"] = pad
    for key in ("s", "s_inputs"):
        d = batch[0][key].shape[-1]
        t = torch.zeros(B, n, d)
        for k, x in enumerate(batch):
            t[k, : x[key].shape[0]] = x[key]
        out[key] = t
    d = batch[0]["z"].shape[-1]
    t = torch.zeros(B, n, n, d)
    for k, x in enumerate(batch):
        m = x["z"].shape[0]
        t[k, :m, :m] = x["z"]
    out["z"] = t
    for key, dt in (("token_xyz", torch.float), ("token_mask", torch.bool),
                    ("is_protein", torch.bool), ("is_ligand", torch.bool),
                    ("lig_nearest", torch.float), ("chain_id", torch.long)):
        shape = (B, n, 3) if key == "token_xyz" else (B, n)
        t = torch.zeros(shape, dtype=dt)
        for k, x in enumerate(batch):
            t[k, : x[key].shape[0]] = x[key]
        out[key] = t
    return out


# ------------------------------------------------------------------ adapter
class GatedPairformerAdapter(nn.Module):
    """z + g_z*(z'-z), s + g_s*(s'-s), with z' from fresh Pairformer blocks.

    Two gates rather than one because `s` reaches the denoiser separately through
    `AdaLN` in every DiffusionTransformerLayer — it is its own conditioning path.
    Comparing g_z against g_s reads out whether pairwise or per-residue
    correction is the useful one.
    """

    def __init__(self, token_s=384, token_z=128, blocks=2, num_heads=16,
                 dropout=0.0, gate_init=1.0, gate="scalar",
                 activation_checkpointing=False):
        super().__init__()
        self.pairformer = PairformerModule(
            token_s, token_z, num_blocks=blocks, num_heads=num_heads,
            dropout=dropout, v2=True,
            activation_checkpointing=activation_checkpointing)
        shape_z = (token_z,) if gate == "channel" else (1,)
        shape_s = (token_s,) if gate == "channel" else (1,)
        self.g_z = nn.Parameter(torch.full(shape_z, float(gate_init)))
        self.g_s = nn.Parameter(torch.full(shape_s, float(gate_init)))
        self.gate = gate

    def forward(self, s, z, mask, pair_mask, use_kernels=False):
        s2, z2 = self.pairformer(s, z, mask=mask, pair_mask=pair_mask,
                                 use_kernels=use_kernels)
        return s + self.g_s * (s2 - s), z + self.g_z * (z2 - z)

    @torch.no_grad()
    def gate_stats(self):
        return {"g_z": float(self.g_z.mean()), "g_s": float(self.g_s.mean()),
                "g_z_norm": float(self.g_z.norm()),
                "g_s_norm": float(self.g_s.norm())}


# --------------------------------------------------------------------- LoRA
class SigmaHolder:
    """The noise level of the forward pass currently in flight.

    `AtomDiffusion` draws sigma inside its own `forward`, so a LoRA wrapper buried
    in an attention projection cannot see it. Rather than thread it through
    boltz's signatures, `attach_sigma_probe` wraps `noise_distribution` so every
    draw is recorded here and read back by any sigma-conditioned LoRALinear in the
    same forward. Training is single-threaded and one forward completes before the
    next begins, so a module-level slot is safe.
    """

    value = None          # tensor of shape (batch*multiplicity,)

    @classmethod
    def logsigma(cls):
        return None if cls.value is None else cls.value.clamp_min(1e-6).log()


def attach_sigma_probe(structure_module):
    """Record every sigma draw into SigmaHolder. Idempotent."""
    cls = type(structure_module)
    if getattr(cls, "_sigma_probe", False):
        return
    orig = cls.noise_distribution

    def patched(self, batch_size):
        sig = orig(self, batch_size)
        SigmaHolder.value = sig.detach()
        return sig

    cls.noise_distribution = patched
    cls._sigma_probe = True


class LoRALinear(nn.Module):
    """Frozen base + B@A, B zero-initialised so the wrapper starts as identity.

    Unlike the distogram head, the denoiser IS used at inference, so adapting it
    buys real capability rather than just an easier training loss — that
    asymmetry is why LoRA belongs here and nowhere else.

    With `sigma_cond`, the update is scaled by `g(log sigma)` from a tiny MLP whose
    last layer is zero-initialised, so `g == 1` at init and the module is EXACTLY
    plain LoRA to begin with. That nesting is deliberate: it makes lora_sig a
    strict superset of lora_r8, so the comparison is about the sigma dependence
    and nothing else.

    Note on the gradient, since this project has been bitten once already
    (EXP-09's gate_init=0): B is zero-init so the update is 0 at step 0 and the
    sigma MLP therefore starts with zero gradient too. That is NOT the earlier
    deadlock — B's own gradient is unobstructed (g=1 multiplies it), so B moves,
    the update becomes non-zero, and only then does g begin to learn. Slow start,
    not a dead end.
    """

    def __init__(self, base: nn.Linear, rank=8, alpha=16.0, sigma_cond=False):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(rank))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank
        self.sigma_cond = sigma_cond
        if sigma_cond:
            self.sigma_mlp = nn.Sequential(nn.Linear(1, 16), nn.SiLU(),
                                           nn.Linear(16, 1))
            nn.init.zeros_(self.sigma_mlp[-1].weight)
            nn.init.zeros_(self.sigma_mlp[-1].bias)

    def _gain(self, x):
        ls = SigmaHolder.logsigma()
        if ls is None:
            return None
        g = 1.0 + self.sigma_mlp(ls.to(x.dtype).to(x.device).reshape(-1, 1))
        # Broadcast per-sample when the leading dimension lines up with the
        # sigma vector; otherwise fall back to the batch mean rather than
        # risk a silent mis-broadcast across a different tensor layout.
        if x.shape[0] == g.shape[0]:
            return g.reshape(g.shape[0], *([1] * (x.dim() - 1)))
        return g.mean()

    def forward(self, x):
        upd = F.linear(F.linear(x, self.A), self.B) * self.scale
        if self.sigma_cond:
            g = self._gain(x)
            if g is not None:
                upd = upd * g
        return self.base(x) + upd


def inject_lora(structure_module, rank=8, alpha=16.0, sigma_cond=False,
                targets=("proj_q", "proj_k", "proj_v", "proj_g")):
    """Wrap the attention projections inside the DiffusionTransformer layers.

    `sigma_cond=True` also installs the sigma probe. The motivation is measured,
    not aesthetic: EXP-11 found our failure is a ~35 A compositional error, which
    the denoiser decides at HIGH sigma, while the adapter's gains sat at LOW sigma
    (local polish). Plain LoRA is timestep-agnostic and cannot express that split.
    """
    if sigma_cond:
        attach_sigma_probe(structure_module)
    n = 0
    for mod in structure_module.modules():
        for name in targets:
            child = getattr(mod, name, None)
            if isinstance(child, nn.Linear):
                setattr(mod, name, LoRALinear(child, rank, alpha, sigma_cond))
                n += 1
    return n


# ------------------------------------------------------------------- losses
def distogram_bins(d):
    """Boltz's binning: (d > boundaries).sum(), 64 buckets over 2-22 A."""
    b = torch.linspace(MIN_DIST, MAX_DIST, NUM_BINS - 1, device=d.device)
    return (d.unsqueeze(-1) > b).sum(-1).long()


def bin_centres(device):
    b = torch.linspace(MIN_DIST, MAX_DIST, NUM_BINS - 1, device=device)
    w = b[1] - b[0]
    return torch.cat([b[:1] - w / 2, (b[:-1] + b[1:]) / 2, b[-1:] + w / 2])


def distogram_loss(logits, xyz, mask, chain_id=None, w_inter=0.0,
                   w_contact=0.0):
    """Cross-entropy against the ground-truth distance bins, optionally
    reweighted toward the interface.

    Why reweighting is not optional here: at N=522 a complex has ~272,000 token
    pairs and a median of **43** inter-chain CB-CB contacts — 0.02%. Under a flat
    mean the interface signal, which is the entire point, is a rounding error
    next to intra-chain pairs the frozen backbone already predicts correctly.
    Cropping around the interface narrows this but does not fix it (147k pairs at
    crop 384, still tens of contacts).

    Boltz does the same thing in its diffusion loss, where ligand atoms carry
    weight 11 against protein 1 — a handful of important atoms lifted above the
    bulk.

        w(i,j) = 1 + w_inter·[different chains] + w_contact·[true d < 8 Å]

    Set both to 0 to recover the plain loss as an ablation control.
    """
    m = mask[:, None] & mask[None, :]
    m = m & ~torch.eye(len(mask), dtype=torch.bool, device=mask.device)
    if m.sum() == 0:
        return logits.sum() * 0.0, {}
    d = torch.cdist(xyz.unsqueeze(0), xyz.unsqueeze(0)).squeeze(0)
    tgt = distogram_bins(d)

    inter = None
    if chain_id is not None:
        inter = (chain_id[:, None] != chain_id[None, :])

    ce = F.cross_entropy(logits[m], tgt[m], reduction="none")
    if (w_inter or w_contact) and inter is not None:
        w = torch.ones_like(ce)
        if w_inter:
            w = w + w_inter * inter[m].float()
        if w_contact:
            w = w + w_contact * (d[m] < CONTACT).float()
        loss = (ce * w).sum() / w.sum()
    else:
        loss = ce.mean()

    with torch.no_grad():
        pred = logits[m].argmax(-1)
        c = bin_centres(logits.device)
        dm = d[m]
        close_t = dm < CONTACT
        stats = {"disto_acc": (pred == tgt[m]).float().mean(),
                 "disto_mae": (c[pred] - dm).abs().mean()}
        if close_t.any():
            stats["contact_recall"] = (c[pred][close_t] < CONTACT).float().mean()
        far_t = dm > 20.0
        if far_t.any():
            stats["far_false_close"] = (c[pred][far_t] < CONTACT).float().mean()
        if inter is not None:
            im = inter[m]
            # The metric that matters. Intra-chain contacts are mostly sequence
            # neighbours and are trivially correct, so a recall computed over all
            # pairs is inflated. The probe that measured Spearman 0.86 against
            # DockQ used inter-chain contacts only, so this is its direct
            # analogue and the right early-stopping signal.
            ic = close_t & im
            if ic.any():
                stats["contact_recall_inter"] = (c[pred][ic] < CONTACT).float().mean()
            if (close_t & ~im).any():
                stats["contact_recall_intra"] = (
                    c[pred][close_t & ~im] < CONTACT).float().mean()
    return loss, stats


def pocket_loss(logits, lig_nearest, is_protein, is_ligand, mask):
    """Supervise 'distance to the NEAREST ligand token' per protein residue.

    No atom correspondence exists between the deposited ligand and our
    SMILES-derived ligand tokens, so the target is a set property. Uses a soft
    minimum over ligand tokens so gradient reaches all of them rather than only
    the current argmin.
    """
    prot = is_protein & mask & torch.isfinite(lig_nearest)
    lig = is_ligand
    if prot.sum() == 0 or lig.sum() == 0:
        return logits.sum() * 0.0, {}
    sub = logits[prot][:, lig]                       # (P, L, bins)
    c = bin_centres(logits.device)
    exp_d = (sub.softmax(-1) * c).sum(-1)            # (P, L)
    soft_min = -torch.logsumexp(-exp_d * 2.0, dim=1) / 2.0
    tgt = lig_nearest[prot].clamp(MIN_DIST, MAX_DIST)
    loss = F.smooth_l1_loss(soft_min, tgt)
    with torch.no_grad():
        stats = {"pocket_mae": (soft_min - tgt).abs().mean(),
                 "pocket_recall": ((soft_min < CONTACT) &
                                   (tgt < CONTACT)).float().sum()
                 / (tgt < CONTACT).float().sum().clamp(min=1)}
    return loss, stats

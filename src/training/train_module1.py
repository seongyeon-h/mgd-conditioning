#!/usr/bin/env python
"""Train Module 1 (the pre-denoising axis) on the cached trunk.

    python train_module1.py --cache-dir ... --target-dir ... --jsonl ... \
        --blocks 2 --lig-classes glue_like --w-diffusion 0

Phase 1 is `--w-diffusion 0`: the denoiser never runs, so a step costs the
adapter alone. That answers the cheap question first — can the adapter fix z,
and does the fix generalise — before spending anything on the expensive path.

Everything needed for the post-mortem is logged every validation: loss terms,
both gates, distogram accuracy and contact recall split by TRAIN vs HELD-OUT
pairs (the memorisation detector), LoRA norm, and gradient norms.
"""
from __future__ import annotations

import os
import argparse
import json
import math
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

# boltz pins pytorch-lightning 2.5.0; the standalone `lightning` package is
# not installed, so import the one that is actually there.
import pytorch_lightning as L
from pytorch_lightning.callbacks import (EarlyStopping, LearningRateMonitor,
                                         ModelCheckpoint)
from pytorch_lightning.loggers import CSVLogger

from boltz_feats import BoltzFeaturiser
from mgd_module1 import (CachedTrunkDataset, GatedPairformerAdapter, LoRALinear,
                         collate, distogram_loss, inject_lora, pocket_loss)


# ------------------------------------------------------------------- module
class Module1(L.LightningModule):
    def __init__(self, ckpt: Path, blocks=2, gate_init=1.0, gate="scalar",
                 lr=1e-3, wd=0.01, warmup=500, max_steps=20000,
                 w_disto=1.0, w_pocket=0.0, w_diffusion=0.0, pocket_stats=False,
                 w_inter=4.0, w_contact=8.0,
                 lora=False, lora_rank=8, lora_alpha=16.0, lora_lr=None,
                 lora_sigma_cond=False,
                 diffusion_multiplicity=16, activation_checkpointing=False):
        super().__init__()
        self.save_hyperparameters(ignore=["ckpt"])
        self.adapter = GatedPairformerAdapter(
            blocks=blocks, gate_init=gate_init, gate=gate,
            activation_checkpointing=activation_checkpointing)

        # frozen distogram head, lifted straight out of the checkpoint.
        # Frozen on purpose: it is a measuring stick, not a component. A
        # trainable head could cut the loss by rotating its readout to match
        # whatever z the adapter emits, which transfers nothing — the head is
        # not used at inference (unlike the denoiser, which is why LoRA is
        # worth it there and not here).
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        W = next(v.float() for k, v in sd.items()
                 if k.endswith("distogram_module.distogram.weight"))
        b = next((v.float() for k, v in sd.items()
                  if k.endswith("distogram_module.distogram.bias")), None)
        self.disto_head = nn.Linear(W.shape[1], W.shape[0], bias=b is not None)
        self.disto_head.weight.data = W
        if b is not None:
            self.disto_head.bias.data = b
        for p in self.disto_head.parameters():
            p.requires_grad_(False)

        self.structure_module = None      # attached lazily, only if w_diffusion>0
        self._ckpt = Path(ckpt)
        self._val_rows = []

    # -- the frozen denoiser is only built when it is actually going to run
    def _ensure_denoiser(self):
        if self.structure_module is not None or self.hparams.w_diffusion == 0:
            return
        from boltz.main import (Boltz2DiffusionParams, BoltzSteeringParams,
                                MSAModuleArgs, PairformerArgsV2)
        from boltz.model.models.boltz2 import Boltz2
        full = Boltz2.load_from_checkpoint(
            self._ckpt, strict=True, map_location="cpu",
            predict_args={"recycling_steps": 0, "sampling_steps": 1,
                          "diffusion_samples": 1, "max_parallel_samples": 1,
                          "write_confidence_summary": False,
                          "write_full_pae": False, "write_full_pde": False},
            diffusion_process_args=asdict(Boltz2DiffusionParams()),
            ema=False, use_kernels=False,
            pairformer_args=asdict(PairformerArgsV2()),
            msa_args=asdict(MSAModuleArgs(use_paired_feature=True)),
            steering_args=asdict(BoltzSteeringParams()))
        # Lightning has already moved the module to the GPU by the time this
        # lazy attach runs (it happens inside the first forward), so these
        # submodules would stay on CPU and fail at the first matmul.
        self.structure_module = full.structure_module.to(self.device)
        self.diffusion_conditioning = full.diffusion_conditioning.to(self.device)
        self.rel_pos = full.rel_pos.to(self.device)
        for p in self.structure_module.parameters():
            p.requires_grad_(False)
        for p in self.diffusion_conditioning.parameters():
            p.requires_grad_(False)
        if self.hparams.lora:
            n = inject_lora(self.structure_module, self.hparams.lora_rank,
                            self.hparams.lora_alpha,
                            sigma_cond=self.hparams.lora_sigma_cond)
            print(f"LoRA injected into {n} projections "
                  f"(rank {self.hparams.lora_rank}, "
                  f"sigma_cond={self.hparams.lora_sigma_cond})")
            self.structure_module.to(self.device)
        del full

    def setup(self, stage=None):
        """Attach the denoiser here, not on the first forward.

        `configure_optimizers` collects LoRA parameters by walking `self.modules()`
        for `LoRALinear`, and Lightning calls it BEFORE training starts. With the
        denoiser attached lazily inside `_losses`, no `LoRALinear` existed at that
        moment, so **the LoRA parameters were never put in the optimizer** and
        stayed at their zero init forever. The symptom was lora_r8 and lora_sig
        reproducing the no-LoRA control to four decimals across every validation.

        Lightning's order is setup() -> configure_optimizers(), so building here
        fixes it. At w_diffusion == 0 this still returns immediately, so phase-1
        runs stay as cheap as before.
        """
        if self.hparams.w_diffusion:
            self._ensure_denoiser()

    # ------------------------------------------------------------ forward
    def _adapt(self, batch):
        s, z = batch["s"].to(self.device), batch["z"].to(self.device)
        if s.dim() == 2:                    # unbatched item from collate
            s, z = s.unsqueeze(0), z.unsqueeze(0)
        # This mask marks PADDING, not unresolved residues. A residue with no
        # deposited coordinate still carries a real representation and must keep
        # participating in the triangle updates; it is only excluded from the
        # loss, where there is no target for it.
        mask = batch["pad_mask"].to(self.device).float()
        if mask.dim() == 1:
            mask = mask.unsqueeze(0)
        pair_mask = mask[:, :, None] * mask[:, None, :]

        # boltz calls torch.utils.checkpoint.checkpoint() WITHOUT use_reentrant
        # (layers/pairformer.py:190), so it defaults to the reentrant variant.
        # Reentrant checkpointing SKIPS the backward entirely when none of the
        # INPUTS require grad, and silently drops the parameter gradients inside
        # the checkpointed function. s and z come straight off the cache with
        # requires_grad=False, so with --activation-checkpointing the adapter
        # received no gradient at all and sat at exact identity: nocrop_a read
        # 0.2564 / 0.5970 at four consecutive validations, unchanged to four
        # decimals, with recall near the frozen 0.5577 baseline.
        if self.hparams.activation_checkpointing and torch.is_grad_enabled():
            s = s.detach().requires_grad_(True)
            z = z.detach().requires_grad_(True)
        return self.adapter(s, z, mask=mask, pair_mask=pair_mask)

    def _losses(self, batch, train=True):
        s_out, z_out = self._adapt(batch)
        # the head symmetrises before reading, so replicate it exactly
        zz = z_out + z_out.transpose(1, 2)
        logits = self.disto_head(zz)                      # (B, N, N, bins)

        dev = self.device
        lens = batch.get("_lens", [logits.shape[1]])
        parts, acc, coll = {}, defaultdict(list), defaultdict(list)
        total = z_out.sum() * 0.0

        def item(key, bi, n):
            t = batch[key]
            return (t[bi, :n] if t.dim() == (3 if key == "token_xyz" else 2)
                    else t[:n]).to(dev)

        # The forward is batched for throughput, but every loss is evaluated at
        # each item's TRUE length - padded rows must never reach cdist or the
        # bin targets.
        for bi, n in enumerate(lens):
            lg = logits[bi, :n, :n]
            tm = item("token_mask", bi, n)
            if self.hparams.w_disto:
                ch = batch.get("chain_id")
                ch = ((ch[bi, :n] if ch.dim() == 2 else ch[:n]).to(dev)
                      if ch is not None else None)
                l, st = distogram_loss(lg, item("token_xyz", bi, n), tm,
                                       chain_id=ch,
                                       w_inter=self.hparams.w_inter,
                                       w_contact=self.hparams.w_contact)
                acc["disto"].append(l)
                for k, v in st.items():
                    coll[k].append(v)
            # Computed even at weight 0, because `pocket_recall` is the metric
            # the pocket-weight sweep is judged on and a w_pocket=0 CONTROL has
            # to report it too. It is cheap (a soft-min over ligand tokens, no
            # denoiser), so the only cost of always computing it is that phase-1
            # runs now log two extra numbers.
            if self.hparams.w_pocket or self.hparams.pocket_stats:
                l, st = pocket_loss(lg, item("lig_nearest", bi, n),
                                    item("is_protein", bi, n),
                                    item("is_ligand", bi, n), tm)
                if self.hparams.w_pocket:
                    acc["pocket"].append(l)
                else:
                    coll["pocket_loss_unweighted"].append(l.detach())
                for k, v in st.items():
                    coll[k].append(v)
        for k, v in acc.items():
            parts[k] = torch.stack(v).mean()
            total = total + getattr(self.hparams, f"w_{k}") * parts[k]
        stats = {k: torch.stack(v).mean() for k, v in coll.items()}

        # The expensive branch. Skipped completely at weight 0 — no denoiser is
        # even constructed, which is what makes phase 1 cheap.
        if self.hparams.w_diffusion:
            self._ensure_denoiser()
            feats = batch.get("feats")
            if feats is None:
                # rows without ground truth are dropped at dataset construction,
                # so this should not happen; skip the term rather than abort a
                # run, and make the skip visible.
                self._no_feats = getattr(self, "_no_feats", 0) + 1
                if self._no_feats <= 3:
                    print(f"  ! no feats for {batch.get('complex_id')} — "
                          f"diffusion term skipped")
                return total, parts, stats
            # The featuriser returns UNBATCHED tensors (the inference data
            # module normally adds the batch dim via the default collate, and
            # ours passes the item through untouched at batch size 1). Every
            # downstream module indexes a leading batch axis, so add it here.
            feats = {k: (v.to(self.device).unsqueeze(0) if torch.is_tensor(v)
                         else v)
                     for k, v in feats.items()}
            coords = feats["coords"]
            if coords.dim() == 4:
                B, K, Lc = coords.shape[:3]
                coords = coords.reshape(B * K, Lc, 3)
            mult = self.hparams.diffusion_multiplicity
            feats["coords"] = coords.repeat_interleave(
                max(mult // max(coords.shape[0], 1), 1), 0)
            rel = self.rel_pos(feats)
            q, c, to_keys, aeb, adb, ttb = self.diffusion_conditioning(
                s_trunk=s_out, z_trunk=z_out,
                relative_position_encoding=rel, feats=feats)
            cond = {"q": q, "c": c, "to_keys": to_keys, "atom_enc_bias": aeb,
                    "atom_dec_bias": adb, "token_trans_bias": ttb}
            si = batch["s_inputs"].to(self.device).float()
            if si.dim() == 2:                 # unbatched item straight from collate
                si = si.unsqueeze(0)
            with torch.autocast("cuda", enabled=False):
                out = self.structure_module(
                    s_trunk=s_out.float(),
                    s_inputs=si,
                    feats=feats, multiplicity=mult,
                    diffusion_conditioning=cond)
                dl = self.structure_module.compute_loss(
                    feats, out, multiplicity=mult)
            parts["diffusion"] = dl["loss"]
            total = total + self.hparams.w_diffusion * dl["loss"]
        return total, parts, stats

    def training_step(self, batch, _):
        total, parts, stats = self._losses(batch, train=True)
        self.log("train/loss", total, batch_size=1, prog_bar=True)
        for k, v in parts.items():
            self.log(f"train/{k}", v, batch_size=1)
        for k, v in stats.items():
            self.log(f"train/{k}", v, batch_size=1)
        for k, v in self.adapter.gate_stats().items():
            self.log(f"gate/{k}", v, batch_size=1, prog_bar=(k == "g_z"))
        return total

    def validation_step(self, batch, _, dataloader_idx=0):
        with torch.no_grad():
            total, parts, stats = self._losses(batch, train=False)
        tag = "held" if batch["cache_group"] == "eval" else "seen"
        self.log(f"val/{tag}_loss", total, batch_size=1, add_dataloader_idx=False)
        # individual terms, so early stopping can watch the diffusion loss —
        # the held-out value of the SAME objective, rather than the distogram
        # probe whose gains did not transfer to structure in gate C
        for k, v in parts.items():
            self.log(f"val/{tag}_{k}", v, batch_size=1, add_dataloader_idx=False)
        for k, v in stats.items():
            self.log(f"val/{tag}_{k}", v, batch_size=1, add_dataloader_idx=False)
        self._val_rows.append({
            "complex_id": batch["complex_id"], "group": batch["cache_group"],
            "role": batch["role"], "tag": tag, "loss": float(total),
            **{k: float(v) for k, v in stats.items()}})

    def on_after_backward(self):
        """Fail loudly if the adapter is not receiving gradient.

        Checked once, on the first backward. An adapter stuck at exact identity
        still produces perfectly reasonable-looking losses - it is the frozen
        backbone - so nothing downstream complains and a whole run is wasted.
        That is exactly what happened to the first nocrop_a attempt.
        """
        if getattr(self, "_grad_checked", False):
            return
        self._grad_checked = True
        tot = sum(float((p.grad ** 2).sum())
                  for p in self.adapter.parameters()
                  if p.requires_grad and p.grad is not None)
        n_none = sum(1 for p in self.adapter.parameters()
                     if p.requires_grad and p.grad is None)
        if tot == 0.0:
            raise RuntimeError(
                f"adapter received ZERO gradient on the first backward "
                f"({n_none} params with grad=None). With "
                f"--activation-checkpointing this means boltz's reentrant "
                f"checkpoint dropped it; without it, the loss is disconnected "
                f"from the adapter. Refusing to train an identity.")
        print(f"[grad check] adapter grad norm on first backward "
              f"{tot ** 0.5:.4e}  ({n_none} params still None)")

    def on_validation_epoch_start(self):
        """Freeze the noise so the diffusion validation loss is comparable.

        The diffusion term samples a fresh sigma and fresh noise every forward,
        so the same weights score differently each validation. That is fine as a
        training signal and useless as an early-stopping monitor. Seeding here
        (and restoring afterwards, so the training stream is untouched) makes
        successive validations differ only by the model.
        """
        self._rng_state = torch.get_rng_state()
        if torch.cuda.is_available():
            self._rng_state_cuda = torch.cuda.get_rng_state_all()
        torch.manual_seed(20260810)

    def on_validation_epoch_end(self):
        # The memorisation detector: contact recall must rise on HELD-OUT pairs,
        # not only on the ones being trained. Rising on `seen` alone means the
        # adapter is memorising protein pairs, which is exactly the shortcut the
        # data cannot prevent (arrangement is pair-determined, measured).
        for key in ("contact_recall", "contact_recall_inter"):
            sub = defaultdict(list)
            for r in self._val_rows:
                if key in r:
                    sub[r["tag"]].append(r[key])
            for tag, v in sub.items():
                self.log(f"val/{tag}_{key}_mean", float(np.mean(v)))
        by = defaultdict(list)
        for r in self._val_rows:
            if "contact_recall_inter" in r:
                by[r["tag"]].append(r["contact_recall_inter"])
        if "held" in by and "seen" in by:
            self.log("val/generalisation_gap",
                     float(np.mean(by["seen"]) - np.mean(by["held"])))
        if self.trainer.log_dir:
            p = Path(self.trainer.log_dir) / f"val_ep{self.current_epoch}.jsonl"
            with p.open("w", encoding="utf-8") as f:
                for r in self._val_rows:
                    f.write(json.dumps(r) + "\n")
        self._val_rows = []
        if getattr(self, "_rng_state", None) is not None:
            torch.set_rng_state(self._rng_state)
            if torch.cuda.is_available() and getattr(self, "_rng_state_cuda", None):
                torch.cuda.set_rng_state_all(self._rng_state_cuda)
            self._rng_state = None

    # ------------------------------------------------------------ optimiser
    def configure_optimizers(self):
        # Weight decay on the gates would be a slow pull toward zero — toward the
        # frozen backbone — applied every step regardless of the loss, and the
        # gates are the one parameter whose *value* is a measurement we want to
        # read. Same for LayerNorm weights and biases, where decay is standard
        # practice to omit. Only the 2-D projection weights are decayed.
        decay, no_decay = [], []
        for n, p in self.adapter.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if (p.ndim < 2 or n.startswith("g_")) else decay).append(p)
        groups = [{"params": decay, "lr": self.hparams.lr,
                   "weight_decay": self.hparams.wd},
                  {"params": no_decay, "lr": self.hparams.lr,
                   "weight_decay": 0.0}]
        # identified by module type, not by a name substring: `".A" in n` would
        # also match any future parameter whose name happens to contain it
        # every trainable parameter of the wrapper, not just A and B: the
        # sigma-conditioned variant also owns `sigma_mlp`, which the old
        # `(m.A, m.B)` tuple silently excluded. The frozen base has
        # requires_grad=False, so this filter picks up exactly the new tensors.
        lora_ps = [q for m in self.modules() if isinstance(m, LoRALinear)
                   for q in m.parameters() if q.requires_grad]
        if lora_ps:
            groups.append({"params": lora_ps,
                           "lr": self.hparams.lora_lr or self.hparams.lr,
                           "weight_decay": 0.0})
            print(f"[optim] {len(lora_ps)} LoRA tensors "
                  f"({sum(q.numel() for q in lora_ps):,} params) at lr "
                  f"{self.hparams.lora_lr or self.hparams.lr}")
        elif self.hparams.lora:
            raise RuntimeError(
                "--lora was requested but no LoRALinear parameters reached the "
                "optimizer. The denoiser must be attached before "
                "configure_optimizers() runs; see setup().")
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))

        warm, total = self.hparams.warmup, self.hparams.max_steps

        def lr_lambda(step):
            if step < warm:
                return (step + 1) / max(warm, 1)
            t = (step - warm) / max(total - warm, 1)
            return 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))

        return {"optimizer": opt,
                "lr_scheduler": {
                    "scheduler": torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda),
                    "interval": "step"}}


# ---------------------------------------------------------------------- CLI
def build(args):
    feat = None
    if args.w_diffusion:
        if not args.boltz_processed:
            raise SystemExit(
                "--w-diffusion > 0 needs --boltz-processed (build it with "
                "scripts_train/build_processed.py, then write ground truth "
                "into it with scripts_train/fill_gt_coords.py)")
        # Cropping IS supported with the diffusion loss: the featuriser is
        # given the same token selection that sliced the cached z, and boltz
        # crops before featurising so every index map is rebuilt rather than
        # remapped. Verified on 2A06 (603 -> 384 tokens, 4512 -> 2752 atoms,
        # returned indices identical to the requested set).
        if args.batch != 1:
            raise SystemExit("--batch must be 1 when --w-diffusion > 0; "
                             "raise --accum instead")
        feat = BoltzFeaturiser(Path(args.boltz_processed), args.mol_dir)

    tr = CachedTrunkDataset(
        args.cache_dir, args.target_dir, args.jsonl,
        groups=tuple(args.groups.split(",")),
        lig_classes=tuple(args.lig_classes.split(",")) if args.lig_classes else (),
        crop=args.crop, max_tokens=args.max_tokens, seed=args.seed,
        feats_dir=args.feats_dir, featuriser=feat)
    # dev ONLY — mgbench88 is the final scorecard and is not looked at during
    # training. Selecting a checkpoint on it would be model selection on the
    # test set, the same leakage the data curation went to lengths to avoid.
    # ...and read from its own manifest: a curated training manifest such as
    # `sweep_set.jsonl` deliberately contains no eval rows, so pointing both at
    # `--jsonl` silently yields an empty dev set and early stopping falls back
    # to `seen`, which is a slice of the training pool and cannot detect
    # overfitting at all.
    va = CachedTrunkDataset(
        args.cache_dir, args.target_dir, args.val_jsonl or args.jsonl,
        groups=("eval",), lig_classes=(), roles=("dev",), crop=None,
        max_tokens=args.max_tokens, feats_dir=args.feats_dir, featuriser=feat)
    # a slice of the training pool, uncropped, to read the generalisation gap
    seen = CachedTrunkDataset(
        args.cache_dir, args.target_dir, args.jsonl,
        groups=tuple(args.groups.split(",")),
        lig_classes=tuple(args.lig_classes.split(",")) if args.lig_classes else (),
        crop=None, max_tokens=args.max_tokens, feats_dir=args.feats_dir,
        featuriser=feat)
    seen.rows = seen.rows[: args.n_seen_val]
    print(f"train {len(tr)}   val(held) {len(va)}   val(seen) {len(seen)}")
    if len(va) == 0 and not args.allow_no_dev:
        raise SystemExit(
            "no held-out dev rows found — early stopping would fall back to "
            "`seen`, a slice of the training pool, so the run cannot detect "
            "overfitting and depth comparisons would be meaningless. Pass "
            "--val-jsonl pointing at a manifest with role=dev rows, or "
            "--allow-no-dev to proceed deliberately.")
    if len(tr) == 0:
        raise SystemExit("empty training set — check --groups / --lig-classes")
    from torch.utils.data import ConcatDataset
    val = ConcatDataset([va, seen])
    args._has_held = len(va) > 0
    def winit(wid):
        """Give every worker its own crop stream.

        `Module1Dataset` holds one `np.random.default_rng(seed)`, and workers are
        forked copies of it — without this, every worker draws the identical
        sequence of pocket centres, so the crop augmentation collapses to one
        stream shared across the pool. Offsetting by worker id and by the
        run seed keeps runs reproducible while making the streams independent.
        """
        info = torch.utils.data.get_worker_info()
        if info is not None:
            info.dataset.rng = np.random.default_rng(args.seed * 1000 + wid)

    # Sample per protein PAIR, not per row. Redundancy is severe and uneven —
    # in the sweep set 1,031 rows cover 500 pairs, and one PDB contributes 9
    # assembly copies of the same complex. Weighting each row by
    # 1/(rows in its pair) equalises pair exposure without discarding rows,
    # which matters because the copies are not identical (different crops,
    # slightly different coordinates) even though they carry the same signal.
    sampler = None
    if args.pair_balanced:
        from torch.utils.data import WeightedRandomSampler
        w = tr.pair_weights()
        sampler = WeightedRandomSampler(w, num_samples=len(tr), replacement=True,
                                        generator=torch.Generator().manual_seed(
                                            args.seed))
        print(f"pair-balanced sampling: {len(tr)} rows over "
              f"{len(set(r['_pair'] for r in tr.rows))} protein pairs")

    mk = lambda ds, sh, bs, sp=None: DataLoader(                   # noqa: E731
        ds, batch_size=bs, shuffle=sh and sp is None, sampler=sp,
        num_workers=args.workers,
        collate_fn=collate, pin_memory=True, drop_last=sh,
        worker_init_fn=winit if sh else None,
        persistent_workers=args.workers > 0)
    # validation is uncropped, where lengths genuinely vary -> batch 1
    return mk(tr, True, args.batch, sampler), mk(val, False, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--target-dir", type=Path, required=True)
    p.add_argument("--jsonl", type=Path, required=True)
    p.add_argument("--boltz-processed", type=Path, default=None,
                   help="dir from build_processed.py, with ground truth written "
                        "in by fill_gt_coords.py. Required when --w-diffusion>0")
    p.add_argument("--mol-dir", type=Path,
                   default=Path(os.environ.get("BOLTZ_CACHE", "checkpoints")) / "mols")
    p.add_argument("--val-jsonl", type=Path, default=None,
                   help="manifest holding the dev rows; defaults to --jsonl. "
                        "Required when --jsonl is a training-only manifest.")
    p.add_argument("--pair-balanced", action="store_true", default=True,
                   help="weight each row by 1/(rows sharing its protein pair); "
                        "on by default because same-pair rows carry near-identical "
                        "structure (92.7%% differ by under 1 A)")
    p.add_argument("--no-pair-balanced", dest="pair_balanced",
                   action="store_false")
    p.add_argument("--no-progress", action="store_true",
                   help="disable the tqdm bar; queued runs log to a file where "
                        "the carriage-return spam makes the log unreadable")
    p.add_argument("--adapter-ckpt", type=Path, default=None,
                   help="load trained adapter weights from a run checkpoint "
                        "before validating. Needed to score an already-trained "
                        "adapter under a DIFFERENT loss configuration, e.g. to "
                        "get a w_diffusion=0 run's held diffusion loss so the "
                        "runs share a comparison axis")
    p.add_argument("--eval-only", action="store_true",
                   help="run one full validation on the UNTRAINED model and "
                        "exit. A fresh Pairformer block is an exact identity "
                        "and the gate starts at 1.0, so this measures the "
                        "FROZEN backbone — the reference every depth is "
                        "compared against.")
    p.add_argument("--allow-no-dev", action="store_true",
                   help="proceed with no held-out dev set (early stopping then "
                        "runs on a slice of the training pool)")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--name", default="m1")
    # data selection
    p.add_argument("--groups", default="selected")
    p.add_argument("--lig-classes", default="glue_like",
                   help="comma list, or empty for all")
    p.add_argument("--crop", type=int, default=384)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--n-seen-val", type=int, default=64)
    # architecture
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--gate", default="scalar", choices=["scalar", "channel"])
    p.add_argument("--gate-init", type=float, default=1.0)
    p.add_argument("--lora", action="store_true")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-sigma-cond", action="store_true",
                   help="scale each LoRA update by g(log sigma) from a tiny "
                        "zero-init MLP, so the module is EXACTLY plain LoRA at "
                        "init and lora_sig is a strict superset of lora_r8. "
                        "Motivated by EXP-11: our failure is decided at high "
                        "sigma while the adapter's gains sat at low sigma")
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--lora-lr", type=float, default=None)
    p.add_argument("--activation-checkpointing", action="store_true")
    # losses
    p.add_argument("--w-disto", type=float, default=1.0)
    p.add_argument("--w-pocket", type=float, default=0.0)
    p.add_argument("--pocket-stats", action="store_true",
                   help="log pocket_mae / pocket_recall even when --w-pocket is "
                        "0. Required for the w_pocket=0 control of the pocket "
                        "sweep: without it the control reports no pocket metric "
                        "and there is nothing to compare against")
    # Interface reweighting inside the distogram loss. At N=522 a complex has
    # ~272k token pairs and a median of 43 inter-chain contacts (0.02%), so a
    # flat mean drowns the only signal we care about. Set both to 0 to recover
    # the plain loss as an ablation control.
    p.add_argument("--w-inter", type=float, default=4.0,
                   help="upweight inter-chain pairs (the interface region)")
    p.add_argument("--w-contact", type=float, default=8.0,
                   help="further upweight pairs whose true distance < 8 A")
    p.add_argument("--w-diffusion", type=float, default=0.0)
    p.add_argument("--feats-dir", type=Path, default=None)
    p.add_argument("--diffusion-multiplicity", type=int, default=16)
    # schedule
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--max-steps", type=int, default=8000,
                   help="also the cosine horizon; keep it near the expected "
                        "useful length or the LR never actually decays")
    p.add_argument("--batch", type=int, default=4,
                   help="with a fixed --crop most examples become exactly "
                        "`crop` tokens, so padding waste is small and batching "
                        "amortises the launch overhead that dominates a step")
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--min-delta", type=float, default=3e-3,
                   help="improvement threshold for a MAXIMISED monitor")
    p.add_argument("--min-delta-loss", type=float, default=2e-3,
                   help="improvement threshold for a MINIMISED monitor. "
                        "Provisional: the diffusion validation loss sits near "
                        "0.27, so this is ~0.7% relative, comparable to the "
                        "3e-3 used on a recall near 0.70")
    p.add_argument("--monitor", default="auto",
                   help='"auto" (diffusion when --w-diffusion>0, else '
                        'contact_recall_inter_mean), or an explicit key such '
                        'as "diffusion" / "contact_recall_inter_mean" / "loss"')
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--precision", default="bf16-mixed")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--devices", type=int, default=1)
    args = p.parse_args()

    L.seed_everything(args.seed)
    train_dl, val_dl = build(args)
    model = Module1(
        ckpt=args.ckpt, blocks=args.blocks, gate=args.gate,
        gate_init=args.gate_init, lr=args.lr, wd=args.wd, warmup=args.warmup,
        max_steps=args.max_steps, w_disto=args.w_disto,
        w_pocket=args.w_pocket, w_diffusion=args.w_diffusion,
        pocket_stats=args.pocket_stats,
        w_inter=args.w_inter, w_contact=args.w_contact,
        lora=args.lora, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        lora_sigma_cond=args.lora_sigma_cond,
        lora_lr=args.lora_lr,
        diffusion_multiplicity=args.diffusion_multiplicity,
        activation_checkpointing=args.activation_checkpointing)
    n = sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)
    print(f"trainable parameters: {n/1e6:.2f}M  "
          f"({args.blocks} Pairformer blocks, gate={args.gate})")

    # Early stopping must watch HELD-OUT recall: ~73-75% of training rows are
    # already reproduced by the frozen backbone, so training loss starts near its
    # floor and says almost nothing, and `seen` recall rises under memorisation.
    # Inter-chain recall, not overall. Intra-chain contacts are mostly sequence
    # neighbours and are trivially correct, which inflates the overall figure;
    # the probe that measured Spearman 0.86 against DockQ used inter-chain
    # contacts only, so this is its direct analogue.
    tag = "held" if getattr(args, "_has_held", True) else "seen"
    if args.monitor == "auto":
        # with the diffusion loss on, the distogram recall is no longer a proxy
        # for what is being optimised — gate C measured +0.146 on it against
        # p=0.43 on structure — so watch the diffusion loss itself
        key = "diffusion" if args.w_diffusion else "contact_recall_inter_mean"
    else:
        key = args.monitor
    monitor = f"val/{tag}_{key}"
    mode = "min" if ("loss" in key or key == "diffusion") else "max"
    md = args.min_delta if mode == "max" else args.min_delta_loss
    print(f"early stopping / checkpoint monitor: {monitor}  "
          f"(mode={mode}, min_delta={md})")

    logger = CSVLogger(args.out, name=args.name)
    cbs = [
        LearningRateMonitor(logging_interval="step"),
        ModelCheckpoint(dirpath=Path(logger.log_dir) / "ckpt",
                        monitor=monitor, mode=mode,
                        save_top_k=3, save_last=True,
                        filename="step{step}", auto_insert_metric_name=False),
        # min_delta must sit above the noise floor. Per-complex contact recall
        # has std ~0.4, so over ~230 dev complexes the standard error is ~0.026;
        # anything under a few thousandths is noise and would stop the run from
        # ever terminating.
        EarlyStopping(monitor=monitor, mode=mode, patience=args.patience,
                      min_delta=md, verbose=True),
    ]
    trainer = L.Trainer(
        max_steps=args.max_steps, accelerator="gpu", devices=args.devices,
        precision=args.precision, logger=logger, callbacks=cbs,
        accumulate_grad_batches=args.accum, gradient_clip_val=args.clip,
        val_check_interval=args.val_every, check_val_every_n_epoch=None,
        log_every_n_steps=25, num_sanity_val_steps=2,
        enable_progress_bar=not args.no_progress)
    (Path(logger.log_dir)).mkdir(parents=True, exist_ok=True)
    (Path(logger.log_dir) / "args.json").write_text(
        json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))
    if args.adapter_ckpt:
        sd = torch.load(args.adapter_ckpt, map_location="cpu",
                        weights_only=False)
        sd = sd.get("state_dict", sd)
        a = {k[len("adapter."):]: v for k, v in sd.items()
             if k.startswith("adapter.")}
        missing, unexpected = model.adapter.load_state_dict(a, strict=False)
        if missing or unexpected:
            raise SystemExit(f"adapter state_dict mismatch: missing="
                             f"{list(missing)[:4]} unexpected={list(unexpected)[:4]}")
        print(f"loaded adapter from {args.adapter_ckpt}  "
              f"g_z={float(model.adapter.g_z.mean()):.4f} "
              f"g_s={float(model.adapter.g_s.mean()):.4f}")

    if args.eval_only:
        trainer.validate(model, val_dl)
        print("frozen baseline -> " + str(logger.log_dir))
        return
    trainer.fit(model, train_dl, val_dl)
    print(f"\nlogs, per-complex validation dumps and checkpoints -> {logger.log_dir}")


if __name__ == "__main__":
    main()

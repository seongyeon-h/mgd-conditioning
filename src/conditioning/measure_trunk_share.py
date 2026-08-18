#!/usr/bin/env python
"""Decide caching vs recompute: measure what fraction of a training step the
frozen trunk actually costs.

    trunk share = t_trunk / (t_trunk + t_step)

        > 70%  caching pays for itself -> find the storage
        30-70% judgement call
        < 30%  don't cache -> recompute the trunk every step, 0 storage

t_trunk is the frozen forward (no grad, 64 Pairformer blocks, O(N^3)).
t_step  is everything the adapter path costs: latent adapter forward, diffusion
        conditioning, AtomDiffusion forward AND backward.

Labels are irrelevant for timing, so the featurizer's own `coords` are reused as
a surrogate target — the tensor shapes and therefore the compute are identical.

    python measure_trunk_share.py --root . --blocks 1 --reps 3
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics as st
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch


def build_yaml(row, msa_dir: Path, dst: Path):
    lines = ["sequences:"]
    for e in row["sequences"]:
        if "protein" not in e:
            continue
        msa = (msa_dir / Path(e["protein"]["msa"]).name).resolve().as_posix()
        lines += ["    - protein:",
                  f"        id: {e['protein']['id']}",
                  f"        sequence: {e['protein']['sequence']}",
                  f"        msa: {msa}"]
    for e in row["sequences"]:
        if "ligand" in e:
            lines += ["    - ligand:",
                      f"        id: {e['ligand']['id']}",
                      f"        smiles: '{e['ligand']['smiles']}'"]
    dst.write_text("\n".join(lines) + "\n")


def cuda_time(fn, reps, warmup=1):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return st.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path.home() / ".boltz")
    ap.add_argument("--blocks", type=int, default=1, help="adapter Pairformer blocks")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--recycling", type=int, default=3)
    ap.add_argument("--multiplicity", type=int, default=16,
                    help="diffusion_multiplicity, stock config uses 16")
    ap.add_argument("--bf16", action="store_true",
                    help="autocast bf16, matching boltz inference "
                         "(main.py:1262 precision='bf16-mixed'). fp32 without it")
    args = ap.parse_args()
    # nullcontext, NOT enable_grad — the trunk runs inside no_grad and
    # enable_grad would silently switch gradient tracking back on.
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if args.bf16 \
        else nullcontext
    print(f"precision: {'bf16-mixed' if args.bf16 else 'fp32'}")

    data = args.root / "data"
    msa_dir = data / "msa"
    rows = [json.loads(l) for l in
            (data / "boltz_cache_input" / "cache_input.jsonl").open(encoding="utf-8")]
    rows = [r for r in rows if (data / "bench_ids.json").exists() is False or True]
    ids = json.loads((data / "bench_ids.json").read_text())
    sel = [r for r in rows if r["complex_id"] in set(ids)]
    sel.sort(key=lambda r: r["n_tokens"])
    print(f"benchmark complexes: {[(r['complex_id'], r['n_tokens']) for r in sel]}")

    from boltz.main import (BoltzProcessedInput, BoltzSteeringParams,
                            Boltz2DiffusionParams, MSAModuleArgs,
                            PairformerArgsV2, process_inputs, download_boltz2)
    from boltz.data.types import Manifest
    from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
    from boltz.model.models.boltz2 import Boltz2
    from boltz.model.layers.pairformer import PairformerModule
    from rdkit import Chem
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)

    args.cache.mkdir(parents=True, exist_ok=True)
    download_boltz2(args.cache)

    work = data / "_share_work"
    shutil.rmtree(work, ignore_errors=True)
    (work / "yaml").mkdir(parents=True)
    for r in sel:
        build_yaml(r, msa_dir, work / "yaml" / f"{r['complex_id']}.yaml")

    print("preprocessing ...", flush=True)
    out_dir = work / "processed"
    process_inputs(data=sorted((work / "yaml").glob("*.yaml")), out_dir=out_dir,
                   ccd_path=args.cache / "ccd.pkl", mol_dir=args.cache / "mols",
                   msa_server_url="", msa_pairing_strategy="greedy",
                   use_msa_server=False, boltz2=True, preprocessing_threads=8)
    pdir = out_dir / "processed"
    manifest = Manifest.load(pdir / "manifest.json")
    processed = BoltzProcessedInput(
        manifest=manifest, targets_dir=pdir / "structures", msa_dir=pdir / "msa",
        constraints_dir=(pdir / "constraints") if (pdir / "constraints").exists() else None,
        template_dir=(pdir / "templates") if (pdir / "templates").exists() else None,
        extra_mols_dir=(pdir / "mols") if (pdir / "mols").exists() else None)
    dm = Boltz2InferenceDataModule(
        manifest=processed.manifest, target_dir=processed.targets_dir,
        msa_dir=processed.msa_dir, mol_dir=args.cache / "mols", num_workers=2,
        constraints_dir=processed.constraints_dir,
        template_dir=processed.template_dir,
        extra_mols_dir=processed.extra_mols_dir)

    model = Boltz2.load_from_checkpoint(
        args.cache / "boltz2_conf.ckpt", strict=True, map_location="cpu",
        predict_args={"recycling_steps": args.recycling, "sampling_steps": 1,
                      "diffusion_samples": 1, "max_parallel_samples": 1,
                      "write_confidence_summary": False, "write_full_pae": False,
                      "write_full_pde": False},
        diffusion_process_args=asdict(Boltz2DiffusionParams()),
        ema=False, use_kernels=False,
        pairformer_args=asdict(PairformerArgsV2()),
        msa_args=asdict(MSAModuleArgs(use_paired_feature=True)),
        steering_args=asdict(BoltzSteeringParams()))
    dev = "cuda"
    model = model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    pf_args = asdict(PairformerArgsV2())
    pf_args["num_blocks"] = args.blocks
    adapter = PairformerModule(model.token_s if hasattr(model, "token_s") else 384,
                               128, **{k: v for k, v in pf_args.items()
                                       if k != "num_blocks"},
                               num_blocks=args.blocks).to(dev).train()
    n_ad = sum(p.numel() for p in adapter.parameters())
    print(f"adapter: {args.blocks} Pairformer block(s), {n_ad/1e6:.1f}M params")

    grab, calls = {}, {"n": 0}
    n_pf = args.recycling + 1

    class Done(Exception):
        pass

    def on_embed(_m, _i, out):
        grab["s_inputs"] = out.detach()

    def on_pf(_m, _i, out):
        calls["n"] += 1
        if calls["n"] >= n_pf:
            grab["s"], grab["z"] = out[0].detach(), out[1].detach()
            raise Done
    h1 = model.input_embedder.register_forward_hook(on_embed)
    h2 = model.pairformer_module.register_forward_hook(on_pf)

    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-4)
    results = []
    dl = dm.predict_dataloader()
    order = [r.id for r in manifest.records]

    for k, batch in enumerate(dl):
        cid = order[k]
        row = next(r for r in sel if r["complex_id"] == cid)
        batch = {kk: (v.to(dev) if torch.is_tensor(v) else v)
                 for kk, v in batch.items()}

        # ---------------- t_trunk : frozen forward, no grad
        def trunk():
            grab.clear(); calls["n"] = 0
            with torch.no_grad(), amp():
                try:
                    model(batch, recycling_steps=args.recycling,
                          num_sampling_steps=1, diffusion_samples=1)
                except Done:
                    pass
        try:
            t_trunk = cuda_time(trunk, args.reps)
        except Exception as e:                                  # noqa: BLE001
            print(f"  ! {cid}: trunk failed {type(e).__name__}: {e}")
            continue
        if "z" not in grab:
            print(f"  ! {cid}: trunk output not captured")
            continue
        N = grab["z"].shape[1]
        s0, z0, si = grab["s"].clone(), grab["z"].clone(), grab["s_inputs"].clone()

        # ---------------- t_step : adapter + conditioning + diffusion fwd/bwd
        mask = batch["token_pad_mask"].float()
        pair_mask = mask[:, :, None] * mask[:, None, :]
        feats = dict(batch)
        coords = feats["coords"]
        if coords.dim() == 4:
            B, K, L = coords.shape[:3]
            coords = coords.reshape(B * K, L, 3)
        feats["coords"] = coords.repeat_interleave(
            max(args.multiplicity // max(coords.shape[0], 1), 1), 0)

        def make_step(mult):
            base = feats["coords"]
            n_rep = max(mult // max(coords.shape[0], 1), 1)

            def step():
                opt.zero_grad(set_to_none=True)
                feats["coords"] = coords.repeat_interleave(n_rep, 0)
                with amp():
                    s, z = adapter(s0.clone(), z0.clone(), mask=mask,
                                   pair_mask=pair_mask, use_kernels=False)
                    rel = model.rel_pos(feats)
                    q, c, to_keys, aeb, adb, ttb = model.diffusion_conditioning(
                        s_trunk=s, z_trunk=z, relative_position_encoding=rel,
                        feats=feats)
                cond = {"q": q, "c": c, "to_keys": to_keys,
                        "atom_enc_bias": aeb, "atom_dec_bias": adb,
                        "token_trans_bias": ttb}
                with torch.autocast("cuda", enabled=False):
                    out = model.structure_module(
                        s_trunk=s.float(), s_inputs=si.float(), feats=feats,
                        multiplicity=mult, diffusion_conditioning=cond)
                    loss = ((out["denoised_atom_coords"]
                             - out["aligned_true_atom_coords"]) ** 2).mean()
                loss.backward()
                opt.step()
            del base
            return step

        # A100-40GB can OOM at multiplicity 16 on the largest complexes; step down
        # and record what was actually used so the numbers stay interpretable.
        t_step, mult_used = None, None
        for mult in [m for m in (args.multiplicity, 8, 4, 2, 1)
                     if m <= args.multiplicity]:
            try:
                t_step = cuda_time(make_step(mult), args.reps)
                mult_used = mult
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"    (OOM at multiplicity={mult}, stepping down)")
            except Exception as e:                              # noqa: BLE001
                print(f"  ! {cid} (N={N}): step failed {type(e).__name__}: {e}")
                break
        if t_step is None:
            continue

        share = t_trunk / (t_trunk + t_step)
        mb = N * N * 128 * 2 / 1e6
        results.append((cid, N, t_trunk, t_step, share, mb, mult_used))
        flag = "" if mult_used == args.multiplicity else f"  [mult={mult_used}]"
        print(f"  {cid:22s} N={N:4d}  trunk={t_trunk:6.3f}s  step={t_step:6.3f}s  "
              f"trunk share={100*share:5.1f}%   z={mb:6.1f}MB{flag}", flush=True)
        torch.cuda.empty_cache()

    h1.remove(); h2.remove()
    shutil.rmtree(work, ignore_errors=True)

    if not results:
        print("\nno measurements — see errors above")
        return
    print()
    print("=" * 78)
    print(f"{'N':>6} {'trunk(s)':>9} {'step(s)':>9} {'trunk share':>12} "
          f"{'z MB':>8} {'mult':>5}")
    print("-" * 78)
    for cid, N, tt, ts, sh, mb, mu in results:
        print(f"{N:>6} {tt:>9.3f} {ts:>9.3f} {100*sh:>11.1f}% {mb:>8.1f} {mu:>5}")
    shares = [r[4] for r in results]
    med = st.median(shares)
    print("-" * 78)
    print(f"[A] matched-N trunk share (median) = {100*med:.1f}%")

    # [B] The curriculum-realistic number. Training runs 70% of its steps at a
    # 384 crop, but an uncached trunk must still be recomputed at the complex's
    # FULL N — the trunk cannot be cropped without changing z (triangle ops sum
    # over all k). So the ratio that actually decides caching pairs full-N trunk
    # cost against 384-crop step cost. Matched-N comparison understates it.
    small = min(results, key=lambda r: abs(r[1] - 384))
    ts384 = small[3]
    print(f"[B] curriculum-realistic (step cost taken at N={small[1]} "
          f"= {ts384:.3f}s, the 384-crop regime):")
    for cid, N, tt, ts, sh, mb, mu in results:
        s2 = tt / (tt + ts384)
        print(f"      full-N {N:4d} trunk {tt:6.3f}s  vs  384-step {ts384:6.3f}s"
              f"   -> {100*s2:5.1f}%")
    med_b = st.median([r[2] / (r[2] + ts384) for r in results])
    print(f"    median = {100*med_b:.1f}%")

    print("-" * 78)
    decide = max(med, med_b)
    verdict = ("CACHE — the trunk dominates, find the storage" if decide > 0.70 else
               "JUDGEMENT CALL — weigh storage against speed" if decide > 0.30 else
               "DO NOT CACHE — recompute the trunk, 0 storage needed")
    print(f"=> decide on {100*decide:.1f}%  :  {verdict}")
    json.dump({"matched_median": med, "curriculum_median": med_b,
               "step_at_384": ts384,
               "rows": [{"complex_id": c, "N": n, "t_trunk": tt, "t_step": ts,
                         "share": sh, "z_MB": mb, "multiplicity": mu}
                        for c, n, tt, ts, sh, mb, mu in results]},
              (data / "trunk_share.json").open("w"), indent=1)
    print(f"\nsaved -> {data/'trunk_share.json'}")


if __name__ == "__main__":
    main()

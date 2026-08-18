#!/usr/bin/env python
"""Run Boltz-2 diffusion sampling from CACHED trunk features and write CIFs.

This is the other half of the cached-training path, and running it now does two
jobs at once: it produces the vanilla-backbone structures for the failure-mode
analysis, and it proves the cache actually round-trips through disk. If the
cached (s_inputs, s, z) were wrong, the structures would be garbage and we would
find out here rather than after a training run.

Mirrors the inference branch of boltz2.py:514-541 exactly:
    rel_pos -> diffusion_conditioning -> structure_module.sample
with autocast disabled around sample(), as the model itself does.

    python denoise_from_cache.py --root . --cache-dir trunk_cache \
        --cache ~/.boltz --samples 5 --steps 200 --shard 0/4
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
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


def load_cached(path: Path, dev):
    """Undo the int16-view bf16 packing written by cache_trunk.py."""
    d = np.load(path)
    dtype = str(d["_dtype"][0]) if "_dtype" in d else "bf16"
    out = {}
    for k in ("s_inputs", "s", "z"):
        a = d[k]
        t = (torch.from_numpy(a).view(torch.bfloat16) if dtype == "bf16"
             else torch.from_numpy(a))
        out[k] = t.to(dev).float().unsqueeze(0)      # add batch dim
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True,
                    help="where cache_trunk.py wrote the npz files")
    ap.add_argument("--cache", type=Path, default=Path.home() / ".boltz")
    ap.add_argument("--jsonl", default="pilot/pilot_cache_input.jsonl")
    ap.add_argument("--msa-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--shard", default=None, help="i/N")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    data = args.root / "data"
    msa_dir = args.msa_dir or (data / "msa")
    out_dir = args.out or (data / "pilot" / "preds")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in (data / args.jsonl).open(encoding="utf-8")]
    rows = [r for r in rows if (args.cache_dir / f"{r['complex_id']}.npz").exists()]
    print(f"complexes with a cached trunk: {len(rows)}")
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        rows = [r for k, r in enumerate(rows) if k % n == i]
        print(f"  shard {args.shard}: {len(rows)}")
    rows = [r for r in rows
            if not (out_dir / f"{r['complex_id']}_model_0.cif").exists()]
    if args.limit:
        rows = rows[:args.limit]
    print(f"  to run: {len(rows)}")
    if not rows:
        return

    from boltz.main import (BoltzProcessedInput, BoltzSteeringParams,
                            Boltz2DiffusionParams, MSAModuleArgs,
                            PairformerArgsV2, process_inputs, download_boltz2)
    from boltz.data.types import Manifest
    from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
    from boltz.data.write.writer import BoltzWriter
    from boltz.model.models.boltz2 import Boltz2
    from rdkit import Chem
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)

    download_boltz2(args.cache)

    work = data / f"_denoise_work_{(args.shard or '0-1').replace('/', '-')}"
    shutil.rmtree(work, ignore_errors=True)
    (work / "yaml").mkdir(parents=True)
    for r in rows:
        build_yaml(r, msa_dir, work / "yaml" / f"{r['complex_id']}.yaml")

    print("preprocessing ...", flush=True)
    pout = work / "processed"
    process_inputs(data=sorted((work / "yaml").glob("*.yaml")), out_dir=pout,
                   ccd_path=args.cache / "ccd.pkl", mol_dir=args.cache / "mols",
                   msa_server_url="", msa_pairing_strategy="greedy",
                   use_msa_server=False, boltz2=True, preprocessing_threads=8)
    pdir = pout / "processed"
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
        predict_args={"recycling_steps": 3, "sampling_steps": args.steps,
                      "diffusion_samples": args.samples,
                      "max_parallel_samples": args.samples,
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

    writer = BoltzWriter(data_dir=str(processed.targets_dir),
                         output_dir=str(out_dir), output_format="mmcif",
                         boltz2=True)

    ids = [r.id for r in manifest.records]
    expect = {r["complex_id"]: r["n_tokens"] for r in rows}
    ok = fail = 0
    t0 = time.time()
    for k, batch in enumerate(dm.predict_dataloader()):
        cid = ids[k] if k < len(ids) else f"idx{k}"
        try:
            cached = load_cached(args.cache_dir / f"{cid}.npz", dev)
        except Exception as e:                                  # noqa: BLE001
            print(f"  ! {cid}: cache load failed {type(e).__name__}: {e}")
            fail += 1
            continue
        batch = {kk: (v.to(dev) if torch.is_tensor(v) else v)
                 for kk, v in batch.items()}

        # The dataset silently substitutes item 0 when tokenisation throws, so
        # a token-count mismatch means the features belong to another complex.
        n_tok = int(batch["token_pad_mask"].shape[1])
        want = expect.get(cid)
        if want is not None and abs(n_tok - want) > max(8, 0.1 * want):
            print(f"  ! {cid}: token count {n_tok} != expected ~{want}, skipping")
            fail += 1
            continue
        if cached["z"].shape[1] != n_tok:
            print(f"  ! {cid}: cached z has {cached['z'].shape[1]} tokens, "
                  f"feats have {n_tok} — cache/featurizer mismatch, skipping")
            fail += 1
            continue

        try:
            with torch.no_grad():
                rel = model.rel_pos(batch)
                q, c, to_keys, aeb, adb, ttb = model.diffusion_conditioning(
                    s_trunk=cached["s"], z_trunk=cached["z"],
                    relative_position_encoding=rel, feats=batch)
                cond = {"q": q, "c": c, "to_keys": to_keys,
                        "atom_enc_bias": aeb, "atom_dec_bias": adb,
                        "token_trans_bias": ttb}
                with torch.autocast("cuda", enabled=False):
                    struct_out = model.structure_module.sample(
                        s_trunk=cached["s"].float(),
                        s_inputs=cached["s_inputs"].float(),
                        feats=batch, num_sampling_steps=args.steps,
                        atom_mask=batch["atom_pad_mask"].float(),
                        multiplicity=args.samples,
                        max_parallel_samples=args.samples,
                        steering_args=model.steering_args,
                        diffusion_conditioning=cond)
        except Exception as e:                                  # noqa: BLE001
            print(f"  ! {cid}: sampling failed {type(e).__name__}: {e}")
            fail += 1
            continue

        # Without "confidence_score" the writer builds its rank map from the
        # number of RECORDS (1) rather than the number of samples, so every
        # model past the first dies with KeyError. We do not run the confidence
        # module here, so ranks are arbitrary — scoring reads all models anyway.
        n_models = struct_out["sample_atom_coords"].shape[0]
        pred = {"exception": False,
                "coords": struct_out["sample_atom_coords"],
                "masks": batch["atom_pad_mask"].float(),
                "confidence_score": torch.arange(n_models, 0, -1).float()}
        writer.write_on_batch_end(None, None, pred, None, batch, k, 0)
        ok += 1
        el = time.time() - t0
        print(f"  [{ok+fail}/{len(rows)}] {cid:24s} N={n_tok:4d} "
              f"{el/max(ok,1):5.1f}s/complex", flush=True)

    shutil.rmtree(work, ignore_errors=True)
    print(f"\ndone: {ok} written, {fail} failed -> {out_dir}")


if __name__ == "__main__":
    main()

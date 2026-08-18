#!/usr/bin/env python
"""Gate C — denoise MGBench-88 from cached trunk features, with and without the
trained adapter, and write CIFs for offline scoring.

Stage 1 measured the adapter on the distogram head: a single frozen Linear read
off z. That is a proxy. This runs the real inference path — the 24-layer
AtomDiffusion denoiser — so the question it answers is whether moving z actually
moves the STRUCTURE.

Both conditions run here rather than reusing the pilot's saved predictions,
because the pilot wrote to a different cache directory and a confounded control
would make any difference unattributable. Same cache, same features, same seeds,
same sampling steps — only the adapter differs.

    python denoise_with_adapter.py --root . --cache-dir data/trunk_cache \\
        --jsonl boltz_cache_input/cache_list.jsonl --role mgbench88 \\
        --adapter-ckpt runs/sweep_b1_s0/version_0/ckpt/step229.ckpt \\
        --out data/gateC/on --shard 0/2
"""
from __future__ import annotations

import os
import argparse
import json
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mgd_module1 import GatedPairformerAdapter                    # noqa: E402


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
    d = np.load(path)
    dtype = str(d["_dtype"][0]) if "_dtype" in d else "bf16"
    out = {}
    for k in ("s_inputs", "s", "z"):
        a = d[k]
        t = (torch.from_numpy(a).view(torch.bfloat16) if dtype == "bf16"
             else torch.from_numpy(a))
        out[k] = t.to(dev).float().unsqueeze(0)
    return out


def load_adapter(ckpt: Path, dev):
    """Adapter weights only — the Lightning checkpoint also carries the frozen
    distogram head, which is not needed on the inference path."""
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    hp = sd.get("hyper_parameters", {})
    sd = sd["state_dict"]
    a = {k[len("adapter."):]: v for k, v in sd.items() if k.startswith("adapter.")}
    blocks = int(hp.get("blocks", 1))
    ad = GatedPairformerAdapter(blocks=blocks, gate=hp.get("gate", "scalar"),
                                gate_init=float(hp.get("gate_init", 1.0)))
    missing, unexpected = ad.load_state_dict(a, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"adapter state_dict mismatch: "
                           f"missing={list(missing)[:4]} "
                           f"unexpected={list(unexpected)[:4]}")
    ad = ad.to(dev).eval()
    for p in ad.parameters():
        p.requires_grad_(False)
    print(f"adapter loaded: {blocks} block(s), "
          f"g_z={float(ad.g_z.mean()):.4f} g_s={float(ad.g_s.mean()):.4f}")
    return ad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--cache", type=Path,
                    default=Path(os.environ.get("BOLTZ_CACHE", "checkpoints")))
    ap.add_argument("--jsonl", default="boltz_cache_input/cache_list.jsonl")
    ap.add_argument("--role", default="mgbench88")
    ap.add_argument("--msa-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--adapter-ckpt", type=Path, default=None,
                    help="omit for the frozen-backbone control")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--shard", default=None)
    args = ap.parse_args()

    data = args.root / "data"
    msa_dir = args.msa_dir or (data / "msa")
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in (data / args.jsonl).open(encoding="utf-8")]
    rows = [r for r in rows if r.get("role") == args.role]
    rows = [r for r in rows if (args.cache_dir / f"{r['complex_id']}.npz").exists()]
    print(f"{args.role}: {len(rows)} with a cached trunk")
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        rows = [r for k, r in enumerate(rows) if k % n == i]
    rows = [r for r in rows
            if not (out_dir / f"{r['complex_id']}_model_0.cif").exists()]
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

    tag = f"{(args.shard or '0-1').replace('/', '-')}_{out_dir.name}"
    work = data / f"_gateC_work_{tag}"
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

    adapter = load_adapter(args.adapter_ckpt, dev) if args.adapter_ckpt else None
    print("condition:", "ADAPTER" if adapter else "FROZEN CONTROL", flush=True)

    writer = BoltzWriter(data_dir=str(processed.targets_dir),
                         output_dir=str(out_dir), output_format="mmcif",
                         boltz2=True)

    ids = [r.id for r in manifest.records]
    expect = {r["complex_id"]: r["n_tokens"] for r in rows}
    ok = fail = 0
    deltas = []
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
        n_tok = int(batch["token_pad_mask"].shape[1])
        want = expect.get(cid)
        if want is not None and abs(n_tok - want) > max(8, 0.1 * want):
            print(f"  ! {cid}: token count {n_tok} != expected ~{want}, skipping")
            fail += 1
            continue
        if cached["z"].shape[1] != n_tok:
            print(f"  ! {cid}: cached z {cached['z'].shape[1]} vs feats {n_tok}")
            fail += 1
            continue

        try:
            with torch.no_grad():
                s_in, z_in = cached["s"], cached["z"]
                if adapter is not None:
                    m = batch["token_pad_mask"].float()
                    if m.dim() == 1:
                        m = m.unsqueeze(0)
                    pm = m[:, :, None] * m[:, None, :]
                    s_ad, z_ad = adapter(s_in, z_in, mask=m, pair_mask=pm)
                    deltas.append(float((z_ad - z_in).abs().mean()))
                    s_in, z_in = s_ad, z_ad
                rel = model.rel_pos(batch)
                q, c, to_keys, aeb, adb, ttb = model.diffusion_conditioning(
                    s_trunk=s_in, z_trunk=z_in,
                    relative_position_encoding=rel, feats=batch)
                cond = {"q": q, "c": c, "to_keys": to_keys,
                        "atom_enc_bias": aeb, "atom_dec_bias": adb,
                        "token_trans_bias": ttb}
                with torch.autocast("cuda", enabled=False):
                    struct_out = model.structure_module.sample(
                        s_trunk=s_in.float(),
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
    if deltas:
        print(f"mean |Δz| applied by the adapter: {np.mean(deltas):.5f}")
    print(f"\ndone: {ok} written, {fail} failed -> {out_dir}")


if __name__ == "__main__":
    main()

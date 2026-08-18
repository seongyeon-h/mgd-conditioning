#!/usr/bin/env python
"""Cache Boltz-2 trunk features (s_inputs, s, z) for the MGD finetuning set.

Runs the frozen trunk only. A forward hook grabs the pairformer output on the
final recycling pass and then aborts the forward with a sentinel exception, so
the diffusion / confidence / affinity modules never run.

Seam (src/boltz/model/models/boltz2.py):
    :415  s_inputs = self.input_embedder(feats)
    :440  for i in range(recycling_steps + 1):        <- pairformer called here
    :484      s, z = pairformer_module(...)           <- last pass is the output
    :493  dict_out = {"pdistogram", "s", "z"}

`relative_position_encoding` and the diffusion conditioning are NOT cached:
both are cheap to recompute from feats, and `to_keys` inside the conditioning
is a functools.partial closure that cannot be pickled.

Usage
    python cache_trunk.py --root /path/to/aigen --shard 0/4 --max-tokens 1024

Resumable: complexes whose .npz already exists are skipped.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch


class _TrunkDone(Exception):
    """Raised inside the hook to abort the forward once the trunk is done."""


def build_yaml(row, msa_dir: Path, dst: Path):
    lines = ["sequences:"]
    for i, e in enumerate(row["sequences"]):
        if "protein" not in e:
            continue
        chain = e["protein"]["id"]
        msa = (msa_dir / Path(e["protein"]["msa"]).name).resolve().as_posix()
        lines += ["    - protein:",
                  f"        id: {chain}",
                  f"        sequence: {e['protein']['sequence']}",
                  f"        msa: {msa}"]
    for e in row["sequences"]:
        if "ligand" in e:
            lines += ["    - ligand:",
                      f"        id: {e['ligand']['id']}",
                      f"        smiles: '{e['ligand']['smiles']}'"]
    dst.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True,
                    help="aigen root (contains data/)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--msa-dir", type=Path, default=None)
    ap.add_argument("--cache", type=Path, default=Path.home() / ".boltz")
    ap.add_argument("--shard", default=None, help="i/N")
    ap.add_argument("--roles", default="train,dev,mgbench88",
                    help="comma list; holdout_leak excluded by default")
    ap.add_argument("--jsonl", default="boltz_cache_input/cache_input.jsonl",
                    help="row source, relative to data/")
    ap.add_argument("--max-tokens", type=int, default=1024,
                    help="skip complexes larger than this (O(N^3) trunk)")
    ap.add_argument("--recycling", type=int, default=3)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--keep-work", action="store_true")
    # --- EXP-20 §기전 측정을 위해 추가 (2026-08-14) -------------------------
    # 제약이 걸린 z 를 캐싱하려면 행에서 YAML 을 새로 만들면 안 되고, 이미
    # constraints 블록이 붙어 있는 YAML 을 그대로 써야 한다. boltz 의
    # process_inputs 가 그 블록을 읽어 contact_conditioning 특징을 만들고,
    # 그것이 z_init 에 가산된다(boltz2.py:430).
    ap.add_argument("--yaml-dir", type=Path, default=None,
                    help="이 디렉터리의 <complex_id>.yaml 을 그대로 쓴다(제약 포함)")
    ap.add_argument("--ids", type=Path, default=None,
                    help="복합체 id 목록 파일. 주면 --roles 대신 이것으로 고른다")
    # ----------------------------------------------------------------------
    args = ap.parse_args()

    data = args.root / "data"
    args.out = args.out or (data / "trunk_cache")
    args.msa_dir = args.msa_dir or (data / "msa")
    args.out.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- select
    rows = [json.loads(l) for l in (data / args.jsonl).open(encoding="utf-8")]
    roles = set(args.roles.split(","))
    if args.ids is not None:
        want = {l.strip() for l in args.ids.read_text().split() if l.strip()}
        sel = [r for r in rows if r["complex_id"] in want]
    else:
        sel = [r for r in rows if r["role"] in roles]
    over = [r for r in sel if r["n_tokens"] > args.max_tokens]
    sel = [r for r in sel if r["n_tokens"] <= args.max_tokens]
    sel.sort(key=lambda r: r["complex_id"])
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        sel = [r for k, r in enumerate(sel) if k % n == i]
    sel = [r for r in sel if not (args.out / f"{r['complex_id']}.npz").exists()]
    if args.limit:
        sel = sel[: args.limit]

    print(f"roles={sorted(roles)}  max_tokens={args.max_tokens}")
    print(f"  over cap (skipped): {len(over)}")
    print(f"  to cache this shard: {len(sel)}")
    if not sel:
        print("nothing to do")
        return

    missing = [r["complex_id"] for r in sel
               for e in r["sequences"] if "protein" in e
               and not (args.msa_dir / Path(e["protein"]["msa"]).name).exists()]
    if missing:
        print(f"! {len(set(missing))} complexes are missing MSA files, e.g. "
              f"{sorted(set(missing))[:3]}")
        sel = [r for r in sel if r["complex_id"] not in set(missing)]
        print(f"  continuing with {len(sel)}")
        if not sel:
            return

    # ---------------------------------------------------------------- boltz
    try:
        from boltz.main import (BoltzProcessedInput, BoltzSteeringParams,
                                Boltz2DiffusionParams, MSAModuleArgs,
                                PairformerArgsV2, process_inputs, download_boltz2)
        from boltz.data.types import Manifest
        from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
        from boltz.model.models.boltz2 import Boltz2
    except ImportError as e:
        sys.exit(f"boltz import failed: {e}\n  pip install boltz")

    # boltz.main.predict() does this before touching the CCD; we bypass the CLI,
    # so we must do it ourselves. Without it RDKit drops atom properties when
    # unpickling the reference molecules and parse_polymer dies on
    # a.GetProp("name") -> KeyError: 'name'.
    from rdkit import Chem
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)

    args.cache.mkdir(parents=True, exist_ok=True)
    download_boltz2(args.cache)
    ckpt = args.cache / "boltz2_conf.ckpt"

    # Shard-specific: concurrent shards each rmtree this directory on startup,
    # so a shared name makes them delete each other's YAML and structures.
    work = args.out / f"_work_{(args.shard or '0-1').replace('/', '-')}"
    if work.exists() and not args.keep_work:
        shutil.rmtree(work)
    (work / "yaml").mkdir(parents=True, exist_ok=True)
    for r in sel:
        dst = work / "yaml" / f"{r['complex_id']}.yaml"
        if args.yaml_dir is not None:
            src = args.yaml_dir / f"{r['complex_id']}.yaml"
            if not src.exists():
                print("  yaml 없음, 건너뜀:", r["complex_id"])
                continue
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            build_yaml(r, args.msa_dir, dst)

    print("preprocessing (tokenise + featurise inputs) ...", flush=True)
    # NOTE: process_inputs writes to disk and its return value is unused —
    # main.py reloads the manifest from the output dir and assembles
    # BoltzProcessedInput by hand. Mirror that exactly.
    out_dir = work / "processed"
    process_inputs(
        data=sorted((work / "yaml").glob("*.yaml")),
        out_dir=out_dir,
        ccd_path=args.cache / "ccd.pkl",
        mol_dir=args.cache / "mols",
        msa_server_url="", msa_pairing_strategy="greedy",
        use_msa_server=False, boltz2=True, preprocessing_threads=4,
    )

    pdir = out_dir / "processed"
    manifest = Manifest.load(pdir / "manifest.json")
    if not manifest.records:
        sys.exit("preprocessing produced no usable records — see the 'Failed to "
                 "process ...' lines above for the per-input reason.")
    processed = BoltzProcessedInput(
        manifest=manifest,
        targets_dir=pdir / "structures",
        msa_dir=pdir / "msa",
        constraints_dir=(pdir / "constraints") if (pdir / "constraints").exists() else None,
        template_dir=(pdir / "templates") if (pdir / "templates").exists() else None,
        extra_mols_dir=(pdir / "mols") if (pdir / "mols").exists() else None,
    )
    print(f"  manifest records: {len(manifest.records)}")

    dm = Boltz2InferenceDataModule(
        manifest=processed.manifest, target_dir=processed.targets_dir,
        msa_dir=processed.msa_dir, mol_dir=args.cache / "mols", num_workers=2,
        constraints_dir=processed.constraints_dir,
        template_dir=processed.template_dir,
        extra_mols_dir=processed.extra_mols_dir,
    )

    model = Boltz2.load_from_checkpoint(
        ckpt, strict=True, map_location="cpu",
        predict_args={"recycling_steps": args.recycling, "sampling_steps": 1,
                      "diffusion_samples": 1, "max_parallel_samples": 1,
                      "write_confidence_summary": False,
                      "write_full_pae": False, "write_full_pde": False},
        diffusion_process_args=asdict(Boltz2DiffusionParams()),
        ema=False, use_kernels=False,
        pairformer_args=asdict(PairformerArgsV2()),
        msa_args=asdict(MSAModuleArgs(use_paired_feature=True)),
        steering_args=asdict(BoltzSteeringParams()),
    )
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev).eval()
    print(f"model on {dev}")

    # ------------------------------------------------------- capture hooks
    grab = {}
    n_pairformer = args.recycling + 1

    def on_embed(_m, _i, out):
        grab["s_inputs"] = out.detach()

    def on_pairformer(_m, _i, out):
        grab["calls"] = grab.get("calls", 0) + 1
        if grab["calls"] >= n_pairformer:          # final recycling pass
            grab["s"], grab["z"] = out[0].detach(), out[1].detach()
            raise _TrunkDone
    h1 = model.input_embedder.register_forward_hook(on_embed)
    h2 = model.pairformer_module.register_forward_hook(on_pairformer)

    np_dtype = {"bf16": None, "fp16": np.float16, "fp32": np.float32}[args.dtype]
    dl = dm.predict_dataloader()
    ids = [r.id for r in processed.manifest.records]
    # Boltz2InferenceDataset.__getitem__ silently falls back to `self[0]` when
    # tokenisation throws, which would save item-0 features under another name.
    # Guard by checking the token count of every batch against the manifest.
    expect = {r["complex_id"]: r["n_tokens"] for r in sel}
    ok = fail = 0
    t0 = time.time()
    # Compute in bf16 autocast, matching what boltz inference actually runs
    # (main.py:1262 sets precision="bf16-mixed" for boltz2). Measured 1.8x
    # faster than fp32 on the trunk, which is the whole cost of this script:
    # 43 h on 4 GPUs instead of 78 h for the full set.
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for k, batch in enumerate(dl):
            cid = ids[k] if k < len(ids) else f"idx{k}"
            grab.clear()
            batch = {kk: (v.to(dev) if torch.is_tensor(v) else v)
                     for kk, v in batch.items()}
            try:
                model(batch, recycling_steps=args.recycling,
                      num_sampling_steps=1, diffusion_samples=1)
            except _TrunkDone:
                pass
            except Exception as e:                            # noqa: BLE001
                print(f"  ! {cid}: {type(e).__name__}: {e}")
                fail += 1
                continue
            if "z" not in grab:
                print(f"  ! {cid}: trunk output not captured")
                fail += 1
                continue

            n_tok = int(grab["z"].shape[1])
            want = expect.get(cid)
            if want is not None and abs(n_tok - want) > max(8, 0.1 * want):
                print(f"  ! {cid}: token count {n_tok} != expected ~{want} "
                      f"-- dataloader may have substituted another record. SKIPPED")
                fail += 1
                continue

            payload = {}
            for name in ("s_inputs", "s", "z"):
                t = grab[name].squeeze(0).cpu()
                if args.dtype == "bf16":
                    payload[name] = t.to(torch.bfloat16).view(torch.int16).numpy()
                else:
                    payload[name] = t.to(torch.float32).numpy().astype(np_dtype)
            payload["_dtype"] = np.array([args.dtype])
            payload["_shape_z"] = np.array(grab["z"].squeeze(0).shape)
            np.savez(args.out / f"{cid}.npz", **payload)
            ok += 1
            if ok % 20 == 0 or ok == len(sel):
                el = time.time() - t0
                print(f"  {ok}/{len(sel)}  {el/ok:.1f}s each  "
                      f"~{el/ok*(len(sel)-ok)/3600:.1f}h left", flush=True)

    h1.remove()
    h2.remove()
    if not args.keep_work:
        shutil.rmtree(work, ignore_errors=True)
    size = sum(f.stat().st_size for f in args.out.glob("*.npz"))
    print(f"\ncached {ok}, failed {fail}   total {size/1e9:.1f} GB -> {args.out}")
    print("bf16 arrays are stored as int16; restore with "
          "torch.from_numpy(a).view(torch.bfloat16)")


if __name__ == "__main__":
    main()

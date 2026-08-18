#!/usr/bin/env python
"""How expensive is a feats cache, and is on-the-fly featurisation viable?

The probe on one small complex (125 tokens, 896 atoms) reported 37 MB of
tensors. Most of that is one-hot: `ref_atom_name_chars` is (atoms, 4, 64) int64,
`ref_element` is (atoms, 128) int64, and `atom_to_token` / `token_to_rep_atom` /
`r_set_to_rep_atom` are (atoms, tokens) int64. Those scale as atoms x tokens, so
at our median of ~490 tokens the naive size would be far larger, and with 171 GB
free on a SHARED volume that decides the design.

Three numbers settle it, measured across a size range:
  raw      what the featuriser hands us
  compact  the same information as indices instead of one-hot
  time     CPU seconds per complex, i.e. whether we can skip the cache entirely
           and featurise inside the dataloader
"""
from __future__ import annotations

import os
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

# keys that are one-hot or otherwise trivially compressible
ONEHOT = {"ref_element", "ref_atom_name_chars", "atom_to_token",
          "token_to_rep_atom", "token_to_center_atom", "r_set_to_rep_atom",
          "res_type", "template_restype", "profile"}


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


def compact_bytes(batch):
    """Size if one-hot matrices are stored as indices and everything else is
    kept at the smallest dtype that holds it."""
    tot = 0
    for k, v in batch.items():
        if not torch.is_tensor(v):
            continue
        if k in ONEHOT and v.dim() >= 2:
            n = int(np.prod(v.shape[:-1]))
            tot += n * 2                      # int16 index per row
        elif v.dtype == torch.int64:
            tot += v.nelement() * 2           # int16 is enough for our ranges
        elif v.dtype == torch.bool:
            tot += v.nelement()
        else:
            tot += v.nelement() * 4
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--cache", type=Path,
                    default=Path(os.environ.get("BOLTZ_CACHE", "checkpoints")))
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()

    data = args.root / "data"
    rows = [json.loads(l) for l in (data / args.jsonl).open(encoding="utf-8")]
    rows.sort(key=lambda r: r["n_tokens"])
    pick = [rows[int(f * (len(rows) - 1))] for f in
            np.linspace(0, 1, args.n)]

    from boltz.main import (BoltzProcessedInput, process_inputs,
                            download_boltz2)
    from boltz.data.types import Manifest
    from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
    from rdkit import Chem
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    download_boltz2(args.cache)

    work = data / "_feats_cost"
    shutil.rmtree(work, ignore_errors=True)
    (work / "yaml").mkdir(parents=True)
    for r in pick:
        build_yaml(r, data / "msa", work / "yaml" / f"{r['complex_id']}.yaml")

    t0 = time.time()
    pout = work / "processed"
    process_inputs(data=sorted((work / "yaml").glob("*.yaml")), out_dir=pout,
                   ccd_path=args.cache / "ccd.pkl", mol_dir=args.cache / "mols",
                   msa_server_url="", msa_pairing_strategy="greedy",
                   use_msa_server=False, boltz2=True, preprocessing_threads=4)
    t_proc = time.time() - t0
    pdir = pout / "processed"
    struct_bytes = sum(f.stat().st_size for f in
                       (pdir / "structures").glob("*")) if (pdir / "structures").exists() else 0

    manifest = Manifest.load(pdir / "manifest.json")
    processed = BoltzProcessedInput(
        manifest=manifest, targets_dir=pdir / "structures", msa_dir=pdir / "msa",
        constraints_dir=(pdir / "constraints") if (pdir / "constraints").exists() else None,
        template_dir=(pdir / "templates") if (pdir / "templates").exists() else None,
        extra_mols_dir=(pdir / "mols") if (pdir / "mols").exists() else None)
    dm = Boltz2InferenceDataModule(
        manifest=processed.manifest, target_dir=processed.targets_dir,
        msa_dir=processed.msa_dir, mol_dir=args.cache / "mols", num_workers=0,
        constraints_dir=processed.constraints_dir,
        template_dir=processed.template_dir,
        extra_mols_dir=processed.extra_mols_dir)

    # time the DATASET's __getitem__, not the loop body: featurisation happens
    # inside it and is already done by the time the dataloader yields
    dm.setup("predict")
    ds = dm.predict_dataloader().dataset
    ids = [r.id for r in manifest.records]
    print(f"\nprocess_inputs: {t_proc:.1f} s for {len(pick)} complexes "
          f"({t_proc/len(pick):.1f} s each)")
    print(f"processed structures on disk: {struct_bytes/1e6:.1f} MB total "
          f"({struct_bytes/len(pick)/1e6:.2f} MB each)\n")
    print(f"{'complex':<24}{'tokens':>7}{'atoms':>7}{'raw MB':>9}"
          f"{'compact MB':>12}{'featurise s':>12}")
    tk, raw_l, cmp_l, t_l = [], [], [], []
    for k in range(len(ids)):
        t1 = time.time()
        item = ds[k]
        dt0 = time.time() - t1
        batch = {kk: (v.unsqueeze(0) if torch.is_tensor(v) else v)
                 for kk, v in item.items()}
        cid = ids[k] if k < len(ids) else f"idx{k}"
        n_tok = int(batch["token_pad_mask"].shape[1])
        n_at = int(batch["atom_pad_mask"].shape[1])
        raw = sum(v.element_size() * v.nelement()
                  for v in batch.values() if torch.is_tensor(v))
        cmp_ = compact_bytes(batch)
        dt = dt0
        tk.append(n_tok); raw_l.append(raw); cmp_l.append(cmp_); t_l.append(dt)
        print(f"{cid:<24}{n_tok:>7}{n_at:>7}{raw/1e6:>9.1f}"
              f"{cmp_/1e6:>12.2f}{dt:>12.2f}")
    n_rows = 1019
    print(f"\n1,019행 학습셋으로 외삽 (중앙 크기 기준):")
    print(f"  raw     {np.median(raw_l)*n_rows/1e9:>7.1f} GB")
    print(f"  compact {np.median(cmp_l)*n_rows/1e9:>7.1f} GB")
    print(f"  on-the-fly 특징화 {np.median(t_l):.2f} s/complex — "
          f"배치 4면 스텝당 +{4*np.median(t_l):.1f} s (워커로 은닉 가능)")
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()

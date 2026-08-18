#!/usr/bin/env python
"""Precompute boltz's PROCESSED INPUTS once, so feats can be built on the fly.

Measured alternative: caching the featurised tensors costs 138–286 GB for 1,019
rows (one-hot `ref_atom_name_chars`, `ref_element`, `atom_to_token` scale as
atoms x tokens). The processed structures they are built FROM cost **0.01 MB per
complex**, and featurising from them takes ~1.07 s — hideable behind dataloader
workers. So we store the small thing and pay the CPU.

This is also what boltz's own training does; it never caches featurised tensors.

Resumable: complexes whose processed structure already exists are skipped.
"""
from __future__ import annotations

import os
import argparse
import json
import shutil
import time
from pathlib import Path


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--jsonl", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path,
                    default=Path(os.environ.get("BOLTZ_CACHE", "checkpoints")))
    ap.add_argument("--msa-dir", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=200)
    args = ap.parse_args()

    data = args.root / "data"
    msa_dir = args.msa_dir or (data / "msa")

    rows, seen = [], set()
    for p in args.jsonl:
        for line in (data / p).open(encoding="utf-8"):
            r = json.loads(line)
            if r["complex_id"] in seen:
                continue
            seen.add(r["complex_id"])
            rows.append(r)
    print(f"rows: {len(rows)}")

    done_dir = args.out / "processed" / "structures"
    done = {f.stem for f in done_dir.glob("*")} if done_dir.exists() else set()
    todo = [r for r in rows if r["complex_id"] not in done]
    print(f"already processed: {len(done)}   to do: {len(todo)}")
    if not todo:
        return

    from boltz.main import process_inputs, download_boltz2
    from rdkit import Chem
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    download_boltz2(args.cache)

    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # chunked so a failure late on does not discard everything, and so the
    # YAML scratch never holds a thousand files at once
    for i in range(0, len(todo), args.chunk):
        part = todo[i: i + args.chunk]
        work = data / "_proc_yaml"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        for r in part:
            build_yaml(r, msa_dir, work / f"{r['complex_id']}.yaml")
        process_inputs(data=sorted(work.glob("*.yaml")), out_dir=args.out,
                       ccd_path=args.cache / "ccd.pkl",
                       mol_dir=args.cache / "mols",
                       msa_server_url="", msa_pairing_strategy="greedy",
                       use_msa_server=False, boltz2=True,
                       preprocessing_threads=args.threads)
        n = len(list(done_dir.glob("*"))) if done_dir.exists() else 0
        el = time.time() - t0
        print(f"  [{i+len(part)}/{len(todo)}] processed total {n}   "
              f"{el/60:.1f} min elapsed", flush=True)
    shutil.rmtree(data / "_proc_yaml", ignore_errors=True)

    size = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file())
    n = len(list(done_dir.glob("*")))
    print(f"\ndone: {n} processed structures, {size/1e6:.1f} MB -> {args.out}")


if __name__ == "__main__":
    main()

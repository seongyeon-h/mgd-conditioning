#!/usr/bin/env python
"""Fetch paired MSA once, then derive a pairing-free control from the same file.

Boltz always pairs when a target has more than one chain (`main.py:469`), and
there is no switch. Taking the server path therefore changes TWO things at once:
the MSA source becomes ColabFold's, and pairing appears. Reading a result from
that would repeat the mistake made on the crop question, where a four-way
difference was reported as a one-way one.

The fix falls out of the format boltz writes (`main.py:519`):

    key,sequence
    0,MSKGEELFT...      <- key >= 0 : this row is PAIRED, key is the pair index
    -1,MSKGEELFT...     <- key = -1 : unpaired

So the same fetched alignment, with every key rewritten to -1, is exactly
"ColabFold MSA without pairing". One fetch, two conditions, one variable between
them.

    unpaired_ctl   ColabFold MSA, keys all -1     <- controls the source change
    paired         ColabFold MSA, keys as fetched <- adds pairing only
"""
from __future__ import annotations

import os
import argparse
import json
import shutil
from pathlib import Path


def build_yaml_nomsa(row, dst: Path):
    """No `msa:` key, so boltz fetches from the server."""
    lines = ["version: 1", "sequences:"]
    for e in row.get("sequences") or []:
        if "protein" in e:
            p = e["protein"]
            lines += ["  - protein:", f"      id: {p['id']}",
                      f"      sequence: {p['sequence']}"]
        elif "ligand" in e:
            lg = e["ligand"]
            lines += ["  - ligand:", f"      id: {lg['id']}"]
            lines.append(f"      ccd: {lg['ccd']}" if lg.get("ccd")
                         else f"      smiles: '{lg['smiles']}'")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")


def strip_pairing(src: Path, dst: Path):
    """Copy an MSA csv with every pairing key set to -1."""
    out = ["key,sequence"]
    n_paired = 0
    with src.open(encoding="utf-8") as f:
        head = f.readline()
        if not head.startswith("key"):
            shutil.copy(src, dst)
            return -1
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            key, _, seq = line.partition(",")
            if key.strip() not in ("-1", ""):
                n_paired += 1
            out.append(f"-1,{seq}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    return n_paired


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--role", default="mgbench88")
    ap.add_argument("--only", default="")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--server", default="https://api.colabfold.com")
    args = ap.parse_args()

    from boltz.main import process_inputs

    rows = [json.loads(l) for l in args.manifest.open(encoding="utf-8")]
    rows = [r for r in rows if r.get("role") == args.role]
    if args.only:
        pats = [p.strip() for p in args.only.split(",") if p.strip()]
        rows = [r for r in rows if any(p in r["complex_id"] for p in pats)]
    print(f"targets: {len(rows)}")

    ydir = args.out / "yaml"
    for r in rows:
        build_yaml_nomsa(r, ydir / f"{r['complex_id']}.yaml")

    proc = args.out / "processed"
    print(f"calling {args.server} for {len(rows)} targets "
          f"(public PDB sequences only)")
    process_inputs(data=sorted(ydir.glob("*.yaml")), out_dir=proc,
                   ccd_path=Path(os.environ.get("BOLTZ_CACHE", "checkpoints")) / "ccd.pkl",
                   mol_dir=Path(os.environ.get("BOLTZ_CACHE", "checkpoints")) / "mols",
                   use_msa_server=True, msa_server_url=args.server,
                   msa_pairing_strategy="greedy", boltz2=True)

    # compute_msa writes {chain}.csv into the msa dir BEFORE process_inputs
    # converts them to .npz, so the csvs live alongside the binary output.
    src_dir = proc / "processed" / "msa"
    paired_dir = args.out / "msa_paired"
    unpaired_dir = args.out / "msa_unpaired_ctl"
    paired_dir.mkdir(parents=True, exist_ok=True)
    unpaired_dir.mkdir(parents=True, exist_ok=True)
    tot = 0
    files = sorted(src_dir.glob("*.csv")) if src_dir.exists() else []
    for p in files:
        shutil.copy(p, paired_dir / p.name)
        n = strip_pairing(p, unpaired_dir / p.name)
        tot += max(n, 0)
        print(f"  {p.name:<28} paired rows {n}")
    print(f"\nfetched {len(files)} alignments, {tot} paired rows total")
    print(f"  paired      -> {paired_dir}")
    print(f"  unpaired ctl-> {unpaired_dir}")
    if tot == 0 and files:
        print("  !! no paired rows anywhere - the server returned nothing to pair, "
              "so conditions B and C would be identical to the control")


if __name__ == "__main__":
    main()

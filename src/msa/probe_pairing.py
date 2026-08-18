#!/usr/bin/env python
"""Tier-1 probe: does paired MSA carry any signal for MGD neo-interfaces?

Hypothesis under test (user's): molecular glues force together proteins that do
NOT interact in nature, so there is no co-evolutionary history to mine and the
paired MSA should come back essentially empty. Membrane/obligate complexes, by
contrast, should show deep pairing.

Measures, per complex, the number of rows where BOTH chains have a real
(non-all-gap) sequence -- that is the only kind of row that can carry
inter-chain co-evolution. No GPU needed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import statistics as st
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\Hwang\Desktop\황성연\aigen")
DATA = ROOT / "data"
MM = ROOT / "boltz2" / "src" / "boltz" / "data" / "msa" / "mmseqs2.py"

LIPIDS = {"BCR", "SQD", "LHG", "LMT", "PGV", "LMG", "DMU", "PEK", "CHD", "TGL",
          "STE", "CDL", "PL9", "HTG", "RCO", "DGD", "CRT", "U10", "BPH", "PHO",
          "PLM", "OLA", "MYR", "LDA", "PEE", "PGT", "POV", "3PE", "OLC", "PEF"}
BLACK = LIPIDS | {
    "GOL", "EDO", "PEG", "PG4", "1PE", "PGE", "MES", "MPD", "DMS", "TRS", "EPE",
    "ACT", "ACY", "FMT", "SO4", "PO4", "CIT", "TAR", "IMD", "BCT", "NO3", "IPA",
    "ATP", "ADP", "AMP", "GTP", "GDP", "GNP", "ANP", "FAD", "FMN", "NAD", "NAP",
    "SAM", "SAH", "COA", "TPP", "PLP", "HEM", "HEC", "BCL", "CLA",
    "NA", "K", "MG", "CA", "ZN", "FE", "MN", "CU", "NI", "CO", "CL", "BR", "IOD",
    "NAG", "BMA", "MAN", "GAL", "GLC", "FUC",
}


def load_runner():
    spec = importlib.util.spec_from_file_location("_m", MM)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.run_mmseqs2


def paired_depth(a3m_a: str, a3m_b: str):
    """Rows where BOTH chains have a non-gap sequence == usable pairing."""
    sa = a3m_a.strip().splitlines()[1::2]
    sb = a3m_b.strip().splitlines()[1::2]
    n = min(len(sa), len(sb))
    real_a = [s != "-" * len(s) for s in sa[:n]]
    real_b = [s != "-" * len(s) for s in sb[:n]]
    both = sum(1 for x, y in zip(real_a, real_b) if x and y)
    return {"rows_returned": n, "real_A": sum(real_a), "real_B": sum(real_b),
            "both_real": both}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15, help="samples per group")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=DATA / "msa_build" / "pairing_probe")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)

    rows = [json.loads(l) for l in
            (DATA / "boltz_cache_input" / "cache_input.jsonl").open(encoding="utf-8")]

    def seqs(r):
        return [e["protein"]["sequence"] for e in r["sequences"] if "protein" in e]

    # keep sizes modest so the probe stays fast
    def ok(r):
        return 60 <= min(len(s) for s in seqs(r)) and r["n_tokens"] <= 900

    groups = {
        "MGBench (pure MGD)": [r for r in rows if r["role"] == "mgbench88" and ok(r)],
        "DT glue-like": [r for r in rows if r["source"] == "deepternary" and ok(r)
                         and r["ligand_ccd"] not in BLACK
                         and (r["qc"].get("smiles_heavy") or 0) >= 12],
        "DT lipid/membrane": [r for r in rows if r["source"] == "deepternary" and ok(r)
                              and r["ligand_ccd"] in LIPIDS],
    }
    for k, v in groups.items():
        random.shuffle(v)
        groups[k] = v[: args.n]
        print(f"{k:22s} sampled {len(groups[k])}")

    run = load_runner()
    results = {}
    for gname, items in groups.items():
        out = []
        for i, r in enumerate(items, 1):
            cid = r["complex_id"]
            cache = args.out / f"{cid}.json"
            if cache.exists():
                d = json.loads(cache.read_text())
            else:
                a, b = seqs(r)
                # run_mmseqs2 does a bare os.mkdir on f"{prefix}_{mode}", so the
                # parent must already exist
                (args.out / "tmp").mkdir(parents=True, exist_ok=True)
                try:
                    res = run([a, b], args.out / "tmp" / cid, use_env=True,
                              use_pairing=True, host_url="https://api.colabfold.com")
                except Exception as e:                       # noqa: BLE001
                    print(f"  ! {cid}: {type(e).__name__} {e}")
                    continue
                d = paired_depth(res[0], res[1])
                d["complex_id"] = cid
                d["len"] = [len(a), len(b)]
                cache.write_text(json.dumps(d))
            out.append(d)
            print(f"  [{gname}] {i}/{len(items)} {cid}: "
                  f"both_real={d['both_real']:5d}  (A={d['real_A']} B={d['real_B']})",
                  flush=True)
        results[gname] = out

    print()
    print("=" * 72)
    print("PAIRED MSA DEPTH  — rows usable for inter-chain co-evolution")
    print("=" * 72)
    print(f"{'group':24s} {'n':>3} {'median':>8} {'mean':>8} {'min':>6} {'max':>7} "
          f"{'==0':>5} {'<10':>5}")
    print("-" * 72)
    for g, out in results.items():
        if not out:
            continue
        b = [d["both_real"] for d in out]
        print(f"{g:24s} {len(b):3d} {st.median(b):8.0f} {st.mean(b):8.0f} "
              f"{min(b):6d} {max(b):7d} {sum(1 for x in b if x == 0):5d} "
              f"{sum(1 for x in b if x < 10):5d}")

    json.dump(results, (args.out / "summary.json").open("w"), indent=1)
    print(f"\nsaved -> {args.out / 'summary.json'}")


if __name__ == "__main__":
    main()

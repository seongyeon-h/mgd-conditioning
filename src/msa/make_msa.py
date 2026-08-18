#!/usr/bin/env python
"""Generate Boltz-format MSAs for the cache input set.

Boltz consumes a CSV per protein chain:  header `key,sequence`, where key is the
pairing index for paired rows and -1 for unpaired rows (see boltz/main.py
`compute_msa`). Pairing is computed per CHAIN PAIR, so we deduplicate at two
levels:

  stage 1  unpaired : one query per unique sequence          (6,946)
  stage 2  paired   : one query per unique sequence pair     (6,135)
  stage 3  assemble : local, no network -> msa/<pairhash>_{A,B}.csv

Every stage is resumable (existing outputs are skipped) and shardable across
machines with --shard i/N.

Usage
  python make_msa.py --stage unpaired --shard 0/5
  python make_msa.py --stage paired   --shard 0/5
  python make_msa.py --stage assemble
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

DEFAULT_ROOT = Path(r"C:\Users\Hwang\Desktop\황성연\aigen\data")


def sha(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def pair_key(a: str, b: str) -> str:
    """Order-independent key for a chain pair."""
    return sha("|".join(sorted((sha(a), sha(b)))))


def load_rows(root: Path):
    p = root / "boltz_cache_input" / "cache_input.jsonl"
    with p.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def chains_of(row):
    return [e["protein"]["sequence"] for e in row["sequences"] if "protein" in e]


def shard(items, spec):
    if not spec:
        return items
    i, n = (int(x) for x in spec.split("/"))
    return [x for k, x in enumerate(sorted(items)) if k % n == i]


# --------------------------------------------------------------------------- #
# boltz/data/msa/mmseqs2.py only needs requests+tqdm (no boltz imports), so we
# load it straight off disk — no need to install boltz on the client machine.
MMSEQS_PY = Path(__file__).resolve().parents[1] / "boltz2" / "src" / "boltz" / \
    "data" / "msa" / "mmseqs2.py"


def get_runner(host, strategy):
    import importlib.util
    if not MMSEQS_PY.exists():
        sys.exit(f"cannot find {MMSEQS_PY}")
    spec = importlib.util.spec_from_file_location("_mmseqs2", MMSEQS_PY)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ImportError as e:
        sys.exit(f"missing dependency for the MSA client: {e}\n"
                 f"  pip install requests tqdm")
    run_mmseqs2 = mod.run_mmseqs2

    def run(seqs, tmp: Path, paired: bool):
        tmp.mkdir(parents=True, exist_ok=True)
        return run_mmseqs2(
            list(seqs), tmp, use_env=True, use_pairing=paired,
            host_url=host, pairing_strategy=strategy,
        )
    return run


def with_retry(fn, tries=5, base=20):
    for t in range(tries):
        try:
            return fn()
        except Exception as e:            # noqa: BLE001
            if t == tries - 1:
                raise
            wait = base * (2 ** t) + random.uniform(0, 5)
            print(f"    ! {type(e).__name__}: {e} — retry in {wait:.0f}s", flush=True)
            time.sleep(wait)
    return None


# --------------------------------------------------------------------------- #
def stage_unpaired(args, rows):
    out = args.out / "raw_unpaired"
    out.mkdir(parents=True, exist_ok=True)
    seqs = {}
    for r in rows:
        for s in chains_of(r):
            seqs[sha(s)] = s

    todo = [h for h in shard(list(seqs), args.shard)
            if not (out / f"{h}.a3m").exists()]
    print(f"[unpaired] {len(seqs)} unique | this shard todo: {len(todo)}")
    run = get_runner(args.host, args.strategy)

    for i in range(0, len(todo), args.batch):
        chunk = todo[i:i + args.batch]
        t0 = time.time()
        res = with_retry(lambda: run([seqs[h] for h in chunk],
                                     args.out / "tmp" / f"unp_{chunk[0]}", False))
        for h, a3m in zip(chunk, res):
            (out / f"{h}.a3m").write_text(a3m)
        done = i + len(chunk)
        print(f"  {done}/{len(todo)}  (+{len(chunk)} in {time.time()-t0:.0f}s)",
              flush=True)
        time.sleep(args.sleep)


def stage_paired(args, rows):
    out = args.out / "raw_paired"
    out.mkdir(parents=True, exist_ok=True)
    pairs = {}
    for r in rows:
        c = chains_of(r)
        if len(c) == 2:
            pairs[pair_key(*c)] = c

    todo = [k for k in shard(list(pairs), args.shard)
            if not (out / f"{k}.json").exists()]
    print(f"[paired] {len(pairs)} unique pairs | this shard todo: {len(todo)}")
    run = get_runner(args.host, args.strategy)

    for n, k in enumerate(todo, 1):
        a, b = pairs[k]
        t0 = time.time()
        res = with_retry(lambda: run([a, b], args.out / "tmp" / f"pair_{k}", True))
        (out / f"{k}.json").write_text(json.dumps(
            {"a3m": list(res), "sha": [sha(a), sha(b)]}))
        if n % 10 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)}  (last {time.time()-t0:.0f}s)", flush=True)
        time.sleep(args.sleep)


def stage_assemble(args, rows):
    """Local. Mirrors boltz/main.py compute_msa row-combination exactly."""
    # values verified against boltz/data/const.py
    max_paired, max_total = 8192, 16384

    up = args.out / "raw_unpaired"
    pr = args.out / "raw_paired"
    msa = args.out / "msa"
    msa.mkdir(parents=True, exist_ok=True)

    pairs = {}
    for r in rows:
        c = chains_of(r)
        if len(c) == 2:
            pairs[pair_key(*c)] = c

    made = skipped = 0
    for k, (a, b) in pairs.items():
        pj = pr / f"{k}.json"
        if not pj.exists():
            skipped += 1
            continue
        paired_all = json.loads(pj.read_text())["a3m"]
        ok = True
        for idx, s in enumerate((a, b)):
            uf = up / f"{sha(s)}.a3m"
            if not uf.exists():
                ok = False
                break
            paired = paired_all[idx].strip().splitlines()[1::2][:max_paired]
            keys = [i for i, x in enumerate(paired) if x != "-" * len(x)]
            paired = [x for x in paired if x != "-" * len(x)]

            unpaired = uf.read_text().strip().splitlines()[1::2]
            unpaired = unpaired[: max_total - len(paired)]
            if paired:
                unpaired = unpaired[1:]          # query already present

            seqs = paired + unpaired
            allk = keys + [-1] * len(unpaired)
            lines = ["key,sequence"] + [f"{x},{y}" for x, y in zip(allk, seqs)]
            (msa / f"{k}_{'AB'[idx]}.csv").write_text("\n".join(lines))
        made += ok
        skipped += (not ok)
    print(f"[assemble] wrote {made} pairs ({made*2} csv), missing inputs for {skipped}")

    # rewrite the msa pointers in the cache input
    src = args.root / "boltz_cache_input" / "cache_input.jsonl"
    dst = args.root / "boltz_cache_input" / "cache_input_msa.jsonl"
    n = 0
    with dst.open("w", encoding="utf-8") as f:
        for r in rows:
            c = chains_of(r)
            if len(c) == 2:
                k = pair_key(*c)
                i = 0
                for e in r["sequences"]:
                    if "protein" in e:
                        e["protein"]["msa"] = f"msa/{k}_{'AB'[i]}.csv"
                        i += 1
                n += 1
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[assemble] rewrote msa paths for {n} complexes -> {dst.name}")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["unpaired", "paired", "assemble", "all"])
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--shard", default=None, help="i/N, e.g. 0/5")
    ap.add_argument("--batch", type=int, default=20,
                    help="sequences per unpaired query")
    ap.add_argument("--sleep", type=float, default=1.0,
                    help="pause between queries, be polite to the server")
    ap.add_argument("--host", default="https://api.colabfold.com")
    ap.add_argument("--strategy", default="greedy", choices=["greedy", "complete"])
    args = ap.parse_args()
    args.out = args.out or (args.root / "msa_build")
    args.out.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.root)
    print(f"complexes: {len(rows)}   out: {args.out}")

    if args.stage in ("unpaired", "all"):
        stage_unpaired(args, rows)
    if args.stage in ("paired", "all"):
        stage_paired(args, rows)
    if args.stage in ("assemble", "all"):
        stage_assemble(args, rows)


if __name__ == "__main__":
    main()

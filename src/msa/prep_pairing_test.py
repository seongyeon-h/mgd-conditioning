#!/usr/bin/env python
"""Build the paired-ON vs paired-OFF zero-shot test package.

Reuses the pair.a3m files already downloaded by probe_pairing.py, fetches the
matching unpaired MSAs, and writes two MSA variants per complex in the CSV
format Boltz consumes (key,sequence):

    msa_on/<cid>_{A,B}.csv    paired rows (key>=0) + unpaired rows (key=-1)
    msa_off/<cid>_{A,B}.csv   unpaired rows only  (all key=-1)

Everything else about the two runs is identical, so any difference in the
predicted structure is attributable to pairing alone.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(r"C:\Users\Hwang\Desktop\황성연\aigen")
DATA = ROOT / "data"
PROBE = DATA / "msa_build" / "pairing_probe"
UNP = DATA / "msa_build" / "raw_unpaired"
OUT = DATA / "pairing_test"
MM = ROOT / "boltz2" / "src" / "boltz" / "data" / "msa" / "mmseqs2.py"

MAX_PAIRED, MAX_TOTAL = 8192, 16384      # verified against boltz/data/const.py


def sha(s):
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def load_runner():
    spec = importlib.util.spec_from_file_location("_m", MM)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.run_mmseqs2


def a3m_seqs(text):
    """Sequence lines only (a3m alternates header/sequence)."""
    return text.strip().splitlines()[1::2]


def parse_pair_a3m(path: Path, seqs: list[str]):
    """Split pair.a3m into one a3m per query chain.

    Mirrors boltz/data/msa/mmseqs2.py: \\x00 opens a block whose '>N' header is
    the server-side query id, which starts at N=101 and indexes the list of
    DEDUPLICATED input sequences (`Ms = [101 + seqs_unique.index(s) ...]`).
    """
    blocks, update_M, M = {}, True, None
    with path.open() as f:
        for line in f:
            if not line:
                continue
            if "\x00" in line:
                line = line.replace("\x00", "")
                update_M = True
            if line.startswith(">") and update_M:
                M = int(line[1:].rstrip())
                update_M = False
                blocks.setdefault(M, [])
            if M is not None:
                blocks[M].append(line)

    uniq = []
    for s in seqs:
        if s not in uniq:
            uniq.append(s)
    ids = sorted(blocks)                       # 101, 102, ... in submission order
    if len(ids) != len(uniq):
        return [""] * len(seqs)
    id_of = {u: ids[i] for i, u in enumerate(uniq)}
    return ["".join(blocks[id_of[s]]) for s in seqs]


def main():
    rows = {r["complex_id"]: r for r in
            (json.loads(l) for l in
             (DATA / "boltz_cache_input" / "cache_input.jsonl").open(encoding="utf-8"))}

    # complexes the probe actually completed
    cids = sorted(p.stem for p in PROBE.glob("*.json") if p.stem != "summary")
    cids = [c for c in cids if c in rows]
    print(f"probe complexes available: {len(cids)}")

    # group label for later analysis
    LIP = {"BCR", "SQD", "LHG", "LMT", "PGV", "LMG", "DMU", "PEK", "CHD", "TGL",
           "STE", "CDL", "PL9", "HTG", "RCO", "DGD", "CRT", "U10", "BPH", "PHO",
           "PLM", "OLA", "MYR", "LDA", "PEE", "PGT", "POV", "3PE", "OLC", "PEF"}

    def group(r):
        if r["role"] == "mgbench88":
            return "MGD"
        return "membrane" if r["ligand_ccd"] in LIP else "other"

    # ---- 1. collect the sequences we need unpaired MSAs for
    need = {}
    for c in cids:
        for e in rows[c]["sequences"]:
            if "protein" in e:
                s = e["protein"]["sequence"]
                if not (UNP / f"{sha(s)}.a3m").exists():
                    need[sha(s)] = s
    print(f"unpaired MSAs still needed: {len(need)}")

    if need:
        run = load_runner()
        tmp = OUT / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        UNP.mkdir(parents=True, exist_ok=True)
        keys = list(need)
        for i in range(0, len(keys), 20):
            chunk = keys[i:i + 20]
            res = run([need[k] for k in chunk], tmp / f"u_{chunk[0]}",
                      use_env=True, use_pairing=False,
                      host_url="https://api.colabfold.com")
            for k, a3m in zip(chunk, res):
                (UNP / f"{k}.a3m").write_text(a3m)
            print(f"  unpaired {min(i+20, len(keys))}/{len(keys)}", flush=True)

    # ---- 2. build the two MSA variants
    (OUT / "msa_on").mkdir(parents=True, exist_ok=True)
    (OUT / "msa_off").mkdir(parents=True, exist_ok=True)
    manifest = []
    for c in cids:
        r = rows[c]
        seqs = [e["protein"]["sequence"] for e in r["sequences"] if "protein" in e]
        pa3m = PROBE / "tmp" / f"{c}_pairgreedy-env" / "pair.a3m"
        if not pa3m.exists():
            print(f"  ! no pair.a3m for {c}")
            continue
        blocks = parse_pair_a3m(pa3m, seqs)
        if any(not b.strip() for b in blocks):
            print(f"  ! empty paired block for {c} — skipped")
            continue

        ok = True
        for idx, s in enumerate(seqs):
            uf = UNP / f"{sha(s)}.a3m"
            if not uf.exists():
                ok = False
                break
            unp = a3m_seqs(uf.read_text())
            paired = a3m_seqs(blocks[idx])[:MAX_PAIRED]
            keys = [i for i, x in enumerate(paired) if x != "-" * len(x)]
            paired = [x for x in paired if x != "-" * len(x)]

            # ON: paired + unpaired   (mirrors boltz/main.py compute_msa)
            tail = unp[: MAX_TOTAL - len(paired)]
            if paired:
                tail = tail[1:]
            on = ["key,sequence"] + \
                 [f"{k},{v}" for k, v in zip(keys, paired)] + \
                 [f"-1,{v}" for v in tail]
            (OUT / "msa_on" / f"{c}_{'AB'[idx]}.csv").write_text("\n".join(on))

            # OFF: unpaired only
            off = ["key,sequence"] + [f"-1,{v}" for v in unp[:MAX_TOTAL]]
            (OUT / "msa_off" / f"{c}_{'AB'[idx]}.csv").write_text("\n".join(off))
        if ok:
            manifest.append({
                "complex_id": c,
                "group": group(r),
                "source": r["source"],
                "structure_path": r["structure_path"],
                "n_tokens": r["n_tokens"],
                "ligand_smiles": [e["ligand"]["smiles"] for e in r["sequences"]
                                  if "ligand" in e][0],
                "sequences": seqs,
            })

    (OUT / "test_manifest.json").write_text(json.dumps(manifest, indent=1))
    from collections import Counter
    print(f"\nwrote {len(manifest)} complexes -> {OUT}")
    print("  groups:", dict(Counter(m["group"] for m in manifest)))
    print("  msa_on / msa_off csv pairs written")


if __name__ == "__main__":
    main()

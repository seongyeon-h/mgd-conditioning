#!/usr/bin/env python
"""Collect the unpaired MSAs the MGTBind rows still need.

Same content-addressed layout as the team worker, so results merge by copy.
"""
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"
JOBS = D / "boltz_cache_input" / "msa_jobs_mgtbind_rest.json"
OUT = D / "msa_worker" / "out" / "raw_unpaired"
TMP = D / "msa_worker" / "out" / "tmp"
MM = ROOT / "boltz2" / "src" / "boltz" / "data" / "msa" / "mmseqs2.py"

spec = importlib.util.spec_from_file_location("_m", MM)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
run = mod.run_mmseqs2

jobs = json.loads(JOBS.read_text())
OUT.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)
todo = [k for k in sorted(jobs) if not (OUT / f"{k}.a3m").exists()]
print(f"MGTBind(나머지) MSA: {len(jobs)} jobs, {len(todo)} still needed", flush=True)

t0 = time.time()
for i in range(0, len(todo), 20):
    chunk = todo[i:i + 20]
    for attempt in range(5):
        try:
            res = run([jobs[k] for k in chunk], TMP / f"mgtr_{chunk[0]}",
                      use_env=True, use_pairing=False,
                      host_url="https://api.colabfold.com")
            break
        except Exception as e:                                # noqa: BLE001
            if attempt == 4:
                raise
            w = 20 * 2 ** attempt + random.uniform(0, 5)
            print(f"  ! {type(e).__name__}: {e} — retry in {w:.0f}s", flush=True)
            time.sleep(w)
    for k, a3m in zip(chunk, res):
        (OUT / f"{k}.a3m").write_text(a3m)
    n = i + len(chunk)
    print(f"  {n}/{len(todo)}  ({(time.time()-t0)/n:.0f}s each)", flush=True)
    time.sleep(1)

print(f"done in {(time.time()-t0)/60:.1f} min")

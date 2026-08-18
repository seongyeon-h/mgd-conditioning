#!/usr/bin/env python
"""Prepare the distogram probe: which TOKEN pairs are the native interface?

The question this feeds: when the denoiser places the two chains 35 A apart and
recovers zero native contacts, did the cached pair representation z already know
the right answer? The frozen distogram head is a single Linear(128, 64) read
straight off z, so it tells us what z believes about every pairwise distance —
independently of the denoiser.

  head says "close" on failed complexes  ->  z was right, the denoiser ignored it
  head says "far"  on failed complexes  ->  z itself is wrong

Runs locally (ground truth is here); emits a small JSON of token-index pairs so
the server side only needs the cached z, never the structures.

Token layout was verified 8/8 against `n_tokens`:
    [chain A residues][chain B residues][ligand atoms]
so query position qp maps to token qp in chain A and len(A)+qp in chain B.

The distogram's reference atom is CB (CA for glycine) — `res_to_disto_atom_id`
indexes exactly the atom `score_pilot.load()` already stores as `rep`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_pilot import DATA, coverage, load_native, map_to_query  # noqa: E402

CONTACT = 8.0
FAR = 20.0          # control set: pairs that genuinely should be far apart
MAX_PAIRS = 4000    # cap per complex so the JSON stays small


def main():
    rows = [json.loads(l) for l in
            (DATA / "pilot" / "pilot_cache_input.jsonl").open(encoding="utf-8")]
    scores = {s["complex_id"]: s for s in
              (json.loads(l) for l in
               (DATA / "pilot" / "scores.jsonl").open(encoding="utf-8"))}

    out, skipped = [], 0
    for r in rows:
        cid = r["complex_id"]
        if cid not in scores:
            skipped += 1
            continue
        native = DATA / r["structure_path"]
        if not native.exists():
            skipped += 1
            continue
        queries = [e["protein"]["sequence"] for e in r["sequences"]
                   if "protein" in e]
        if len(queries) < 2:
            skipped += 1
            continue
        try:
            nat, _ = load_native(native)
        except Exception:                                       # noqa: BLE001
            skipped += 1
            continue

        # best chain pair by contact count — copies must not be mixed
        cands = []
        for q in queries:
            c = [(coverage(d["seq"], q), n) for n, d in nat.items()
                 if len(d["seq"]) >= 4]
            cands.append([n for cov, n in sorted(c, reverse=True) if cov > 0.6])
        if not all(cands):
            skipped += 1
            continue
        best, nbest = None, -1
        for a in cands[0][:4]:
            for b in cands[1][:4]:
                if a == b:
                    continue
                d = np.linalg.norm(nat[a]["rep"][:, None] - nat[b]["rep"][None],
                                   axis=-1)
                n = int((d < CONTACT).sum())
                if n > nbest:
                    best, nbest = (a, b), n
        if best is None or nbest < 5:
            skipped += 1
            continue

        ca, cb = best
        ma = map_to_query(nat[ca]["seq"], queries[0])   # native idx -> query pos
        mb = map_to_query(nat[cb]["seq"], queries[1])
        ia = np.array(sorted(ma)); ib = np.array(sorted(mb))
        qa = np.array([ma[i] for i in ia]); qb = np.array([mb[i] for i in ib])
        A = nat[ca]["rep"][ia]; B = nat[cb]["rep"][ib]
        d = np.linalg.norm(A[:, None] - B[None], axis=-1)

        off = len(queries[0])                          # chain B token offset
        pairs, kind, dist = [], [], []
        ci, cj = np.where(d < CONTACT)
        fi, fj = np.where(d > FAR)
        if len(ci) > MAX_PAIRS:
            sel = np.linspace(0, len(ci) - 1, MAX_PAIRS).astype(int)
            ci, cj = ci[sel], cj[sel]
        if len(fi) > MAX_PAIRS:
            sel = np.linspace(0, len(fi) - 1, MAX_PAIRS).astype(int)
            fi, fj = fi[sel], fj[sel]
        for i, j in zip(ci, cj):
            pairs.append([int(qa[i]), int(off + qb[j])]); kind.append(1)
            dist.append(float(d[i, j]))
        for i, j in zip(fi, fj):
            pairs.append([int(qa[i]), int(off + qb[j])]); kind.append(0)
            dist.append(float(d[i, j]))
        if sum(kind) < 5:
            skipped += 1
            continue

        out.append({"complex_id": cid, "role": r["role"],
                    "n_tokens": r["n_tokens"], "len_a": len(queries[0]),
                    "dockq": scores[cid]["dockq"], "fnat": scores[cid]["fnat"],
                    "lrms": scores[cid]["lrms"],
                    "pairs": pairs, "is_contact": kind,
                    "true_dist": [round(x, 2) for x in dist]})

    p = DATA / "pilot" / "distogram_probe_input.json"
    json.dump(out, p.open("w"), separators=(",", ":"))
    n_c = sum(sum(x["is_contact"]) for x in out)
    n_f = sum(len(x["is_contact"]) - sum(x["is_contact"]) for x in out)
    print(f"complexes {len(out)}  skipped {skipped}")
    print(f"  contact pairs (<{CONTACT} A): {n_c}")
    print(f"  far pairs    (>{FAR} A): {n_f}   [control]")
    print(f"  failed complexes (DockQ<0.10): "
          f"{sum(1 for x in out if x['dockq'] < 0.10)}")
    print(f"-> {p}  ({p.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()

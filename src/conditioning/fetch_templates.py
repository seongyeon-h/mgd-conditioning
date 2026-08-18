#!/usr/bin/env python
"""Find a pre-cutoff structural template for each chain of a target.

Boltz does NO template search of its own — `templates: [{cif: ...}]` in the YAML
takes a file you supply (schema.py:1603). So this builds that list.

Why it matters here: the frozen trunk's z carries essentially no interface signal
for 41 of the 42 MGBench failures (head R-precision median 0.000 against 0.952 on
the successes). An adapter operating on z cannot create information that is not
there, so the question moved upstream — does the trunk fail because we withheld
templates? Templates were fixed OFF as a control variable from EXP-02 onward.

Two sources, in order:

  local   our own cached training structures. Instant, and for some families it
          is enough — 8TB*'s two chains match training structures at 0.997 and
          0.994 identity. But NOT for 8BU* (best local match 0.18/0.29), which
          is the largest failure family, because de-leaking removed exactly the
          structures that would have matched.

  RCSB    sequence search restricted to a release date before the model's
          training cutoff, excluding the target's own entry. This is what an
          honest inference-time template pipeline does.

The date filter is not optional. A template released after 2023-06-01 would leak
knowledge the frozen backbone could not have had, and the whole point is to ask
what the backbone could do with legitimately available structures.
"""
from __future__ import annotations

import argparse
import difflib
import json
import time
from pathlib import Path

import requests

RCSB_SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_FILE = "https://files.rcsb.org/download/{}.cif"
CUTOFF = "2023-06-01"


def local_candidates(manifest: Path, roles=("train", "train_newpdb", "train_mgtbind")):
    out = []
    for line in manifest.open(encoding="utf-8"):
        r = json.loads(line)
        if r.get("role") not in roles:
            continue
        for e in r.get("sequences") or []:
            if isinstance(e, dict) and "protein" in e:
                s = e["protein"].get("sequence", "")
                if len(s) >= 50:
                    out.append((r["complex_id"], s))
    return out


def best_local(query: str, cands, min_ident: float):
    best = (0.0, None)
    for cid, s in cands:
        if abs(len(s) - len(query)) > 0.25 * len(query):
            continue
        sm = difflib.SequenceMatcher(None, query, s, autojunk=False)
        if sm.quick_ratio() <= best[0]:
            continue
        r = sm.ratio()
        if r > best[0]:
            best = (r, cid)
    return best if best[0] >= min_ident else (best[0], None)


def rcsb_search(seq: str, exclude_pdb: str, identity=0.5, rows=10):
    """Sequence search, entries released strictly before the cutoff."""
    q = {
        "query": {"type": "group", "logical_operator": "and", "nodes": [
            {"type": "terminal", "service": "sequence", "parameters": {
                "evalue_cutoff": 0.1, "identity_cutoff": identity,
                "sequence_type": "protein", "value": seq}},
            {"type": "terminal", "service": "text", "parameters": {
                "attribute": "rcsb_accession_info.initial_release_date",
                "operator": "less", "value": CUTOFF}},
        ]},
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": rows},
                            "results_content_type": ["experimental"]},
    }
    try:
        r = requests.post(RCSB_SEARCH, json=q, timeout=40)
        if r.status_code != 200:
            return []
        hits = [h["identifier"] for h in r.json().get("result_set", [])]
    except Exception:                                          # noqa: BLE001
        return []
    return [h for h in hits if h.upper() != exclude_pdb.upper()]


def download(pdb_id: str, dst: Path) -> Path | None:
    out = dst / f"{pdb_id}.cif"
    if out.exists() and out.stat().st_size > 5000:
        return out
    try:
        r = requests.get(RCSB_FILE.format(pdb_id), timeout=90)
        if r.status_code != 200 or len(r.content) < 5000:
            return None
        out.write_bytes(r.content)
        return out
    except Exception:                                          # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--role", default="mgbench88")
    ap.add_argument("--only", default="",
                    help="comma-separated substrings; restrict to these targets")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--local-structures", type=Path, default=None,
                    help="directory of <PDB>.cif to satisfy local hits from")
    ap.add_argument("--min-local-ident", type=float, default=0.90)
    ap.add_argument("--max-per-chain", type=int, default=1)
    ap.add_argument("--sleep", type=float, default=0.4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cif_dir = args.out / "cif"
    cif_dir.mkdir(exist_ok=True)

    rows = [json.loads(l) for l in args.manifest.open(encoding="utf-8")]
    tgt = [r for r in rows if r.get("role") == args.role]
    if args.only:
        pats = [p.strip() for p in args.only.split(",") if p.strip()]
        tgt = [r for r in tgt if any(p in r["complex_id"] for p in pats)]
    print(f"targets: {len(tgt)}")
    cands = local_candidates(args.manifest)
    print(f"local candidate sequences: {len(cands)}")

    mapping = {}
    for i, r in enumerate(tgt):
        cid = r["complex_id"]
        pdb = cid.replace("MGBENCH_", "").split("_")[0]
        seqs = [e["protein"]["sequence"] for e in (r.get("sequences") or [])
                if isinstance(e, dict) and "protein" in e]
        picked, notes = [], []
        for ci, q in enumerate(seqs):
            if len(q) < 50:
                notes.append(f"chain{ci}:too_short"); continue
            ident, hit = best_local(q, cands, args.min_local_ident)
            src = None
            if hit and args.local_structures:
                lp = args.local_structures / f"{hit.split('_')[0]}.cif"
                if lp.exists():
                    src = lp
                    notes.append(f"chain{ci}:local {hit} {ident:.3f}")
            if src is None:
                ids = rcsb_search(q, pdb)
                time.sleep(args.sleep)
                for h in ids[:args.max_per_chain]:
                    p = download(h, cif_dir)
                    if p:
                        src = p
                        notes.append(f"chain{ci}:rcsb {h}")
                        break
                if src is None:
                    notes.append(f"chain{ci}:NONE (local {ident:.3f})")
            if src is not None and str(src) not in picked:
                picked.append(str(src))
        mapping[cid] = {"templates": picked, "notes": notes}
        print(f"  [{i+1}/{len(tgt)}] {cid:<18} {len(picked)} template(s)  "
              + " | ".join(notes), flush=True)

    outp = args.out / "templates.json"
    outp.write_text(json.dumps(mapping, indent=1), encoding="utf-8")
    got = sum(1 for v in mapping.values() if v["templates"])
    print(f"\n-> {outp}   {got}/{len(mapping)} targets have at least one template")


if __name__ == "__main__":
    main()

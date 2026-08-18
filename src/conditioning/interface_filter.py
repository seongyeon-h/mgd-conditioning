#!/usr/bin/env python
"""Tag every row with the quality of its ground-truth protein-protein interface.

Some DeepTernary "ternary complexes" are chain pairs pulled out of large
assemblies whose two chains never actually touch — they were connected through
subunits that got stripped away (1V54 has ZERO inter-chain contacts; its two
chains are held together only by the ligand). Such rows cannot teach interface
geometry: the ground truth contains no relative placement to learn.

Nothing is dropped. Each row gains `qc.interface`:
    n_contacts       CB-CB pairs under 8 A between the two protein chains
    n_iface_res      residues involved
    lig_bridges      does the ligand touch BOTH chains (<5 A)
    grade            ok | weak | none | no_structure
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, OrderedDict
from difflib import SequenceMatcher
from multiprocessing import Pool
from pathlib import Path

import numpy as np

AA3 = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
       "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
       "MSE"}
JUNK = {"HOH", "WAT"}
AA1 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E",
       "GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F",
       "PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M"}
CONTACT = 8.0
LIG_CUT = 5.0
MIN_OK = 10          # >= this many contacts is a usable interface


def parse(path: Path):
    """chain -> CB/CA coords ; het -> list of (resname, coords)"""
    ch, het, seen = OrderedDict(), [], set()
    suffix = path.suffix.lower()
    if suffix == ".cif":
        cols, rows, inloop = [], [], False
        for ln in path.open(errors="ignore"):
            s = ln.strip()
            if s.startswith("_atom_site."):
                cols.append(s.split(".", 1)[1]); inloop = True; continue
            if inloop:
                if s.startswith(("#", "loop_", "_")):
                    if cols and rows:
                        break
                    continue
                if s:
                    f = s.split()
                    if len(f) >= len(cols):
                        rows.append(f)
        i = {c: k for k, c in enumerate(cols)}

        def g(*n):
            for x in n:
                if x in i:
                    return i[x]
            return None
        gi, ci, ri, si = g("group_PDB"), g("auth_asym_id", "label_asym_id"), \
            g("auth_comp_id", "label_comp_id"), g("auth_seq_id", "label_seq_id")
        ai, xi, yi, zi = g("label_atom_id", "auth_atom_id"), g("Cartn_x"), \
            g("Cartn_y"), g("Cartn_z")
        it = ((r[gi], r[ci], r[ri], r[si], r[ai],
               (float(r[xi]), float(r[yi]), float(r[zi]))) for r in rows)
    else:
        def gen():
            for ln in path.open(errors="ignore"):
                rec = ln[:6].strip()
                if rec in ("ATOM", "HETATM"):
                    yield (rec, ln[21], ln[17:20].strip(), ln[22:27].strip(),
                           ln[12:16].strip(),
                           (float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
        it = gen()

    seqs = OrderedDict()
    for rec, c, rn, sq, an, xyz in it:
        if rec == "ATOM" and rn in AA3:
            if an == "CB" or (rn == "GLY" and an == "CA"):
                k = (c, sq)
                if k in seen:
                    continue
                seen.add(k)
                ch.setdefault(c, []).append(xyz)
                seqs.setdefault(c, []).append(AA1.get(rn, "X"))
        elif rec == "HETATM" and rn not in JUNK:
            het.append((rn, xyz))
    return ({c: np.array(v, float) for c, v in ch.items()},
            {c: "".join(v) for c, v in seqs.items()}, het)


def candidates(cseqs, q, thresh=0.6):
    """All native chains that plausibly are this query, best first."""
    out = []
    for c, s in cseqs.items():
        if len(s) < 3:
            continue
        sc = 1.0 if s == q else (0.95 if (s in q or q in s) else
                                 SequenceMatcher(None, s, q,
                                                 autojunk=False).ratio())
        if sc >= thresh:
            out.append((sc, c))
    return [c for _, c in sorted(out, reverse=True)]


def best_pair(coords, cseqs, queries):
    """Pick the chain PAIR with the most contacts.

    Asymmetric units routinely hold several copies of the same complex — 8BU1
    has (A,B,C), (D,E,F), (G,H,I). Choosing each chain greedily can take chain
    D from copy 2 and chain B from copy 1, which of course never touch. Score
    every admissible pairing and keep the best.
    """
    if queries and len(queries) >= 2 and cseqs:
        ca = candidates(cseqs, queries[0])[:6]
        cb = candidates(cseqs, queries[1])[:6]
        best, bestn = None, -1
        for x in ca:
            for y in cb:
                if x == y:
                    continue
                A, B = coords[x], coords[y]
                if len(A) < 3 or len(B) < 3:
                    continue
                n = int((np.linalg.norm(A[:, None] - B[None], axis=-1)
                         < CONTACT).sum())
                if n > bestn:
                    best, bestn = (x, y), n
        if best:
            return [(best[0], coords[best[0]]), (best[1], coords[best[1]])]
    return sorted(coords.items(), key=lambda kv: -len(kv[1]))[:2]


def grade_row(args):
    row, root = args
    sp = row.get("structure_path")
    cid = row["complex_id"]
    if not sp:
        return cid, {"grade": "no_structure"}
    p = Path(root) / sp
    if p.is_dir():                                    # MGTBind folder
        cands = sorted(p.glob("*_protein.pdb")) or sorted(p.glob("*_asym.pdb")) \
            or sorted(p.glob("*.cif"))
        if not cands:
            return cid, {"grade": "no_structure"}
        p = cands[0]
    if not p.exists():
        return cid, {"grade": "no_structure"}
    try:
        ch, cseqs, het = parse(p)
    except Exception as e:                            # noqa: BLE001
        return cid, {"grade": "no_structure", "err": type(e).__name__}

    queries = [e["protein"]["sequence"] for e in row.get("sequences", [])
               if "protein" in e]
    big = best_pair(ch, cseqs, queries)
    if len(big) < 2 or min(len(v) for _, v in big) < 3:
        return cid, {"grade": "none", "n_contacts": 0, "note": "fewer than 2 chains"}
    A, B = big[0][1], big[1][1]
    d = np.linalg.norm(A[:, None] - B[None], axis=-1)
    m = d < CONTACT
    n = int(m.sum())
    lig = np.array([h[1] for h in het], float) if het else None
    bridge = None
    if lig is not None and len(lig):
        da = (np.linalg.norm(lig[:, None] - A[None], axis=-1) < LIG_CUT).any()
        db = (np.linalg.norm(lig[:, None] - B[None], axis=-1) < LIG_CUT).any()
        bridge = bool(da and db)
    return cid, {
        "n_contacts": n,
        "n_iface_res": int(m.any(1).sum() + m.any(0).sum()),
        "lig_bridges": bridge,
        "grade": "ok" if n >= MIN_OK else ("weak" if n > 0 else "none"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path,
                    default=Path(r"C:\Users\Hwang\Desktop\황성연\aigen\data"))
    ap.add_argument("--files", nargs="*",
                    default=["cache_input.jsonl", "cache_input_mgtbind.jsonl"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    for fn in args.files:
        path = args.root / "boltz_cache_input" / fn
        if not path.exists():
            print(f"skip missing {fn}")
            continue
        rows = [json.loads(l) for l in path.open(encoding="utf-8")]
        print(f"\n{fn}: {len(rows)} rows")
        with Pool(args.workers) as pool:
            res = dict(pool.map(grade_row, [(r, str(args.root)) for r in rows],
                                chunksize=100))
        for r in rows:
            r.setdefault("qc", {})["interface"] = res.get(
                r["complex_id"], {"grade": "no_structure"})
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        g = Counter(r["qc"]["interface"]["grade"] for r in rows)
        print("  grade:", dict(g))
        for role in sorted({r["role"] for r in rows}):
            s = [r for r in rows if r["role"] == role]
            gg = Counter(x["qc"]["interface"]["grade"] for x in s)
            bad = gg.get("none", 0) + gg.get("weak", 0)
            print(f"    {role:22s} n={len(s):6d}  ok={gg.get('ok',0):6d}  "
                  f"weak={gg.get('weak',0):5d}  none={gg.get('none',0):5d}  "
                  f"no_struct={gg.get('no_structure',0):5d}   unusable={100*bad/max(len(s),1):5.1f}%")
        cs = [r["qc"]["interface"].get("n_contacts", 0) for r in rows
              if r["qc"]["interface"]["grade"] in ("ok", "weak", "none")]
        if cs:
            print(f"  contacts median={np.median(cs):.0f}  p10={np.percentile(cs,10):.0f}")


if __name__ == "__main__":
    main()

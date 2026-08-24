#!/usr/bin/env python
"""E-R6 판독 — 사전등록 규칙을 그대로 적용한다."""
import io, json, re, sys
import numpy as np

BAD = ["7EG1","8JYC","8JYE","8TBF","8TBG","8TBH","8TBI","8TBK","8TBM","8TBN",
       "9BGH","9BHO","9BHP","9BHQ","9BI1","9BI2"]
pdb = lambda c: re.sub(r'^(MGBENCH|NEWPDB|MGD)_', '', c).split('_')[0].upper()

def load(f):
    d = {}
    try:
        for l in io.open(f, encoding="utf-8"):
            r = json.loads(l); d[pdb(r["complex_id"])] = r
    except FileNotFoundError:
        return None
    return d

def summ(name, d):
    if not d:
        print("%-6s (없음)" % name); return None
    v = [d[p] for p in BAD if p in d]
    ppi = sum(1 for r in v if r.get("dockq") is not None and float(r["dockq"]) >= 0.49)
    mg  = sum(1 for r in v if r.get("lig_rmsd") is not None and float(r["lig_rmsd"]) < 2.0)
    lm  = np.median([float(r["lig_rmsd"]) for r in v if r.get("lig_rmsd") is not None]) if v else float("nan")
    dm  = np.median([float(r["dockq"]) for r in v if r.get("dockq") is not None]) if v else float("nan")
    print("%-6s n=%2d  PPI %2d/%d  MG %2d/%d  DockQ중앙 %.3f  lig중앙 %6.2f A"
          % (name, len(v), ppi, len(v), mg, len(v), dm, lm))
    return ppi, len(v)

if __name__ == "__main__":
    sd = sys.argv[1] if len(sys.argv) > 1 else "17"
    print("=== E-R6 · 결함 16개 위에서 ===")
    summ("c10", load("data/ec_score_s17_c10.jsonl"))
    summ("lgc", load("data/lig_score_s17_lgc.jsonl"))
    r = summ("fxo", load("data/fix_score_s%s_fxo.jsonl" % sd))
    summ("fxw", load("data/fix_score_s%s_fxw.jsonl" % sd))
    if r:
        p, n = r
        print("\n사전등록 판정:", "R 의 정의 무효 (>=8)" if p >= 8 else
              ("진짜 잔여 실패군 (<=3)" if p <= 3 else "부분 무효 (4~7) — 재층화"))

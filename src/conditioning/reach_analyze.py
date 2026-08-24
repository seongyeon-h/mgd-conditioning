#!/usr/bin/env python
"""E-S1 판독 — 조건화는 조종인가 선택인가.

제약 없이 뽑은 10 표본에서, **걸지 않은** c10 의 접촉 10쌍이 우연히 충족되는지 잰다.
사전등록(로그 2절):
  AUC(U -> C>=0.6) >= 0.80  ⇒ H-S 지지 (조건화는 선택)
  AUC <= 0.60               ⇒ H-S 기각
"""
from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_contact_satisfaction import CON, resmap  # noqa: E402

C10_Y = Path("data/ec_arms/c10")
UN = Path("data/pred_un0")          # 로컬로 받은 reach_flat/s17/un0
R22 = ["7EG1", "8EWV", "8JYC", "8JYE", "8OV6", "8PPZ", "8TBF", "8TBG", "8TBH", "8TBI",
       "8TBK", "8TBM", "8TBN", "8TNQ", "8TNR", "8VOJ", "9BGH", "9BHO", "9BHP", "9BHQ",
       "9BI1", "9BI2"]


def sat_of(cif, cons):
    R = resmap(cif)
    d = []
    for c1, i1, c2, i2, md in cons:
        A = R.get(c1, {}).get(int(i1)); B = R.get(c2, {}).get(int(i2))
        if A is None or B is None:
            continue
        d.append((float(np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)).min()),
                  float(md)))
    if not d:
        return None
    return sum(1 for x, m in d if x <= m) / len(d), float(np.median([x for x, _ in d]))


def auc(pos, neg):
    """Mann-Whitney U 기반 AUC. 동점은 0.5."""
    if not pos or not neg:
        return None
    s = 0.0
    for a in pos:
        for b in neg:
            s += 1.0 if a > b else (0.5 if a == b else 0.0)
    return s / (len(pos) * len(neg))


def main():
    rows = []
    for pdb in R22:
        y = C10_Y / ("MGBENCH_%s.yaml" % pdb)
        p = UN / ("MGBENCH_%s" % pdb)
        if not y.exists() or not p.is_dir():
            continue
        cons = CON.findall(y.read_text(encoding="utf-8"))
        if not cons:
            continue
        vals = []
        for cif in sorted(p.glob("*.cif")):
            r = sat_of(cif, cons)
            if r:
                vals.append(r)
        if not vals:
            continue
        s = [v[0] for v in vals]
        rows.append(dict(pdb=pdb, n=len(vals), U=max(s), mean=float(np.mean(s)),
                         best_med=vals[int(np.argmax(s))][1]))
    if not rows:
        print("측정 없음 — 예측이 아직 없다"); return

    # C: c10 이 실제 달성한 충족률
    from check_contact_satisfaction import run, ARMS
    C = {p: k / n for p, n, k, _ in run("c10", *ARMS["c10"])[3]}

    print("%-6s %-6s %-8s %-8s %-10s %s" % ("PDB", "표본", "U(최대)", "평균", "C(c10)", "판정"))
    pos, neg = [], []
    for r in rows:
        c = C.get(r["pdb"])
        tag = "-" if c is None else ("C높음" if c >= 0.6 else "C낮음")
        if c is not None:
            (pos if c >= 0.6 else neg).append(r["U"])
        print("%-6s %-6d %-8.2f %-8.2f %-10s %s"
              % (r["pdb"], r["n"], r["U"], r["mean"],
                 "%.2f" % c if c is not None else "—", tag))
    a = auc(pos, neg)
    print("\n무제약 U 로 'c10 이 제약을 지켰는가'를 예측: AUC = %s  (양성 %d, 음성 %d)"
          % ("%.3f" % a if a is not None else "계산 불가", len(pos), len(neg)))
    if a is not None:
        print("사전등록 판정:",
              "H-S 지지 — 조건화는 선택이다 (AUC>=0.80)" if a >= 0.80 else
              ("H-S 기각 — 조건화는 조종한다 (AUC<=0.60)" if a <= 0.60 else
               "미결 (0.60<AUC<0.80) — 표본을 N=20 으로 올린다"))
    io.open("data/_reach_sat.json", "w", encoding="utf-8").write(
        json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

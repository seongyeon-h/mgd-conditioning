#!/usr/bin/env python
"""E-S5 · 무제약 표집이 **조건화의 이득**을 예측하는가.

E-S1 이 확립한 것: 조건화는 조종한다(무제약 U 0.10 → 제약 C 1.00). 그리고 두 체제가 있다
(정상 7 은 U 중앙 0.80 = 모델이 이미 만든다, 결함 15 는 0.10 = 못 만든다).

실용적으로 중요한 질문은 이것이다:
  **제약을 걸기 전에, 무제약 표본만 보고 조건화가 도움이 될지 알 수 있는가.**

측정
  U        = 무제약 10 표본 중 c10 접촉쌍의 최대 충족률 (정답 불필요)
  DockQ_un = 무제약 10 표본의 **best-of-10** DockQ (오라클 선택 — 조건화에 불리한 엄격한 기준)
  DockQ_c  = c10 (조건화) 의 DockQ
  이득     = DockQ_c − DockQ_un

가설 H-S5: **U 가 낮을수록 이득이 크다.** 모델이 혼자 못 가는 곳에서 조건화가 일한다.
  Spearman rho(U, 이득) ≤ −0.5 이고 p<0.05 이면 지지.
"""
from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

R22 = ["7EG1", "8EWV", "8JYC", "8JYE", "8OV6", "8PPZ", "8TBF", "8TBG", "8TBH", "8TBI",
       "8TBK", "8TBM", "8TBN", "8TNQ", "8TNR", "8VOJ", "9BGH", "9BHO", "9BHP", "9BHQ",
       "9BI1", "9BI2"]
BAD = set("8JYC 8JYE 8TBF 8TBG 8TBH 8TBI 8TBK 8TBM 8TBN 9BGH 9BHO 9BHP 9BHQ 9BI1 9BI2".split())

pdb = lambda c: re.sub(r"^(MGBENCH|NEWPDB|MGD)_", "", c).split("_")[0].upper()


def load(f):
    d = {}
    for l in io.open("data/%s.jsonl" % f, encoding="utf-8"):
        r = json.loads(l)
        d[pdb(r["complex_id"])] = r
    return d


def main():
    raw = json.load(io.open("data/_reach_sat_all.json", encoding="utf-8"))
    U = {k: max(r["sat"] for r in v) for k, v in raw.items()}
    un = load("reach_score_s17_un0_oracle")
    c10 = load("ec_score_s17_c10")

    rows = []
    print("%-6s %-6s %-11s %-11s %-9s %s"
          % ("PDB", "U", "무제약(10중최선)", "c10(조건화)", "이득", "층"))
    for p in R22:
        a, b, u = un.get(p), c10.get(p), U.get(p)
        if not a or not b or u is None:
            continue
        da = a.get("dockq"); db = b.get("dockq")
        if da is None or db is None:
            continue
        da, db = float(da), float(db)
        rows.append((p, u, da, db, db - da, p in BAD))
        print("%-6s %-6.2f %-11.3f %-11.3f %-+9.3f %s"
              % (p, u, da, db, db - da, "결함" if p in BAD else "정상"))

    Uv = np.array([r[1] for r in rows])
    G = np.array([r[4] for r in rows])
    rho, pv = stats.spearmanr(Uv, G)
    print("\n=== H-S5 판정 ===")
    print("  Spearman rho(U, 이득) = %.3f, p = %.4f  (n=%d)" % (rho, pv, len(rows)))
    print("  판정:", "H-S5 지지 (rho<=-0.5, p<0.05)" if (rho <= -0.5 and pv < 0.05)
          else "H-S5 미지지")

    lo = [r[4] for r in rows if r[1] <= 0.2]
    hi = [r[4] for r in rows if r[1] > 0.2]
    print("\n  U<=0.20 (모델이 혼자 못 감) n=%d : 이득 중앙 %+.3f" % (len(lo), np.median(lo)))
    print("  U> 0.20 (모델이 이미 감)   n=%d : 이득 중앙 %+.3f" % (len(hi), np.median(hi)))

    rng = np.random.default_rng(0)
    d = np.array(lo); e = np.array(hi)
    bs = [np.median(d[rng.integers(0, len(d), len(d))])
          - np.median(e[rng.integers(0, len(e), len(e))]) for _ in range(10000)]
    q = np.percentile(bs, [2.5, 97.5])
    print("  두 군 이득 차이: %+.3f  95%% CI [%+.3f, %+.3f]  %s"
          % (np.median(lo) - np.median(hi), q[0], q[1],
             "유의" if (q[0] > 0) == (q[1] > 0) else "유의하지 않음"))

    print("\n  무제약 best-of-10 로 PPI 성공: %d / %d"
          % (sum(1 for r in rows if r[2] >= 0.49), len(rows)))
    print("  c10 조건화로 PPI 성공        : %d / %d"
          % (sum(1 for r in rows if r[3] >= 0.49), len(rows)))


if __name__ == "__main__":
    main()

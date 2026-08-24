#!/usr/bin/env python
"""E-S1 사전등록 판정 — 조건화는 조종인가 선택인가.

U = 무제약 10 표본 중 c10 접촉쌍의 **최대** 충족률 (제약을 걸지 않고 잰 값)
C = c10 이 제약을 걸고 실제 달성한 충족률
사전등록: AUC(U -> C>=0.6) >= 0.80 이면 H-S(선택) 지지, <= 0.60 이면 기각.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_contact_satisfaction import ARMS, run  # noqa: E402

BAD = "8JYC 8JYE 8TBF 8TBG 8TBH 8TBI 8TBK 8TBM 8TBN 9BGH 9BHO 9BHP 9BHQ 9BI1 9BI2".split()
OK = ["7EG1", "8EWV", "8OV6", "8PPZ", "8TNQ", "8TNR", "8VOJ"]


def auc(pos, neg):
    if not pos or not neg:
        return None
    s = sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in pos for b in neg)
    return s / (len(pos) * len(neg))


def main():
    raw = json.load(io.open("data/_reach_sat_all.json", encoding="utf-8"))
    U = {k: max(r["sat"] for r in v) for k, v in raw.items()}
    Um = {k: float(np.mean([r["sat"] for r in v])) for k, v in raw.items()}
    C = {p: k / n for p, n, k, _ in run("c10", *ARMS["c10"])[3]}

    print("%-6s %-12s %-9s %-11s %s" % ("PDB", "U(무제약최대)", "U평균", "C(c10제약)", "변화"))
    pos, neg = [], []
    for p in BAD:
        u, c = U.get(p), C.get(p)
        if u is None or c is None:
            continue
        (pos if c >= 0.6 else neg).append(u)
        print("%-6s %-12.2f %-9.2f %-11.2f %+.2f" % (p, u, Um[p], c, c - u))
    a = auc(pos, neg)
    print("\n사전등록 주판정: AUC(U → C≥0.6) = %.3f  (양성 %d, 음성 %d)"
          % (a, len(pos), len(neg)))
    print("판정:", "H-S 지지 (≥0.80)" if a >= 0.80 else
          ("H-S 기각 (≤0.60)" if a <= 0.60 else "미결 (0.60~0.80)"))

    pu = [U[p] for p in BAD if p in U]
    pc = [C[p] for p in BAD if p in C]
    print("\n=== 더 중요한 대비 ===")
    print("결함 15 · 무제약 U : 중앙 %.2f  범위 %.2f~%.2f" % (np.median(pu), min(pu), max(pu)))
    print("결함 15 · 제약 C   : 중앙 %.2f  범위 %.2f~%.2f" % (np.median(pc), min(pc), max(pc)))

    print("\n=== 정상 7 의 무제약 U ===")
    for p in OK:
        if p in U:
            print("  %-6s U=%.2f  평균 %.2f" % (p, U[p], Um[p]))
    so = [U[p] for p in OK if p in U]
    ba = [U[p] for p in BAD if p in U]
    print("\n정상 U 중앙 %.2f  대  결함 U 중앙 %.2f   AUC(정상 vs 결함) = %.3f"
          % (np.median(so), np.median(ba), auc(so, ba)))


if __name__ == "__main__":
    main()

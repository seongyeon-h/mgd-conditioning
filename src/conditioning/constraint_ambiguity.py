#!/usr/bin/env python
"""E-S4 · 제약의 모호성 — 하나의 조립을 가리키는가, 여럿을 비슷하게 가리키는가.

E-S2/E-S3 가 남긴 것:
  · 조건화가 무제약보다 나빠진 넷은 제약이 **완벽히 충족 가능**(1.00)했다 — 불가능이 아니다
  · 포켓과 접촉의 **동시** 충족도 두 군이 같다(0.70) — 채널 충돌도 아니다
  · 그런데 최적 사본짝이 갈린다: 성공은 대부분 **A-C**, 실패는 **A-B/A-D**

새 가설 **H-S3 (모호성 가설)**: 대칭 사본이 여럿인 조립에서, 제약 집합이 **둘 이상의
사본짝을 비슷하게 잘 설명하면** 샘플러가 하나를 고르지 못하고 타협해 어느 쪽도 만족하지
못한다. 결정적인 제약(한 짝만 뚜렷하게 설명)은 통한다.

측정: 모든 사본짝의 접촉 충족률을 정렬해
  gap = (1등 충족률) − (2등 충족률)
가 작으면 모호, 크면 결정적.

🔴 사전등록 (결과 보기 전 고정)
  실패군의 gap 중앙 < 성공군의 gap 중앙 이고 AUC(gap → 성공) ≥ 0.75 이면 H-S3 지지
  AUC ≤ 0.60 이면 기각. 사이면 미결
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from constraint_feasibility import (CON, PROT, BAD, FAILED,  # noqa: E402
                                    deposit_chains, inverse_map)

# c10 이 실제로 달성한 접촉 충족률 (잔여 축 27.1, 씨드 17)
C10_ACHIEVED = {"8JYC": 0.44, "8JYE": 0.38, "8TBF": 0.60, "8TBG": 0.80, "8TBH": 1.00,
                "8TBI": 0.70, "8TBK": 0.80, "8TBM": 0.00, "8TBN": 0.80, "9BGH": 0.00,
                "9BHO": 0.00, "9BHP": 0.60, "9BHQ": 0.00, "9BI1": 0.20, "9BI2": 0.20}


def all_pairs(pdb, ydir):
    y = Path(ydir) / ("MGBENCH_%s.yaml" % pdb)
    if not y.exists():
        return None
    txt = y.read_text(encoding="utf-8")
    prot = dict((c.strip(), s) for c, s in PROT.findall(txt))
    cons = CON.findall(txt)
    if len(prot) < 2 or not cons:
        return None
    chains = deposit_chains(pdb)
    cand = {}
    for yc, yseq in prot.items():
        cand[yc] = [(ch, m) for ch in chains
                    for m, _ in [inverse_map(yseq, ch["seq"])] if m is not None]
    ycs = sorted(prot)
    if any(not cand[c] for c in ycs):
        return None
    out = []
    for cha, ma in cand[ycs[0]]:
        for chb, mb in cand[ycs[1]]:
            if cha["auth"] == chb["auth"]:
                continue
            M = {ycs[0]: (cha, ma), ycs[1]: (chb, mb)}
            d = []
            for c1, i1, c2, i2, md in cons:
                A, mA = M[c1]; B, mB = M[c2]
                ia = mA.get(int(i1)); ib = mB.get(int(i2))
                if ia is None or ib is None:
                    continue
                P = A["atoms"][ia - 1]; Q = B["atoms"][ib - 1]
                d.append((float(np.sqrt(((P[:, None, :] - Q[None, :, :]) ** 2)
                                        .sum(-1)).min()), float(md)))
            if d:
                out.append((sum(1 for x, m in d if x <= m) / len(d),
                            "%s-%s" % (cha["auth"], chb["auth"])))
    out.sort(reverse=True)
    return out


def auc(pos, neg):
    if not pos or not neg:
        return None
    s = sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in pos for b in neg)
    return s / (len(pos) * len(neg))


if __name__ == "__main__":
    ydir = sys.argv[1] if len(sys.argv) > 1 else "data/ec_arms/c10"
    print("제약 출처: %s\n" % ydir)
    print("%-6s %-8s %-8s %-7s %-30s %s"
          % ("PDB", "1등", "2등", "gap", "상위 짝들", "c10달성"))
    rows = []
    for p in BAD:
        r = all_pairs(p, ydir)
        if not r or len(r) < 2:
            print("  %-6s (짝 부족)" % p); continue
        gap = r[0][0] - r[1][0]
        ach = C10_ACHIEVED.get(p)
        rows.append((p, gap, ach, p in FAILED))
        top = "  ".join("%s %.2f" % (c, s) for s, c in r[:3])
        print("%-6s %-8.2f %-8.2f %-7.2f %-30s %.2f"
              % (p, r[0][0], r[1][0], gap, top, ach if ach is not None else -1))

    good = [g for _, g, a, _ in rows if a is not None and a >= 0.38]
    bad = [g for _, g, a, _ in rows if a is not None and a < 0.38]
    print("\n=== H-S3 판정 ===")
    print("  조건화 성공(달성≥0.38) n=%d : gap 중앙 %.2f" % (len(good), np.median(good)))
    print("  조건화 실패(달성<0.38) n=%d : gap 중앙 %.2f" % (len(bad), np.median(bad)))
    a = auc(good, bad)
    print("  AUC(gap → 성공) = %.3f" % a)
    print("  판정:", "H-S3 지지 (≥0.75)" if a >= 0.75 else
          ("H-S3 기각 (≤0.60)" if a <= 0.60 else "미결"))

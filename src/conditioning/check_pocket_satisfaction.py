#!/usr/bin/env python
"""교정 포켓이 **전달되었는가** — 음성 결과에 붕괴와 같은 의심을 적용한다.

fxo 는 PPI 0/15 · DockQ 0.041 로 무제약(0.033)과 구별되지 않는다. 두 읽기가 가능하다.
  (A) 제약이 전달됐는데도 소용없다  ⇒ 표적 교정은 이 15개를 구제하지 못한다 (진짜 음성)
  (B) 제약이 전달되지 않았다        ⇒ 음성은 통로에 관한 것이지 표적에 관한 것이 아니다

YAML 에 적힌 포켓 잔기와 예측된 리간드 사이 거리를 그대로 재서 가른다. 정답이 필요 없다.
비교 대상으로 **결함 포켓**(pocket_both)도 같은 방식으로 재면 '충족되지만 축퇴'인지 보인다.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from random_null import build_chains, load_atoms  # noqa: E402

ARM = Path(r"C:/Users/Hwang/Desktop/황성연/aigen/data/fix_arms/fxo")
PRED = Path(r"C:/Users/Hwang/Desktop/황성연/aigen/data/pred_fxo")

POCKET = re.compile(r"contacts:\s*\[(.*?)\]\s*\n\s*max_distance:\s*([\d.]+)", re.S)
BAD = ["8JYC", "8JYE", "8TBF", "8TBG", "8TBH", "8TBI", "8TBK", "8TBM", "8TBN",
       "9BGH", "9BHO", "9BHP", "9BHQ", "9BI1", "9BI2"]


def check(pdb):
    y = ARM / ("MGBENCH_%s.yaml" % pdb)
    pdir = PRED / ("MGBENCH_%s" % pdb)
    if not y.exists() or not pdir.exists():
        return None
    cifs = sorted(pdir.glob("*.cif"))
    if not cifs:
        return None
    m = POCKET.search(y.read_text(encoding="utf-8"))
    if not m:
        return None
    want = [(c, int(i)) for c, i in re.findall(r"\[(\w+),\s*(\d+)\]", m.group(1))]
    md = float(m.group(2))

    at = load_atoms(cifs[0])
    ch = build_chains(at, min_res=5)
    res = {}
    for cid, c in ch.items():
        keys = sorted(c.keys(), key=lambda s: int(s))
        res[c[keys[0]]["auth_asym"]] = {i + 1: np.asarray(c[k]["atoms"], float)
                                        for i, k in enumerate(keys)}
    lig = np.asarray([a["xyz"] for a in at if a["seq"] == "."], float)
    if not len(lig):
        return None
    d = []
    for c, i in want:
        A = res.get(c, {}).get(i)
        if A is None:
            continue
        d.append(float(np.sqrt(((A[:, None, :] - lig[None, :, :]) ** 2).sum(-1)).min()))
    if not d:
        return None
    d = np.array(d)
    return len(d), int((d <= md).sum()), float(np.median(d)), md


if __name__ == "__main__":
    print("%-6s %-8s %-8s %-10s %s" % ("PDB", "주장", "충족", "충족률", "실측 중앙"))
    T = S = 0
    meds = []
    for p in BAD:
        r = check(p)
        if not r:
            print("  %-6s (없음)" % p); continue
        n, ok, med, md = r
        T += n; S += ok; meds.append(med)
        print("%-6s %-8d %-8d %-10.0f%% %.1f A (주문 %.0f)" % (p, n, ok, 100 * ok / n, med, md))
    if T:
        print("\n합계 %d 중 %d 충족 = %.0f%% | 실측 거리 중앙 %.1f A"
              % (T, S, 100 * S / T, np.median(meds)))

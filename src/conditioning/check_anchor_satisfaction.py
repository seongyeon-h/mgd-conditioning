#!/usr/bin/env python
"""E-R9b · 앵커 제약이 지켜졌는가 — 정답 없이 읽는 판정.

lgp/lgb 에서 MG 가 안 움직였고 오히려 lig_rmsd 가 나빠졌다(7.50 -> 13.15/13.82).
두 가지 중 하나다.
  (A) 제약이 전달되지 않았다 --- 접촉 채널이 force 이전에 6 A 주문을 18.4 A 로 돌려준 것과 같은 부류
  (B) 제약은 지켜졌는데 우리가 **엉뚱한 잔기**를 지목했다 --- 서열 매핑 오류

충족률이 이 둘을 가른다. 이것이 이 프로젝트의 정답 없는 판정 지표다.
YAML 에 적힌 (리간드 원자, 단백질 사슬, 잔기 번호, max_distance) 를 예측 구조에서 그대로 재고,
같은 것을 **등재 구조**에서도 재서 우리가 지목한 잔기가 애초에 맞았는지 함께 본다.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from random_null import build_chains, load_atoms  # noqa: E402

ARMS = Path(r"C:/Users/Hwang/Desktop/황성연/aigen/data/lig_arms")
CIF = Path(r"C:/Users/Hwang/Desktop/황성연/aigen/data/MG-PDB & MGBench/cif_files/MGD")

CON = re.compile(
    r"-\s*contact:\s*\n\s*token1:\s*\[(\w+),\s*([^\]]+)\]\s*\n"
    r"\s*token2:\s*\[(\w+),\s*([^\]]+)\]\s*\n\s*max_distance:\s*([\d.]+)")


def atoms_by_chain(path):
    """예측/등재 CIF -> {사슬: {잔기 1-based 색인: 좌표배열}}, {사슬: {원자이름: 좌표}}"""
    at = load_atoms(path)
    ch = build_chains(at, min_res=5)
    res = {}
    for cid, c in ch.items():
        keys = sorted(c.keys(), key=lambda s: int(s))
        auth = c[keys[0]]["auth_asym"]
        res[auth] = {i + 1: np.asarray(c[k]["atoms"], float) for i, k in enumerate(keys)}
    lig = {}
    for a in at:
        if a["seq"] != ".":
            continue
        lig.setdefault(a["auth_asym"], {})[a["atom"]] = np.asarray(a["xyz"], float)
    return res, lig


def check(arm, pdb):
    y = ARMS / arm / ("MGBENCH_%s.yaml" % pdb)
    pred = Path(r"C:/Users/Hwang/Desktop/황성연/aigen/data/pred_%s" % arm) / ("MGBENCH_%s" % pdb)
    if not y.exists() or not pred.exists():
        return None
    cifs = sorted(pred.glob("*.cif"))
    if not cifs:
        return None
    cons = CON.findall(y.read_text(encoding="utf-8"))
    # 리간드-단백질 앵커만 (token2 가 숫자)
    anch = [(c1, a1.strip(), c2, int(a2), float(md))
            for c1, a1, c2, a2, md in cons if a2.strip().isdigit()]
    if not anch:
        return None
    pres, plig = atoms_by_chain(cifs[0])
    sat = 0
    dists = []
    for c1, a1, c2, ri, md in anch:
        lg = None
        for k, v in plig.items():
            if a1 in v:
                lg = v[a1]; break
        rr = pres.get(c2, {}).get(ri)
        if lg is None or rr is None:
            continue
        d = float(np.sqrt(((rr - lg[None, :]) ** 2).sum(1)).min())
        dists.append(d); sat += d <= md
    return len(dists), sat, (np.median(dists) if dists else None)


R = ["7EG1", "8EWV", "8JYC", "8JYE", "8OV6", "8PPZ", "8TBF", "8TBG", "8TBH", "8TBI",
     "8TBK", "8TBM", "8TBN", "8TNQ", "8TNR", "8VOJ", "9BGH", "9BHO", "9BHP", "9BHQ",
     "9BI1", "9BI2"]

if __name__ == "__main__":
    for arm in ("lgp", "lgb"):
        rows = [(p, check(arm, p)) for p in R]
        ok = [(p, r) for p, r in rows if r]
        if not ok:
            print("%s: 없음" % arm); continue
        tot = sum(r[0] for _, r in ok)
        good = sum(r[1] for _, r in ok)
        med = np.median([r[2] for _, r in ok if r[2] is not None])
        print("=== %s ===" % arm)
        print("  앵커 %d개 중 충족 %d (%.1f%%) | 실제 거리 중앙 %.1f A"
              % (tot, good, good / tot * 100, med))
        worst = sorted(ok, key=lambda t: -(t[1][2] or 0))[:5]
        print("  최악: " + ", ".join("%s %.1f A" % (p, r[2]) for p, r in worst))

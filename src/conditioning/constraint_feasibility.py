#!/usr/bin/env python
"""E-S2 · c10 의 접촉 제약이 애초에 충족 가능한가 — 등재 구조에서 직접 확인.

4.3 의 남은 후보: `8TBM·9BGH·9BHO·9BHQ` 에서 조건화가 무제약보다 나빠졌다(0.10 → 0.00, 25 Å).
분지 선호로는 설명되지 않았다. 남은 설명은 **제약 집합 자체가 불가능**하다는 것이다.

방법. c10 의 YAML 은 단백질 두 개(A, B)와 접촉 10쌍(YAML 잔기 번호)을 담는다.
등재에는 같은 서열의 사본이 여럿 있다. **가능한 모든 (A사본, B사본) 짝**에 대해
YAML 번호를 등재 번호로 옮겨 10쌍의 실제 거리를 재고, **가장 잘 맞는 짝**의 충족률을 취한다.

  최대 충족률이 높다  ⇒ 제약은 가능하다. 모델이 못 간 것이다 (도달가능성 문제)
  최대 충족률이 낮다  ⇒ 제약이 애초에 불가능하다 (설계 문제, 내가 두 번 낸 버그와 같은 부류)

정답을 쓰지만 **진단용**이다 — 실행 중에는 쓰이지 않는다.
"""
from __future__ import annotations

import difflib
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_anchor_arms import AA3  # noqa: E402
from random_null import build_chains, load_atoms  # noqa: E402

CIF = Path(r"C:/Users/Hwang/Desktop/황성연/aigen/data/MG-PDB & MGBench/cif_files/MGD")
PROT = re.compile(r"-\s*protein:\s*\n\s*id:\s*(\S+)\s*\n\s*sequence:\s*(\S+)")
CON = re.compile(r"-\s*contact:\s*\n\s*token1:\s*\[(\w+),\s*(\d+)\]\s*\n"
                 r"\s*token2:\s*\[(\w+),\s*(\d+)\]\s*\n\s*max_distance:\s*([\d.]+)")

BAD = ["8JYC", "8JYE", "8TBF", "8TBG", "8TBH", "8TBI", "8TBK", "8TBM", "8TBN",
       "9BGH", "9BHO", "9BHP", "9BHQ", "9BI1", "9BI2"]
FAILED = {"8TBM", "9BGH", "9BHO", "9BHQ"}      # 조건화가 무제약보다 나빠진 넷


def deposit_chains(pdb):
    ch = build_chains(load_atoms(CIF / (pdb + ".cif")), min_res=5)
    out = []
    for cid, c in ch.items():
        keys = sorted(c.keys(), key=lambda s: int(s))
        seq = "".join(AA3.get(c[k]["comp"], "X") for k in keys)
        if len(seq) < 20:
            continue
        out.append(dict(cid=cid, auth=c[keys[0]]["auth_asym"], seq=seq,
                        atoms=[np.asarray(c[k]["atoms"], float) for k in keys]))
    return out


def inverse_map(yseq, dseq):
    """YAML 1-based 색인 -> 등재 사슬 내 1-based 색인."""
    sm = difflib.SequenceMatcher(None, dseq, yseq, autojunk=False)
    if sm.ratio() < 0.8:
        return None, sm.ratio()
    m = {}
    for a, b, n in sm.get_matching_blocks():
        for t in range(n):
            m[b + t + 1] = a + t + 1       # yaml -> deposit
    return m, sm.ratio()


def feasibility(pdb, ydir):
    y = Path(ydir) / ("MGBENCH_%s.yaml" % pdb)
    if not y.exists():
        return None
    txt = y.read_text(encoding="utf-8")
    prot = dict((c.strip(), s) for c, s in PROT.findall(txt))
    cons = CON.findall(txt)
    if len(prot) < 2 or not cons:
        return None
    chains = deposit_chains(pdb)

    # 각 YAML 단백질에 대해, 서열이 맞는 등재 사본들과 색인 사상을 모은다
    cand = {}
    for yc, yseq in prot.items():
        lst = []
        for ch in chains:
            m, r = inverse_map(yseq, ch["seq"])
            if m is not None:
                lst.append((ch, m, r))
        cand[yc] = lst
    ycs = sorted(prot)
    if any(not cand[c] for c in ycs):
        return None

    best = None
    for cha, ma, ra in cand[ycs[0]]:
        for chb, mb, rb in cand[ycs[1]]:
            if cha["auth"] == chb["auth"]:
                continue
            d = []
            for c1, i1, c2, i2, md in cons:
                # token1/token2 가 어느 YAML 사슬인지에 맞춰 고른다
                A = (cha, ma) if c1 == ycs[0] else (chb, mb)
                B = (chb, mb) if c2 == ycs[1] else (cha, ma)
                ia = A[1].get(int(i1)); ib = B[1].get(int(i2))
                if ia is None or ib is None:
                    continue
                P = A[0]["atoms"][ia - 1]; Q = B[0]["atoms"][ib - 1]
                d.append((float(np.sqrt(((P[:, None, :] - Q[None, :, :]) ** 2)
                                        .sum(-1)).min()), float(md)))
            if not d:
                continue
            sat = sum(1 for x, m in d if x <= m) / len(d)
            med = float(np.median([x for x, _ in d]))
            if best is None or sat > best[0]:
                best = (sat, med, "%s-%s" % (cha["auth"], chb["auth"]), len(d))
    return best


if __name__ == "__main__":
    ydir = sys.argv[1] if len(sys.argv) > 1 else "data/ec_arms/c10"
    print("제약 출처: %s" % ydir)
    print("%-6s %-8s %-14s %-10s %-8s %s"
          % ("PDB", "최대충족", "최적 사본짝", "거리중앙", "쌍수", "조건화결과"))
    rows = []
    for p in BAD:
        r = feasibility(p, ydir)
        if r is None:
            print("  %-6s (측정 불가)" % p); continue
        sat, med, pair, n = r
        tag = "🔴 나빠짐" if p in FAILED else "정상"
        rows.append((p, sat, med, p in FAILED))
        print("%-6s %-8.2f %-14s %-10.1f %-8d %s" % (p, sat, pair, med, n, tag))
    if rows:
        f = [r[1] for r in rows if r[3]]
        g = [r[1] for r in rows if not r[3]]
        print("\n조건화가 나빠진 4개 : 최대충족 중앙 %.2f  (%s)"
              % (np.median(f), ", ".join("%.2f" % x for x in f)))
        print("나머지 11개        : 최대충족 중앙 %.2f" % np.median(g))

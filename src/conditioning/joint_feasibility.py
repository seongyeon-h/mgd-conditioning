#!/usr/bin/env python
"""E-S3 · 채널 간 정합 — 포켓과 접촉을 **하나의 조립**이 동시에 만족시킬 수 있는가.

E-S2 가 뒤집힌 결과를 냈다. 조건화가 무제약보다 나빠진 넷은 접촉 제약이 **완벽히 충족 가능**
(최대 1.00)했고, 잘 된 것들은 오히려 0.70~0.90 이었다. 충족 가능성이 성공을 **반대로** 예측한다.

남은 설명: **최대 충족을 주는 사본짝과, 포켓이 가리키는 사본짝이 다르다.**
그러면 두 채널이 서로 다른 조립을 요구하고, 샘플러는 어느 쪽도 만족하지 못하는 타협에 앉는다
(잔여 축 27절의 '동시 충족 가능성'을 **채널 사이**로 옮긴 것).

이 가설이 옳다면 fxc 가 정확히 그 넷에서 이긴 것도 설명된다 — fxc 는 포켓과 접촉을
**같은 참 가교짝에서** 다시 뽑았으므로 내부 정합이다.

측정. 가능한 모든 (A사본, B사본) 짝에 대해 **접촉 충족률과 포켓 충족률을 함께** 재고,
  · best_contact  = 접촉을 가장 잘 만족시키는 짝과 그때의 포켓 충족률
  · best_joint    = 둘의 최솟값을 최대화하는 짝 (하나의 조립이 둘 다 만족시킬 수 있는 최선)
을 낸다. best_joint 가 낮으면 **어떤 조립도 두 채널을 동시에 만족시킬 수 없다.**
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from constraint_feasibility import (CON, PROT, BAD, FAILED,  # noqa: E402
                                    deposit_chains, inverse_map)
from build_ligand_arms import deposited_ligand  # noqa: E402

POCKET = re.compile(r"contacts:\s*\[(.*?)\]\s*\n\s*max_distance:\s*([\d.]+)", re.S)


def joint(pdb, ydir):
    y = Path(ydir) / ("MGBENCH_%s.yaml" % pdb)
    if not y.exists():
        return None
    txt = y.read_text(encoding="utf-8")
    prot = dict((c.strip(), s) for c, s in PROT.findall(txt))
    cons = CON.findall(txt)
    pm = POCKET.search(txt)
    if len(prot) < 2 or not cons or not pm:
        return None
    pk = [(c, int(i)) for c, i in re.findall(r"\[(\w+),\s*(\d+)\]", pm.group(1))]
    pmd = float(pm.group(2))

    dep = deposited_ligand(pdb)
    if dep is None:
        return None
    _, _, lxyz = dep

    chains = deposit_chains(pdb)
    cand = {}
    for yc, yseq in prot.items():
        lst = []
        for ch in chains:
            m, r = inverse_map(yseq, ch["seq"])
            if m is not None:
                lst.append((ch, m))
        cand[yc] = lst
    ycs = sorted(prot)
    if any(not cand[c] for c in ycs):
        return None

    out = []
    for cha, ma in cand[ycs[0]]:
        for chb, mb in cand[ycs[1]]:
            if cha["auth"] == chb["auth"]:
                continue
            M = {ycs[0]: (cha, ma), ycs[1]: (chb, mb)}
            # 접촉
            cd = []
            for c1, i1, c2, i2, md in cons:
                A, mA = M[c1]; B, mB = M[c2]
                ia = mA.get(int(i1)); ib = mB.get(int(i2))
                if ia is None or ib is None:
                    continue
                P = A["atoms"][ia - 1]; Q = B["atoms"][ib - 1]
                cd.append((float(np.sqrt(((P[:, None, :] - Q[None, :, :]) ** 2)
                                         .sum(-1)).min()), float(md)))
            # 포켓 (등재 글루 좌표 기준 — 그 사본짝 옆의 글루가 아니라 가교 글루)
            pd = []
            for c, i in pk:
                if c not in M:
                    continue
                A, mA = M[c]
                ia = mA.get(i)
                if ia is None:
                    continue
                P = A["atoms"][ia - 1]
                pd.append(float(np.sqrt(((P[:, None, :] - lxyz[None, :, :]) ** 2)
                                        .sum(-1)).min()))
            if not cd or not pd:
                continue
            sc = sum(1 for x, m in cd if x <= m) / len(cd)
            sp = sum(1 for x in pd if x <= pmd) / len(pd)
            out.append((sc, sp, "%s-%s" % (cha["auth"], chb["auth"])))
    if not out:
        return None
    bc = max(out, key=lambda t: t[0])
    bj = max(out, key=lambda t: min(t[0], t[1]))
    return bc, bj


if __name__ == "__main__":
    ydir = sys.argv[1] if len(sys.argv) > 1 else "data/ec_arms/c10"
    print("제약 출처: %s" % ydir)
    print("%-6s | %-22s | %-22s | %s"
          % ("PDB", "접촉 최적짝 (접촉/포켓)", "동시 최적짝 (접촉/포켓)", "조건화"))
    rows = []
    for p in BAD:
        r = joint(p, ydir)
        if r is None:
            print("  %-6s (측정 불가)" % p); continue
        (sc, sp, pr), (jc, jp, jr) = r
        tag = "🔴 나빠짐" if p in FAILED else "정상"
        rows.append((p, min(jc, jp), p in FAILED))
        print("%-6s | %-6s %.2f/%.2f       | %-6s %.2f/%.2f       | %s"
              % (p, pr, sc, sp, jr, jc, jp, tag))
    if rows:
        f = [r[1] for r in rows if r[2]]
        g = [r[1] for r in rows if not r[2]]
        print("\n동시 충족(둘의 최솟값)")
        print("  조건화가 나빠진 4개: 중앙 %.2f  (%s)"
              % (np.median(f), ", ".join("%.2f" % x for x in f)))
        print("  나머지 11개       : 중앙 %.2f  (%s)"
              % (np.median(g), ", ".join("%.2f" % x for x in g)))

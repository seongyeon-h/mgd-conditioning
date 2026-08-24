#!/usr/bin/env python
"""E-R6b · 교정 표적 위에서 **기존 최선 조리법**을 재현한다.

결함 표적에서 가장 좋았던 팔은 `c10` = 정답(이라 믿은) 포켓 + **단백질-단백질 접촉 10쌍**
+ `force` + `--use_potentials` 로, 결함 15 에서 PPI 7 을 냈다. 포켓만 쓰는 오라클은 0 이었다.
⇒ 그 15개에서 실제로 일한 것은 포켓이 아니라 **접촉 채널**이다(EXP-22 와 같은 결).

그러므로 결정적 비교는 `fxo`(포켓만) 가 아니라 **`fxc` = 교정 포켓 + 교정 접촉 10쌍**이다.
c10 의 접촉쌍도 잘못된 사본에서 뽑혔으므로 같이 교정한다.

🔴 사전등록 (결과 보기 전 고정)
  `fxc` 가 c10 의 PPI 7/15 를 유의하게 넘으면 → 표적 교정이 실제로 이득을 준다
  `fxc` ~= c10 이면 → 접촉 채널은 사본 오류에 둔감하다(위치를 영역으로만 전달하므로
    그럴 수 있다 --- EXP-23 의 "위치는 영역으로 전달되지만 방향은 안 된다"와 일관)
  `fxc` < c10 이면 → 교정이 오히려 해롭다. 그때는 교정 자체를 다시 검사한다
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_fixed_targets import CUT, PROT, LIG, map_to_yaml, true_pocket
from build_ligand_arms import deposited_ligand
from random_null import build_chains, load_atoms
from build_anchor_arms import AA3

CIF = Path(r"C:/Users/Hwang/Desktop/황성연/aigen/data/MG-PDB & MGBench/cif_files/MGD")
BAD = ["8JYC", "8JYE", "8TBF", "8TBG", "8TBH", "8TBI", "8TBK", "8TBM", "8TBN",
       "9BGH", "9BHO", "9BHP", "9BHQ", "9BI1", "9BI2"]


def contact_pairs(pdb, c1, c2, k=10, cut=CUT):
    """진짜 가교쌍 두 사슬 사이에서 가장 가까운 잔기쌍 k개 (등재 1-based 색인).

    최원점 표집으로 계면 전체에 흩뿌린다 --- EXP-23 에서 흩뿌림 7 대 뭉침 5 였다.

    🔴 cut 은 주장하는 max_distance 와 같아야 한다. 흩뿌리기는 **일부러 먼 쌍**을 고르므로
    8 A 에서 골라 6 A 로 주장하면 표본에서 60쌍 중 42쌍이 등재에서도 불가능했다.
    16절의 포켓 버그와 같은 부류다. 아래 assert 가 이를 강제한다.
    """
    chains = build_chains(load_atoms(CIF / (pdb + ".cif")), min_res=5)
    a, b = chains[c1], chains[c2]
    ka = sorted(a.keys(), key=lambda s: int(s))
    kb = sorted(b.keys(), key=lambda s: int(s))
    A = [np.asarray(a[k_]["atoms"], float) for k_ in ka]
    B = [np.asarray(b[k_]["atoms"], float) for k_ in kb]
    cand = []
    for i, Ai in enumerate(A, start=1):
        for j, Bj in enumerate(B, start=1):
            d = np.sqrt(((Ai[:, None, :] - Bj[None, :, :]) ** 2).sum(-1)).min()
            if d <= cut:
                cand.append((float(d), i, j, (Ai.mean(0) + Bj.mean(0)) / 2))
    if not cand:
        return []
    cand.sort()
    mids = np.array([c[3] for c in cand])
    sel = [0]
    while len(sel) < min(k, len(cand)):
        dd = np.min(np.linalg.norm(mids[:, None, :] - mids[sel][None, :, :], axis=-1), 1)
        sel.append(int(np.argmax(dd)))
    out = [(cand[s][1], cand[s][2], cand[s][0]) for s in sel]
    bad = [o for o in out if o[2] > cut + 1e-6]
    assert not bad, "등재에서 %d쌍이 %.1f A 초과 — 선택 절단과 주장이 갈라졌다" % (len(bad), cut)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    (a.out / "fxc").mkdir(parents=True, exist_ok=True)

    for pdb in BAD:
        src = a.base / ("MGBENCH_%s.yaml" % pdb)
        fxo = a.out / "fxo" / src.name
        if not src.exists() or not fxo.exists():
            print("  %-6s SKIP 기저 없음" % pdb); continue
        got = true_pocket(pdb, cut=CUT)
        comp, (n1, c1, s1, h1), (n2, c2, s2, h2) = got
        txt = src.read_text(encoding="utf-8")
        yprot = PROT.findall(txt)
        y1, _, _ = map_to_yaml(s1, h1, yprot)
        y2, _, _ = map_to_yaml(s2, h2, yprot)
        if y1 is None or y2 is None or y1 == y2:
            print("  %-6s SKIP 매핑 실패" % pdb); continue

        chains = build_chains(load_atoms(CIF / (pdb + ".cif")), min_res=5)
        ka = sorted(chains[c1].keys(), key=lambda s: int(s))
        kb = sorted(chains[c2].keys(), key=lambda s: int(s))
        sa = "".join(AA3.get(chains[c1][k_]["comp"], "X") for k_ in ka)
        sb = "".join(AA3.get(chains[c2][k_]["comp"], "X") for k_ in kb)
        pairs = contact_pairs(pdb, c1, c2, k=a.k)
        _, ia, _ = map_to_yaml(sa, [p[0] for p in pairs], yprot)
        _, ib, _ = map_to_yaml(sb, [p[1] for p in pairs], yprot)
        n = min(len(ia), len(ib))
        if n == 0:
            print("  %-6s SKIP 접촉쌍 매핑 실패" % pdb); continue
        blk = []
        for i in range(n):
            blk += ["  - contact:",
                    "      token1: [%s, %d]" % (y1, ia[i]),
                    "      token2: [%s, %d]" % (y2, ib[i]),
                    "      max_distance: 6",
                    "      force: true"]
        (a.out / "fxc" / src.name).write_text(
            fxo.read_text(encoding="utf-8").rstrip("\n") + "\n" + "\n".join(blk) + "\n",
            encoding="utf-8")
        print("  %-6s 접촉 %2d쌍  (%s-%s)" % (pdb, n, y1, y2))


if __name__ == "__main__":
    main()

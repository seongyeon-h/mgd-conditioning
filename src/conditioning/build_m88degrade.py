#!/usr/bin/env python3
"""E-M3 · 리간드 앵커 채널의 **공급자 요건**을 잰다 — 오라클을 열화시켜서.

E-M2 가 통로를 확립했다(MG 36 -> 49, 13 얻고 0 잃음). 그러나 오라클이다.
배포 가능한 결과가 되려면 **정답 없이 얻을 수 있는 만큼만 요구**해야 한다.
그러므로 먼저 물을 것은 "정답 없이 어디서 얻나"가 아니라 **"얼마나 정확해야 하나"** 다.
포켓 채널에서 영역 법칙을 찾은 방법과 같다.

기저는 `m88a`(오라클 6쌍/사슬, 5 Å). 세 방향으로 각각 열화한다.

  k1    사슬당 **1쌍만** (6 -> 1)              개수 요건
  far   같은 리간드 원자를, 참 접촉이 아니라   위치 정확도 요건
        **8~15 Å 떨어진 잔기**에 건다          (포켓 채널의 '영역' 조작과 같은 것)
  w10   같은 6쌍, max_distance 5 -> **10 Å**   거리 요건

🔴 사전등록 (결과 보기 전 고정)
  `k1` 이 E-M2 이득(+13)의 **절반 이상**(+7 이상)을 유지 → 요건은 사슬당 한 쌍이다.
    그 정도면 화학 규칙(글루의 E3 결합부/표적 결합부 분할)으로 공급 가능성이 생긴다
  `far` 가 절반 이상 유지 → **앵커도 영역을 전달한다.** 포켓 채널의 법칙이 리간드 축으로
    확장되고, 공급자는 '대략 어디'만 알면 된다
  `far` 가 무너지면(+3 이하) → **앵커는 방향/위치를 정밀하게 요구한다.**
    EXP-23 의 "위치는 영역으로, 방향은 아니다"가 리간드 축에서 재현되는 것이고,
    그러면 값싼 공급자는 없다는 뜻이다
  `w10` 은 보조 — 거리만 늘려도 되는지
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, "scripts_cache")
from random_null import build_chains, load_atoms  # noqa: E402

CON = re.compile(r"(-\s*contact:\s*\n\s*token1:\s*\[(\w+),\s*([^\]]+)\]\s*\n"
                 r"\s*token2:\s*\[(\w+),\s*(\d+)\]\s*\n\s*max_distance:\s*([\d.]+)\s*\n"
                 r"\s*force:\s*true)")
CIF = "data/MG-PDB & MGBench/cif_files/MGD"


def block(items, md):
    out = []
    for lig, an, ch, ri in items:
        out += ["  - contact:",
                "      token1: [%s, %s]" % (lig, an),
                "      token2: [%s, %d]" % (ch, ri),
                "      max_distance: %g" % md,
                "      force: true"]
    return "\n".join(out)


def far_residue(pdb, ycid, seqlen, true_idx, lo=8.0, hi=15.0):
    """참 접촉 잔기에서 8~15 A 떨어진 같은 사슬의 잔기 색인을 고른다.

    포켓 채널의 'noise9/far9' 조작과 같은 정신이다. 등재 좌표를 쓰지만 **열화용**이다.
    """
    from pathlib import Path
    p = Path(CIF) / (pdb + ".cif")
    if not p.exists():
        return None
    ch = build_chains(load_atoms(p), min_res=5)
    for cid, c in ch.items():
        keys = sorted(c.keys(), key=lambda s: int(s))
        if c[keys[0]]["auth_asym"] != ycid or len(keys) < seqlen * 0.5:
            continue
        if true_idx > len(keys):
            return None
        A = np.asarray(c[keys[true_idx - 1]]["atoms"], float).mean(0)
        cand = []
        for i, k in enumerate(keys, start=1):
            B = np.asarray(c[k]["atoms"], float).mean(0)
            d = float(np.linalg.norm(A - B))
            if lo <= d <= hi:
                cand.append((d, i))
        if cand:
            cand.sort()
            return cand[len(cand) // 2][1]     # 중간 거리의 것
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/m88_arms/m88a")
    ap.add_argument("--out", default="data/m88_arms")
    a = ap.parse_args()
    for arm in ("k1", "far", "w10"):
        os.makedirs(os.path.join(a.out, arm), exist_ok=True)

    made = {k: 0 for k in ("k1", "far", "w10")}
    for f in sorted(os.listdir(a.base)):
        if not f.endswith(".yaml"):
            continue
        pdb = re.sub(r"^MGBENCH_", "", f).replace(".yaml", "").upper()
        txt = open(os.path.join(a.base, f), encoding="utf-8").read()
        m = list(CON.finditer(txt))
        if not m:
            continue
        head = txt[:m[0].start()].rstrip("\n")
        items = [(x.group(2), x.group(3).strip(), x.group(4), int(x.group(5))) for x in m]

        # k1: 사슬당 첫 하나
        seen, one = set(), []
        for it in items:
            if it[2] in seen:
                continue
            seen.add(it[2]); one.append(it)
        open(os.path.join(a.out, "k1", f), "w", encoding="utf-8").write(
            head + "\n" + block(one, 5.0) + "\n"); made["k1"] += 1

        # w10: 같은 것, 10 A
        open(os.path.join(a.out, "w10", f), "w", encoding="utf-8").write(
            head + "\n" + block(items, 10.0) + "\n"); made["w10"] += 1

        # far: 잔기를 8~15 A 옮긴다
        moved = []
        for lig, an, ch, ri in items:
            nr = far_residue(pdb, ch, 0, ri)
            moved.append((lig, an, ch, nr if nr else ri))
        if any(m2[3] != it[3] for m2, it in zip(moved, items)):
            open(os.path.join(a.out, "far", f), "w", encoding="utf-8").write(
                head + "\n" + block(moved, 5.0) + "\n"); made["far"] += 1

    print("생성:", ", ".join("%s=%d" % (k, v) for k, v in made.items()))


if __name__ == "__main__":
    main()

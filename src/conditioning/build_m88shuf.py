#!/usr/bin/env python3
"""E-M3b · `shuf` — 잔기 집합은 그대로, 원자↔잔기 **짝만** 섞는다.

E-M3 에서 `far`(잔기를 8~15 A 이동)가 무너졌다(-9, 충족 0.00). 그러나 그것은
"틀린 잔기"를 묻는 조작이고, 공급자 후보 ③(포켓에서 유도)이 실제로 놓인 조건은 다르다 —
포켓은 **올바른 잔기 집합**을 주고, **어느 리간드 원자가 그중 어느 잔기와 짝인지**만 못 준다.

그래서 잔기 집합(모두 참 계면에 있다)은 유지한 채 **짝만 무작위로 재배정**한다.
사슬 안에서만 섞는다 — 사슬 배정은 포켓이 이미 주는 정보다.

사전등록(docs/mg_axis_log.md 7절):
  이득의 절반 이상 유지 -> 짝은 불필요. 포켓만으로 공급 가능. 배포 경로가 열린다
  무너짐               -> 원자 수준 짝이 본질. 값싼 공급자는 없다
"""
from __future__ import annotations

import argparse
import os
import re
from collections import defaultdict

import numpy as np

CON = re.compile(r"-\s*contact:\s*\n\s*token1:\s*\[(\w+),\s*([^\]]+)\]\s*\n"
                 r"\s*token2:\s*\[(\w+),\s*(\d+)\]\s*\n\s*max_distance:\s*([\d.]+)\s*\n"
                 r"\s*force:\s*true")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/m88_arms/m88a")
    ap.add_argument("--out", default="data/m88_arms/shuf")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    made = changed = 0
    for f in sorted(os.listdir(a.base)):
        if not f.endswith(".yaml"):
            continue
        txt = open(os.path.join(a.base, f), encoding="utf-8").read()
        m = list(CON.finditer(txt))
        if not m:
            continue
        head = txt[:m[0].start()].rstrip("\n")
        items = [(x.group(1), x.group(2).strip(), x.group(3), int(x.group(4)),
                  float(x.group(5))) for x in m]

        # 사슬별로 모아 원자만 순환 이동 -> 잔기 집합 불변, 짝만 바뀜
        by = defaultdict(list)
        for it in items:
            by[it[2]].append(it)
        out, moved = [], False
        for ch, g in by.items():
            atoms = [x[1] for x in g]
            if len(atoms) > 1:
                perm = list(rng.permutation(len(atoms)))
                # 항등 순열이면 한 칸 밀어 확실히 바꾼다
                if perm == list(range(len(atoms))):
                    perm = perm[1:] + perm[:1]
                atoms = [atoms[i] for i in perm]
                moved = True
            for (lig, _, c, ri, md), an in zip(g, atoms):
                out.append((lig, an, c, ri, md))
        if not moved:
            continue
        blk = []
        for lig, an, ch, ri, md in out:
            blk += ["  - contact:",
                    "      token1: [%s, %s]" % (lig, an),
                    "      token2: [%s, %d]" % (ch, ri),
                    "      max_distance: %g" % md,
                    "      force: true"]
        open(os.path.join(a.out, f), "w", encoding="utf-8").write(
            head + "\n" + "\n".join(blk) + "\n")
        made += 1; changed += 1
    print("shuf %d 개 생성 (잔기 집합 불변, 사슬 내 원자 짝 재배정)" % made)


if __name__ == "__main__":
    main()

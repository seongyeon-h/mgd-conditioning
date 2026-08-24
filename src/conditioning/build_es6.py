#!/usr/bin/env python
"""E-S6 · 실패하는 6개를 제약 약화로 고칠 수 있는가.

대상은 c10 접촉 충족 <= 0.20 인 여섯: 8TBM 9BGH 9BHO 9BHQ 9BI1 9BI2.
기저 c10 의 YAML 을 그대로 두고 **접촉 블록만** 바꾼다. 포켓은 손대지 않는다.

  w8     같은 10쌍, max_distance 6 -> 8
  k3     10쌍 중 3쌍만 (최원점 표집으로 계면에 흩뿌림), 6 유지
  k3w8   3쌍 + 8

사전등록 판정은 docs/reachability_axis_log.md 9절에 있다.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from constraint_feasibility import CON  # noqa: E402

TARGETS = ["8TBM", "9BGH", "9BHO", "9BHQ", "9BI1", "9BI2"]


def contact_block(pairs, md):
    out = []
    for c1, i1, c2, i2 in pairs:
        out += ["  - contact:",
                "      token1: [%s, %s]" % (c1, i1),
                "      token2: [%s, %s]" % (c2, i2),
                "      max_distance: %g" % md,
                "      force: true"]
    return "\n".join(out)


def pick3(pairs):
    """10쌍에서 3쌍 — 잔기 번호 공간에서 최원점 표집(계면에 흩뿌리기 위한 대용)."""
    v = np.array([[int(i1), int(i2)] for _, i1, _, i2 in pairs], float)
    sel = [0]
    while len(sel) < min(3, len(pairs)):
        d = np.min(np.linalg.norm(v[:, None, :] - v[sel][None, :, :], axis=-1), 1)
        sel.append(int(np.argmax(d)))
    return [pairs[s] for s in sel]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("data/ec_arms/c10"))
    ap.add_argument("--out", type=Path, default=Path("data/es6_arms"))
    a = ap.parse_args()

    for arm in ("w8", "k3", "k3w8"):
        (a.out / arm).mkdir(parents=True, exist_ok=True)

    for pdb in TARGETS:
        src = a.base / ("MGBENCH_%s.yaml" % pdb)
        if not src.exists():
            print("  %-6s SKIP 기저 없음" % pdb); continue
        txt = src.read_text(encoding="utf-8")
        cons = CON.findall(txt)
        if not cons:
            print("  %-6s SKIP 접촉 없음" % pdb); continue
        pairs = [(c1, i1, c2, i2) for c1, i1, c2, i2, _ in cons]
        # 접촉 블록의 시작 위치 = 첫 '- contact:' 앞
        i = txt.find("  - contact:")
        assert i > 0, pdb
        head = txt[:i].rstrip("\n")
        three = pick3(pairs)
        for arm, ps, md in (("w8", pairs, 8), ("k3", three, 6), ("k3w8", three, 8)):
            (a.out / arm / src.name).write_text(
                head + "\n" + contact_block(ps, md) + "\n", encoding="utf-8")
        print("  %-6s 10쌍 -> w8(10@8) k3(%d@6) k3w8(%d@8)" % (pdb, len(three), len(three)))

    print("\n생성 완료:", ", ".join("%s=%d" % (x, len(list((a.out / x).glob("*.yaml"))))
                                 for x in ("w8", "k3", "k3w8")))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""잔여 실패 22개(R)의 **계열 구조**를 서열에서 직접 만든다.

논문이 "22개 중 20개가 서열 동일성 1.000 의 한 계열" 이라고 쓴 것은 공급기 계열 F
(8BU*) 에 대한 서술이다. Table 2 / Table 3 의 팔들은 **다른 코호트 R** 위에서 돌았으므로,
R 의 계열 구조는 다시 재야 한다. 추정하지 않는다.

정의 (사전 고정)
  두 복합체의 동일성 = 두 단백질 사슬을 (2가지 짝짓기 중 좋은 쪽으로) 맞춘 뒤
                       각 짝의 difflib 유사도 중 **작은 쪽**.
  계열 = 동일성 >= 0.90 에서의 단일연결(single-linkage) 성분.
"""
from __future__ import annotations

import json
from difflib import SequenceMatcher
from pathlib import Path

SRC = Path(r"C:/Users/Hwang/Desktop/황성연/aigen/data/ci_src")
R22 = """MGBENCH_7EG1 MGBENCH_8EWV MGBENCH_8JYC MGBENCH_8JYE MGBENCH_8OV6
MGBENCH_8PPZ MGBENCH_8TBF MGBENCH_8TBG MGBENCH_8TBH MGBENCH_8TBI MGBENCH_8TBK
MGBENCH_8TBM MGBENCH_8TBN MGBENCH_8TNQ MGBENCH_8TNR MGBENCH_8VOJ MGBENCH_9BGH
MGBENCH_9BHO MGBENCH_9BHP MGBENCH_9BHQ MGBENCH_9BI1 MGBENCH_9BI2""".split()
THR = 0.90


def sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def complex_sim(sa, sb) -> float:
    """두 사슬 짝짓기 중 좋은 쪽의 **최소** 사슬 유사도."""
    o1 = min(sim(sa[0], sb[0]), sim(sa[1], sb[1]))
    o2 = min(sim(sa[0], sb[1]), sim(sa[1], sb[0]))
    return max(o1, o2)


def main() -> None:
    seqs = json.load((SRC / "cohort_seqs.json").open(encoding="utf-8"))
    ids = [c for c in R22 if c in seqs]
    assert len(ids) == 22, len(ids)

    S = {}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            S[(a, b)] = complex_sim(seqs[a]["seqs"], seqs[b]["seqs"])

    # 단일연결 성분
    parent = {c: c for c in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (a, b), v in S.items():
        if v >= THR:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

    fam = {}
    for c in ids:
        fam.setdefault(find(c), []).append(c)
    families = sorted(fam.values(), key=lambda g: (-len(g), g[0]))
    labels = {}
    for k, g in enumerate(families):
        for c in g:
            labels[c] = "F%d" % (k + 1)

    print("R22 계열 (동일성 >= %.2f, 단일연결) — %d개 계열" % (THR, len(families)))
    for k, g in enumerate(families):
        # 계열 내 최소 동일성
        mn = 1.0
        for i, a in enumerate(g):
            for b in g[i + 1:]:
                mn = min(mn, S.get((a, b), S.get((b, a), 1.0)))
        print("  F%-2d n=%-2d 내부 최소동일성 %.3f  %s"
              % (k + 1, len(g), mn if len(g) > 1 else 1.0,
                 [c[8:] for c in g]))

    # 계열 사이 최대 동일성 (경계가 얼마나 안전한가)
    cross = 0.0
    worst = None
    for (a, b), v in S.items():
        if labels[a] != labels[b] and v > cross:
            cross, worst = v, (a, b)
    print("계열 간 최대 동일성 %.3f  (%s)" % (cross, worst))

    (SRC / "families.json").write_text(json.dumps(
        {"threshold": THR, "labels": labels,
         "families": {"F%d" % (k + 1): g for k, g in enumerate(families)},
         "max_cross_family_identity": cross,
         "max_cross_pair": list(worst) if worst else None},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print("-> %s" % (SRC / "families.json"))


if __name__ == "__main__":
    main()

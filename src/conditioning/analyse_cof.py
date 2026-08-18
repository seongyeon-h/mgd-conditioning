#!/usr/bin/env python
"""EXP-21 (E-A) 분석 · 빠진 보조인자를 되돌리면 KRAS-CypA 15개가 살아나는가.

사전등록 (2026-08-15, 실행 전 고정)
  판정 지표는 15개 중 PPI 성공 수 (DockQ >= 0.49), 시드 3개의 **평균**.
    a1 >= 4              -> 결핍은 조건화가 아니라 입력 화학 조성이다.
    a1 < 2 이고 a2 >= 6  -> 보조인자는 포켓 제약이 물리기 위한 전제조건이다.
    둘 다 낮다           -> 이 층은 다른 이유로 실패한다. E-B(접촉 채널)로 넘어간다.
  보조 지표: MG 성공 수(리간드 RMSD < 2 A), DockQ 중앙, 시드 간 폭.

  기준선은 같은 채점기로 매긴 기존 팔이다: ctl 0/15, pocket_both 0/15.
  ⚠️ 채점기는 표본 2개 중 DockQ 최선을 취한다(오라클 선택). 기준선도 같은 규칙으로
  매겨졌으므로 비교는 성립하지만, 절대값은 top-1 보다 낙관적이다. 논문에 옮길 때는
  `--model-index 0` 판을 따로 보고할 것.

GT-free 공급기
  a1g 는 서열의 P-loop 정규식만 보고 GNP+Mg 를 넣는다. 등재가 GDP+AF3 인 4개에서
  오라클과 갈리므로, a1g 대 a1 의 차이가 곧 **공급기의 비용**이다.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

PPI, MGC = 0.49, 2.0
IDS_FILE = Path("data/cof/cof_stats.jsonl")


def load(p: Path):
    if not p.exists():
        return {}
    return {r["complex_id"]: r for r in
            (json.loads(l) for l in p.open(encoding="utf-8"))}


def tally(d, ids):
    got = [d[c] for c in ids if c in d]
    ppi = sum(1 for r in got if r.get("dockq", 0) >= PPI)
    mg = sum(1 for r in got if (r.get("lig_rmsd") or 9e9) < MGC)
    med = st.median([r.get("dockq", 0) for r in got]) if got else float("nan")
    return dict(n=len(got), ppi=ppi, mg=mg, dockq=med)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="17,7,8")
    ap.add_argument("--arms", default="a1,a2,a1g")
    args = ap.parse_args()

    stats = {s["complex_id"]: s for s in
             (json.loads(l) for l in IDS_FILE.open(encoding="utf-8"))}
    ids = list(stats)
    seeds = [s for s in args.seeds.split(",") if s]
    arms = args.arms.split(",")

    base = {a: load(Path("data/orc_score_%s.jsonl" % a))
            for a in ("ctl", "pocket_both", "contact_true")}

    print("대상: KRAS-CypA 미회수 %d개 · 판정 DockQ>=%.2f" % (len(ids), PPI))
    print()
    print("=== 기준선 (기존 팔, 같은 채점기) ===")
    print("%-14s %5s %5s %5s %7s" % ("팔", "n", "PPI", "MG", "DockQ중앙"))
    for a, d in base.items():
        t = tally(d, ids)
        print("%-14s %5d %5d %5d %7.3f" % (a, t["n"], t["ppi"], t["mg"], t["dockq"]))

    print()
    print("=== 보조인자 팔 ===")
    print("%-6s %-5s %5s %5s %5s %7s" % ("팔", "시드", "n", "PPI", "MG", "DockQ중앙"))
    agg = {}
    for a in arms:
        per = []
        for s in seeds:
            d = load(Path("data/cof_score_s%s_%s.jsonl" % (s, a)))
            if not d:
                continue
            t = tally(d, ids)
            per.append(t)
            print("%-6s %-5s %5d %5d %5d %7.3f"
                  % (a, s, t["n"], t["ppi"], t["mg"], t["dockq"]))
        if per:
            agg[a] = dict(
                ppi=st.mean([t["ppi"] for t in per]),
                mg=st.mean([t["mg"] for t in per]),
                dockq=st.mean([t["dockq"] for t in per]),
                spread=max(t["ppi"] for t in per) - min(t["ppi"] for t in per),
                k=len(per))
            print("%-6s %-5s %5s %5.1f %5.1f %7.3f  (시드 %d개, 폭 %d)"
                  % (a, "평균", "", agg[a]["ppi"], agg[a]["mg"], agg[a]["dockq"],
                     agg[a]["k"], agg[a]["spread"]))

    print()
    print("=== 사전등록 판정 ===")
    a1 = agg.get("a1", {}).get("ppi")
    a2 = agg.get("a2", {}).get("ppi")
    if a1 is None:
        print("  a1 결과 없음 — 판정 불가")
    elif a1 >= 4:
        print("  ✅ 분기 1 발화 (a1=%.1f >= 4): 결핍은 조건화가 아니라 "
              "**입력 화학 조성**이다." % a1)
    elif a1 < 2 and a2 is not None and a2 >= 6:
        print("  ✅ 분기 2 발화 (a1=%.1f < 2, a2=%.1f >= 6): 보조인자는 포켓 제약의 "
              "**전제조건**이다." % (a1, a2))
    else:
        print("  ❌ 분기 3 (a1=%.1f, a2=%s): 이 층은 다른 이유로 실패한다. "
              "E-B(접촉 채널 강제)로 넘어간다." % (a1, "-" if a2 is None else "%.1f" % a2))

    if "a1" in agg and "a1g" in agg:
        d = agg["a1"]["ppi"] - agg["a1g"]["ppi"]
        same = sum(1 for s in stats.values() if s["rule_matches"])
        print("  GT-free 공급기 비용: a1 %.1f 대 a1g %.1f (차 %.1f). "
              "규칙이 등재 조성과 일치한 복합체 %d/%d"
              % (agg["a1"]["ppi"], agg["a1g"]["ppi"], d, same, len(stats)))

    print()
    print("=== 복합체별 (DockQ) ===")
    hdr = ["복합체", "ctl", "pkt"] + ["%s.s%s" % (a, s) for a in arms for s in seeds]
    print(("%-6s" + " %8s" * (len(hdr) - 1)) % tuple(hdr))
    cache = {(a, s): load(Path("data/cof_score_s%s_%s.jsonl" % (s, a)))
             for a in arms for s in seeds}
    for c in ids:
        row = [c[9:],
               "%.3f" % base["ctl"].get(c, {}).get("dockq", float("nan")),
               "%.3f" % base["pocket_both"].get(c, {}).get("dockq", float("nan"))]
        for a in arms:
            for s in seeds:
                r = cache[(a, s)].get(c)
                row.append("-" if r is None else "%.3f" % r.get("dockq", 0))
        print(("%-6s" + " %8s" * (len(row) - 1)) % tuple(row))


if __name__ == "__main__":
    main()

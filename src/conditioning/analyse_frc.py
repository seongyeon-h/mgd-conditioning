#!/usr/bin/env python
"""EXP-22 (E-B) 최종 분석 · 접촉 채널을 물리게 만들 수 있는가.

출발점
  포켓 오라클로도 안 살아난 26개에서 두 채널이 정반대로 실패했다.
    pocket  충족 0.91 인데 축퇴 - 리간드를 데려가는 강체 변환에 불변이라 방향을 못 준다
    contact 충족 0.00 - 무시된다. 원인은 `featurizerv2.py:2095` 의 `if not force: continue`

팔 (전부 정답 접촉쌍을 쓰는 **오라클**이다. 공급기 문제는 E-C 로 넘긴다)
  b1  3쌍 + force              강제만
  b3  3쌍 + force, 8 A         거리 완화 (자문 권고)
  b5  3쌍 + force + 스티어링    적용 방식 강화 (--use_potentials)
  b6  20쌍 + force             쌍 개수
  b7  포켓 + 20쌍 force         두 채널 결합
  b8  20쌍 + force + 스티어링
  b9  포켓 + 20쌍 force + 스티어링
  b0p 제약 없음 + 스티어링       🔴 대조군 - 스티어링 자체의 효과를 뺀다

판정 기준
  PPI = DockQ >= 0.49 · MG = 리간드 RMSD < 2.0 A
  ⚠️ 채점기는 표본 2개 중 DockQ 최선을 취한다. 모든 팔과 기준선이 같은 규칙이므로 비교는
     성립하지만 절대값은 top-1 보다 낙관적이다.
  ⚠️ b0p 를 빼지 않은 스티어링 팔의 이득은 접촉 채널의 공으로 돌릴 수 없다.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

PPI, MGC = 0.49, 2.0
ARM_DESC = {
    "b1": "3쌍+force", "b2": "포켓+3쌍", "b3": "3쌍+force 8A",
    "b4": "포켓+3쌍force", "b5": "3쌍+force+스티어링", "b6": "20쌍+force",
    "b7": "포켓+20쌍force", "b8": "20쌍+force+스티어링",
    "b9": "포켓+20쌍+스티어링", "b0p": "제약없음+스티어링(대조)",
}


def load(p: Path):
    return ({r["complex_id"]: r for r in (json.loads(l) for l in p.open(encoding="utf-8"))}
            if p.exists() else {})


def tally(d, ids):
    got = [d[c] for c in ids if c in d]
    if not got:
        return None
    lr = [r["lig_rmsd"] for r in got if r.get("lig_rmsd") is not None]
    return dict(n=len(got),
                ppi=sum(1 for r in got if r.get("dockq", 0) >= PPI),
                mg=sum(1 for x in lr if x < MGC),
                dockq=st.median(r.get("dockq", 0) for r in got),
                lig=st.median(lr) if lr else float("nan"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default="b1,b3,b5,b6,b7,b8,b9,b0p")
    ap.add_argument("--seed-arms", default="b6,b7")
    ap.add_argument("--seeds", default="17,7,8")
    args = ap.parse_args()

    # 공통 대상: b6 가 만들어진 복합체 (정답 접촉쌍이 3개 이상인 것)
    ids = sorted({p.stem for p in Path("data/frc/b6").glob("*.yaml")})
    base = {"ctl": load(Path("data/orc_score_ctl.jsonl")),
            "pocket_both": load(Path("data/orc_score_pocket_both.jsonl")),
            "contact_true(3쌍)": load(Path("data/orc_score_contact_true.jsonl"))}

    print("E-B 최종 · 대상 %d개 (포켓 오라클도 못 살린 26개 중 정답 접촉쌍 확보분)" % len(ids))
    print()
    print("=== 시드 17 · 전체 팔 ===")
    print("%-8s %-22s %4s %4s %9s %10s" % ("팔", "내용", "PPI", "MG", "DockQ중앙", "리간드중앙"))
    for k, d in base.items():
        t = tally(d, ids)
        if t:
            print("%-8s %-22s %4d %4d %9.3f %10.1f"
                  % (k, "기준선", t["ppi"], t["mg"], t["dockq"], t["lig"]))
    rows = {}
    for a in args.arms.split(","):
        t = tally(load(Path("data/frc_score_s17_%s.jsonl" % a)), ids)
        if not t:
            continue
        rows[a] = t
        print("%-8s %-22s %4d %4d %9.3f %10.1f"
              % (a, ARM_DESC.get(a, ""), t["ppi"], t["mg"], t["dockq"], t["lig"]))

    print()
    print("=== 시드 재현 (%s) ===" % args.seed_arms)
    for a in args.seed_arms.split(","):
        per = []
        for s in args.seeds.split(","):
            t = tally(load(Path("data/frc_score_s%s_%s.jsonl" % (s, a))), ids)
            if t:
                per.append((s, t))
        if not per:
            continue
        print("  %-4s %s" % (a, " · ".join("s%s PPI %d/%d DockQ %.3f"
                                           % (s, t["ppi"], t["n"], t["dockq"])
                                           for s, t in per)))
        if len(per) > 1:
            v = [t["ppi"] for _, t in per]
            print("       평균 PPI %.1f · 폭 %d · DockQ 평균 %.3f"
                  % (st.mean(v), max(v) - min(v),
                     st.mean([t["dockq"] for _, t in per])))

    if "b0p" in rows:
        print()
        print("=== 대조군 보정 (스티어링 자체 효과를 뺀다) ===")
        c = rows["b0p"]
        print("  b0p(제약없음+스티어링): PPI %d · DockQ %.3f" % (c["ppi"], c["dockq"]))
        for a in ("b5", "b8", "b9"):
            if a in rows:
                print("  %-3s %-22s PPI %d (대조 대비 %+d) · DockQ %.3f (%+.3f)"
                      % (a, ARM_DESC.get(a, ""), rows[a]["ppi"],
                         rows[a]["ppi"] - c["ppi"], rows[a]["dockq"],
                         rows[a]["dockq"] - c["dockq"]))

    print()
    print("=== 복합체별 (시드 17, DockQ) ===")
    cols = ["ctl", "pocket_both"] + [a for a in args.arms.split(",") if a in rows]
    print(("%-7s" + " %8s" * len(cols)) % tuple(["복합체"] + cols))
    data = {**base, **{a: load(Path("data/frc_score_s17_%s.jsonl" % a)) for a in rows}}
    dead = []
    for c in ids:
        vals = [data.get(k, {}).get(c, {}).get("dockq") for k in cols]
        print(("%-7s" + " %8s" * len(cols))
              % tuple([c[9:]] + ["-" if v is None else "%.3f" % v for v in vals]))
        if all((v or 0) < 0.15 for v in vals):
            dead.append(c[9:])
    print()
    print("모든 팔에서 0.15 미만인 복합체 %d개: %s" % (len(dead), dead))


if __name__ == "__main__":
    main()

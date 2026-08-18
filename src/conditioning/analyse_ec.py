#!/usr/bin/env python
"""EXP-23 (E-C) 분석 · 접촉 통로가 공급자에게 요구하는 것.

E-B 는 접촉 통로가 결핍을 실어 나를 수 있음을 보였으나, 거기 쓴 것은 정답 접촉쌍 20개---
사실상 계면 전체다. 이 분석은 세 축을 각각 독립으로 읽는다.

  개수    c3 / c6 / c10 / c20      어디서 포화하는가
  정밀도  s10 / s20 / s40 (k=20)   🔴 s20 은 참 접촉쌍이 **0개**다.
                                   포켓 통로의 영역 법칙이 여기서도 성립하면 s20 ~ c20 이고,
                                   그렇다면 그 법칙은 도구의 성질이 아니라
                                   **조건화 인터페이스 자체의 성질**이다.
  배치    c6 (FPS 흩뿌림) vs d6 (뭉침)   같은 개수에서 퍼짐이 결정적인가
  정보원  self                     모델 자신의 예측을 되먹인다. 정답을 안 쓴다.
                                   제약하는 **행위**가 아니라 **내용**이 중요함을 보이는 대조.

  비교 기준은 E-B 의 팔들이다: 무제약, 대조(샘플러만), b9(포켓+20쌍+샘플러).
  모든 E-C 팔은 b9 와 동일한 설정(포켓 동반 + force + 샘플러)이며 접촉쌍만 다르다.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

PPI, MGC = 0.49, 2.0
DESC = {
    "c3": "정답 3쌍 (흩뿌림)", "c6": "정답 6쌍 (흩뿌림)",
    "c10": "정답 10쌍 (흩뿌림)", "c20": "정답 20쌍 (흩뿌림)",
    "d6": "정답 6쌍 (뭉침)",
    "s10": "20쌍, 5-10 A 이동", "s20": "20쌍, 10-20 A 이동 (참 접촉 0)",
    "s40": "20쌍, 25-40 A 이동", "self": "모델 자신의 예측 20쌍 (GT 미사용)",
}
ORDER = ["c3", "c6", "d6", "c10", "c20", "s10", "s20", "s40", "self"]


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


def line(name, desc, t, ref=None):
    extra = ""
    if ref and ref["n"]:
        extra = "   (c20 대비 %+.0f%%)" % (100.0 * (t["ppi"] / max(ref["ppi"], 1e-9) - 1))
    print("%-6s %-30s %4d %4d %4d %8.3f %8.1f%s"
          % (name, desc, t["n"], t["ppi"], t["mg"], t["dockq"], t["lig"], extra))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", default="17")
    args = ap.parse_args()

    ids = sorted({p.stem for p in Path("data/ec/c20").glob("*.yaml")})
    arms = {a: load(Path("data/ec_score_s%s_%s.jsonl" % (args.seed, a))) for a in ORDER}
    # 공통 대상: 모든 팔이 결과를 낸 복합체로 제한한다(팔마다 생성 수가 다르다)
    common = [c for c in ids if all(c in d for d in arms.values() if d)]

    print("E-C · 시드 %s · 전체 %d개 중 모든 팔이 결과를 낸 %d개로 비교"
          % (args.seed, len(ids), len(common)))
    print()
    print("%-6s %-30s %4s %4s %4s %8s %8s"
          % ("팔", "내용", "n", "PPI", "MG", "DockQ", "리간드"))
    for k, f in (("무제약", "data/orc_score_ctl.jsonl"),
                 ("대조", "data/frc_score_s17_b0p.jsonl"),
                 ("b9", "data/frc_score_s17_b9.jsonl")):
        t = tally(load(Path(f)), common)
        if t:
            line(k, "E-B 기준선", t)
    print("  " + "-" * 70)
    ref = tally(arms.get("c20", {}), common)
    for a in ORDER:
        t = tally(arms.get(a, {}), common)
        if t:
            line(a, DESC[a], t, ref if a not in ("c20",) else None)

    def g(a):
        t = tally(arms.get(a, {}), common)
        return t["ppi"] if t else None

    print()
    print("=== 축별 판정 ===")
    cnt = [(k, g(a)) for k, a in ((3, "c3"), (6, "c6"), (10, "c10"), (20, "c20"))]
    cnt = [(k, v) for k, v in cnt if v is not None]
    if cnt:
        print("  개수: " + " → ".join("%d쌍 %d" % (k, v) for k, v in cnt))
        if len(cnt) >= 2 and cnt[-1][1]:
            sat = next((k for k, v in cnt if v >= 0.8 * cnt[-1][1]), None)
            print("        20쌍 성능의 80%%에 도달하는 최소 개수: %s"
                  % ("%d쌍" % sat if sat else "없음(20쌍에서도 포화 안 함)"))
    if g("c6") is not None and g("d6") is not None:
        print("  배치: 같은 6쌍에서 흩뿌림 %d 대 뭉침 %d (차 %+d)"
              % (g("c6"), g("d6"), g("c6") - g("d6")))
    sh = [(k, g(a)) for k, a in (("정답", "c20"), ("5-10 A", "s10"),
                                 ("10-20 A", "s20"), ("25-40 A", "s40"))]
    sh = [(k, v) for k, v in sh if v is not None]
    if sh:
        print("  정밀도: " + " → ".join("%s %d" % (k, v) for k, v in sh))
        d = dict(sh)
        if "10-20 A" in d and "정답" in d:
            keep = d["10-20 A"] / max(d["정답"], 1e-9)
            print("        참 접촉 0개인 10-20 A 껍질이 정답의 %.0f%% 를 유지"
                  "  ⇒ 영역 법칙 %s" % (100 * keep,
                                        "재현됨" if keep >= 0.6 else "재현 안 됨"))
    if g("self") is not None:
        print("  정보원: 모델 자신의 예측 %d (정답 20쌍 %s)"
              % (g("self"), g("c20")))

    print()
    print("=== 복합체별 (DockQ) ===")
    cols = [a for a in ORDER if arms.get(a)]
    print(("%-7s" + " %6s" * len(cols)) % tuple(["복합체"] + cols))
    for c in common:
        print(("%-7s" + " %6s" * len(cols))
              % tuple([c[9:]] + ["%.3f" % arms[a][c]["dockq"] for a in cols]))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""EXP-21 (E-A) 기전 측정 · 보조인자가 KRAS 의 **switch 영역 형태**를 고쳤는가.

왜 필요한가
  E-A 의 가설은 "입력에 뉴클레오타이드가 없어서 KRAS 가 잘못된 형태 상태로 접히고,
  그 결과 CypA-접착제 계면이 만들어지지 않는다"였다. 결과 지표(PPI)가 0 이어도 그
  가설의 **전반부**는 참일 수 있다. 두 경우는 전혀 다른 결론으로 이어진다:

    형태가 안 고쳐졌다  -> 조성만으로는 상태를 지정하지 못한다. 채널이 약한 것이다.
    형태는 고쳐졌는데 조립이 안 된다 -> 형태는 필요조건이었을 뿐 충분조건이 아니다.
                          결핍은 다른 곳에 있고 E-B(방향 정보)로 넘어가는 근거가 된다.

무엇을 재는가
  KRAS 사슬 전체를 등재에 중첩한 뒤(전역 프레임 고정), 아래 세 영역의 CB RMSD 를
  따로 낸다. 중첩은 사슬 전체로 하므로 영역별 값이 서로 비교 가능하다.
    switch I  : KRAS 30-38   (뉴클레오타이드 감마인산에 직접 반응하는 고리)
    switch II : KRAS 59-76   (효과기/글루 계면을 이루는 고리)
    core      : 나머지        (형태 상태와 무관해야 하는 대조)

  잔기 번호는 서열에서 KRAS 정본 N말단(`MTEYKLVVVG`)을 찾아 보정한다. 구성체마다
  태그 길이가 달라 고정 오프셋을 쓰면 틀린다.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_pilot import load as load_struct           # noqa: E402
from fold_quality import pair_chain                   # noqa: E402

KRAS_NTERM = "MTEYKLVVVG"
SWITCH1 = range(30, 39)
SWITCH2 = range(59, 77)


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    V, S, Wt = np.linalg.svd((P - pc).T @ (Q - qc))
    R = V @ np.diag([1, 1, np.sign(np.linalg.det(V @ Wt))]) @ Wt
    return (P - pc) @ R + qc


def region_rmsd(cid, rows, pred_path):
    row = rows[cid]
    natp, _ = load_struct(Path("data") / row["structure_path"])
    prd, _ = load_struct(pred_path)

    hit = None
    for e in row["sequences"]:
        if "protein" not in e:
            continue
        k = e["protein"]["sequence"].find(KRAS_NTERM)
        if k >= 0 and e["protein"]["id"] in prd:
            hit = (e["protein"]["id"], k)          # KRAS 1번 = 서열 인덱스 k
            break
    if hit is None:
        return None
    ch, off = hit

    ps = "".join(prd[ch]["seq"])
    best = None
    for nch, d in natp.items():
        ns = "".join(d["seq"])
        if len(ns) < 20:
            continue
        i_n, i_p = pair_chain(ns, ps)
        cov = len(i_n) / max(1, min(len(ns), len(ps)))
        if best is None or cov > best[0]:
            best = (cov, nch, i_n, i_p)
    if best is None or best[0] < 0.8:
        return None
    _, nch, i_n, i_p = best
    N = np.asarray(natp[nch]["rep"], float)[i_n]
    P = np.asarray(prd[ch]["rep"], float)[i_p]
    m = np.isfinite(N).all(1) & np.isfinite(P).all(1)
    N, P, idx_p = N[m], P[m], np.asarray(i_p)[m]
    if len(N) < 40:
        return None
    Pt = kabsch(P, N)
    d = np.linalg.norm(Pt - N, axis=1)

    # 예측 서열 인덱스 -> KRAS 잔기 번호
    kras_no = idx_p - off + 1
    s1 = np.isin(kras_no, list(SWITCH1))
    s2 = np.isin(kras_no, list(SWITCH2))
    core = ~(s1 | s2)
    f = lambda mask: float(np.sqrt((d[mask] ** 2).mean())) if mask.sum() >= 3 else None
    return dict(chain=ch, n=len(d), switch1=f(s1), switch2=f(s2), core=f(core),
                all=float(np.sqrt((d ** 2).mean())))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path,
                    default=Path("data/boltz_cache_input/cache_list.jsonl"))
    ap.add_argument("--stats", type=Path, default=Path("data/cof/cof_stats.jsonl"))
    ap.add_argument("--seed", default="17")
    args = ap.parse_args()

    rows = {r["complex_id"]: r for r in
            (json.loads(l) for l in args.rows.open(encoding="utf-8"))}
    ids = [json.loads(l)["complex_id"] for l in args.stats.open(encoding="utf-8")]

    sources = [("ctl(보조인자 없음)", lambda c: Path("data/orc_flat/ctl/%s" % c)),
               ("a1(보조인자)", lambda c: Path("data/cof_flat/s%s/a1/%s" % (args.seed, c))),
               ("a1g(규칙예측)", lambda c: Path("data/cof_flat/s%s/a1g/%s" % (args.seed, c)))]

    print("KRAS 영역별 CB RMSD (사슬 전체 중첩 후) · 시드 %s" % args.seed)
    print("%-16s %8s %8s %8s %8s" % ("팔", "switch I", "switch II", "core", "전체"))
    table = {}
    for name, get in sources:
        vals = {k: [] for k in ("switch1", "switch2", "core", "all")}
        for c in ids:
            p = sorted(get(c).glob("*_model_0.cif"))
            if not p:
                continue
            r = region_rmsd(c, rows, p[0])
            if not r:
                continue
            for k in vals:
                if r[k] is not None:
                    vals[k].append(r[k])
        if not vals["all"]:
            print("%-16s 자료 없음" % name)
            continue
        table[name] = {k: st.median(v) for k, v in vals.items() if v}
        print("%-16s %8.2f %8.2f %8.2f %8.2f  (n=%d)"
              % (name, table[name]["switch1"], table[name]["switch2"],
                 table[name]["core"], table[name]["all"], len(vals["all"])))

    if len(table) >= 2:
        a, b = "ctl(보조인자 없음)", "a1(보조인자)"
        if a in table and b in table:
            print()
            for k, lab in (("switch1", "switch I"), ("switch2", "switch II"),
                           ("core", "core")):
                print("  %-10s %5.2f -> %5.2f A  (변화 %+.2f)"
                      % (lab, table[a][k], table[b][k], table[b][k] - table[a][k]))
            print("  판독: switch 가 줄고 core 가 그대로면 보조인자가 **형태 상태**를 "
                  "고친 것이다. 셋 다 그대로면 조성만으로는 상태가 지정되지 않는다.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""EXP-22 (E-B) 2단계 · 강제를 세 방향으로 올린다.

1단계에서 확인된 것
  `force: true` 는 도달한다. 계측 결과 `ContactPotentital.compute_args` 가 750회 호출되고
  원자쌍 212개 · union 3개 · 임계 6.0 A 를 정확히 받는다. 그런데도 쌍 거리는
  18.4 -> 17.1 A 로 거의 안 움직이고 접힘/충돌도 그대로다. **밀지만 모델이 더 세게 되민다.**

  코드에서 왜 약한지도 보인다.
    guidance_weight = PiecewiseStepFunction([0.25,0.75],[0.0,0.5,1.0]) on steering_t
        steering_t = 1 - step/N 이므로 마지막 25% 구간에서 **가중치가 0** 이다.
    union_lambda   = ExponentialInterpolation(start=8.0, end=0.0, alpha=-2.0)
        steering_t=1(초반)에서 0, steering_t=0(후반)에서 8. 즉 초반에는 union 이
        soft-min 이 아니라 **212개 원자쌍의 평균**이라 목표 자체가 기하학적으로 불가능하고
        힘이 서로 상쇄된다. 제대로 min 이 되는 후반에는 가중치가 이미 0 이다.

2단계 팔 (세 방향, 서로 독립)
  b3  거리 완화     3쌍 · force · **8 A**        만족 가능한 목표로 낮춘다 (자문 권고)
  b6  개수 증가     **정답 접촉쌍 전부**(최대 20) · force · 6 A
                    쌍이 많아지면 힘이 한 방향으로 모인다. 3쌍이 부족한 것인지 가른다.
  b5  스티어링 강화 b1 과 **같은 yaml** 에 `--use_potentials` 를 준다.
                    fk_steering(입자 3개 + 에너지 기반 재샘플링)과 physical_guidance 가
                    켜진다. 재샘플링은 기울기와 달리 **제약을 잘 지킨 표본을 고르는** 방식
                    이라 실패 모드가 다르다. yaml 이 아니라 실행 플래그로 준다.

판정
  셋 중 하나라도 충족률이 오르고 DockQ 가 따라오면 -> 접촉 채널은 쓸 수 있다.
  충족률만 오르고 DockQ 가 안 따라오면 -> 정보량 문제. E-C(쌍의 배치)로 간다.
  셋 다 충족률이 안 오르면 -> 이 백본에서 접촉 채널은 강제 불가. 그것이 결론이다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_pilot import load as load_struct           # noqa: E402
from fold_quality import pair_chain                   # noqa: E402


def split_constraints(text: str) -> str:
    lines = text.rstrip("\n").split("\n")
    at = next((i for i, l in enumerate(lines) if l.startswith("constraints:")), None)
    return "\n".join(lines[:at] if at is not None else lines)


def true_pairs(cid, rows, cap=20, cut=5.0):
    """등재 구조의 사슬 간 접촉 잔기 쌍을 **입력 서열 번호**로 돌려준다."""
    row = rows[cid]
    natp, _ = load_struct(Path("data") / row["structure_path"])
    prot = [e["protein"] for e in row["sequences"] if "protein" in e]
    if len(prot) != 2:
        return []
    mapped = []
    for e in prot:
        ps = e["sequence"]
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
            return []
        mapped.append((e["id"], best[1], {int(a): int(b) for a, b in zip(best[2], best[3])}))
    (idA, nA, mA), (idB, nB, mB) = mapped
    if nA == nB:
        return []
    RA = np.asarray(natp[nA]["rep"], float)
    RB = np.asarray(natp[nB]["rep"], float)
    D = np.linalg.norm(RA[:, None, :] - RB[None, :, :], axis=-1)
    D = np.where(np.isfinite(D), D, np.inf)
    out = []
    for i, j in zip(*np.where(D < cut + 3.0)):     # CB 기준이므로 여유를 둔다
        if int(i) in mA and int(j) in mB:
            out.append((float(D[i, j]), idA, mA[int(i)] + 1, idB, mB[int(j)] + 1))
    out.sort()
    return out[:cap]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path,
                    default=Path("data/boltz_cache_input/cache_list.jsonl"))
    ap.add_argument("--ids", type=Path, default=Path("data/_unrescued.txt"))
    ap.add_argument("--oracle-dir", type=Path, default=Path("data/oracle"))
    ap.add_argument("--out", type=Path, default=Path("data/frc"))
    ap.add_argument("--cap", type=int, default=20)
    args = ap.parse_args()

    rows = {r["complex_id"]: r for r in
            (json.loads(l) for l in args.rows.open(encoding="utf-8"))}
    ids = [l.strip() for l in args.ids.read_text().split() if l.strip()]
    (args.out / "b6").mkdir(parents=True, exist_ok=True)

    n, sizes, skip = 0, [], []
    for cid in ids:
        base = args.oracle_dir / "ctl" / ("%s.yaml" % cid)
        if not base.exists():
            skip.append(cid)
            continue
        prs = true_pairs(cid, rows, cap=args.cap)
        if len(prs) < 3:
            skip.append(cid)
            continue
        body = split_constraints(base.read_text(encoding="utf-8"))
        blk = ["constraints:"]
        for _d, cA, iA, cB, iB in prs:
            blk += ["  - contact:",
                    "      token1: [%s, %d]" % (cA, iA),
                    "      token2: [%s, %d]" % (cB, iB),
                    "      max_distance: 6",
                    "      force: true"]
        (args.out / "b6" / ("%s.yaml" % cid)).write_text(
            body + "\n" + "\n".join(blk) + "\n", encoding="utf-8")
        n += 1
        sizes.append(len(prs))

    import statistics as st
    print("b6 %d개 생성 · 쌍 개수 중앙 %s (기존 팔은 3쌍)"
          % (n, st.median(sizes) if sizes else "-"))
    if skip:
        print("건너뜀 %d개: %s" % (len(skip), [c[9:] for c in skip]))


if __name__ == "__main__":
    main()

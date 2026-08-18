#!/usr/bin/env python
"""EXP-20 보강 · 양쪽 체인에 정답 포켓을 주는 팔.

왜 필요한가
  EXP-20 에서 정답 **약한 쪽**만 준 팔(`gt_weak`)이 50개 중 3개만 살렸다. 접힘 진단은
  이 집합의 개별 사슬 접힘이 오히려 8BU* 보다 정확함을 보였으므로(최악 사슬 RMSD 중앙
  1.81 A 대 3.15 A), 원인은 접힘이 아니다.

  남은 후보는 **가교의 전제**다. 8BU* 에서 "약한 쪽만 채우면 오라클 재현"이 성립한 것은
  강한 쪽 포켓을 모델이 이미 정확히 알고 있었기 때문이다(top-3 정밀도 1.000). 새 집합은
  접촉이 대칭적이어서(약/강 비율 중앙 0.70) 확실한 "강한 쪽"이 없을 수 있고, 그렇다면
  약한 쪽을 채워도 반대쪽이 비어 가교가 성립하지 않는다.

  이 팔이 그것을 가른다. MGBench 49개에서 이미 돌린 대비를 그대로 옮긴다:
      약한 쪽만 12/49  대  양쪽 22/47

  ⭐ 사전등록
    both 가 gt_weak 보다 뚜렷이 높다  -> 가교 기전은 살아 있고 이 집합에서는 **양쪽이**
                                        빠져 있다. 논문의 "약한 쪽이 전부다" 는 8BU* 류에
                                        한정된 진술로 좁혀 서술한다.
    both 도 낮다                      -> 가교 기전 자체가 이 집합에 적용되지 않는다.
                                        더 근본적인 결핍이며 별도 진단이 필요하다.
    판정선: both >= 10/50 이면 전자, <= 5/50 이면 후자, 사이면 판정 보류.

강한 쪽도 **정답**을 쓴다는 점이 `gt_weak` 과의 유일한 차이다(그쪽은 동결 head 예측).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path,
                    default=Path("data/boltz_cache_input/cache_list_mgd_core.jsonl"))
    ap.add_argument("--ids", type=Path, default=Path("data/_e20_targets.txt"))
    ap.add_argument("--target-dir", type=Path, default=Path("train_targets"))
    ap.add_argument("--yaml-src", type=Path, default=Path("data/yaml_mgdcore_off"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/e20b/both"))
    ap.add_argument("--max-distance", type=float, default=6.0)
    ap.add_argument("--pocket-cut", type=float, default=8.0)
    args = ap.parse_args()

    rows = {r["complex_id"]: r for r in
            (json.loads(l) for l in args.rows.open(encoding="utf-8"))}
    ids = [l.strip() for l in args.ids.read_text().split() if l.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    stat, skip = [], []
    for cid in ids:
        r = rows.get(cid)
        src = args.yaml_src / f"{cid}.yaml"
        tf = args.target_dir / f"{cid}.npz"
        if r is None or not src.exists() or not tf.exists():
            skip.append((cid, "입력 없음"))
            continue
        prot = [e["protein"] for e in r["sequences"] if "protein" in e]
        lig = [e["ligand"] for e in r["sequences"] if "ligand" in e]
        if len(prot) != 2 or len(lig) != 1:
            skip.append((cid, "2+1 아님"))
            continue
        na, nb = len(prot[0]["sequence"]), len(prot[1]["sequence"])
        cA, cB, cl = prot[0]["id"], prot[1]["id"], lig[0]["id"]

        tg = np.load(tf)
        near = tg["lig_nearest"]
        base = tg["token_mask"] & tg["is_protein"] & np.isfinite(near)
        hit = np.where(base & (near < args.pocket_cut))[0]
        A = sorted(int(i) + 1 for i in hit if i < na)
        B = sorted(int(i) - na + 1 for i in hit if na <= i < na + nb)
        if not A or not B:
            skip.append((cid, "가교 아님"))
            continue

        body = src.read_text(encoding="utf-8").rstrip("\n")
        contacts = ", ".join([f"[{cA}, {i}]" for i in A] + [f"[{cB}, {j}]" for j in B])
        (args.out_dir / f"{cid}.yaml").write_text(
            body + ("\nconstraints:\n  - pocket:\n      binder: %s\n"
                    "      contacts: [%s]\n      max_distance: %g\n"
                    % (cl, contacts, args.max_distance)), encoding="utf-8")
        stat.append(dict(complex_id=cid, n_A=len(A), n_B=len(B), n_total=len(A) + len(B)))

    (args.out_dir.parent / "both_stats.jsonl").write_text(
        "".join(json.dumps(s) + "\n" for s in stat), encoding="utf-8")
    import statistics as st
    print("yaml %d개 -> %s" % (len(stat), args.out_dir))
    if stat:
        print("나열 잔기 중앙 %.0f (A쪽 %.0f · B쪽 %.0f)"
              % (st.median(s["n_total"] for s in stat),
                 st.median(s["n_A"] for s in stat), st.median(s["n_B"] for s in stat)))
    if skip:
        import collections
        print("건너뜀:", collections.Counter(x[1] for x in skip))


if __name__ == "__main__":
    main()

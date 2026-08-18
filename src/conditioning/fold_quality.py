#!/usr/bin/env python
"""무제약 예측에서 **개별 사슬의 접힘 정확도**만 따로 잰다.

왜 필요한가
  EXP-20 에서 정답 약한쪽 포켓(천장)이 50개 중 3개만 살렸다. 제약이 안 통한 것인지,
  아니면 애초에 **백본이 그 단백질의 접힘을 못 풀어서** 제약이 가리키는 3차원 위치
  자체가 틀린 것인지 구분되지 않는다.

  잔기 번호로 주는 제약은 결국 "이 잔기들 근처에 리간드가 있다"인데, 그 잔기들의
  3차원 배치가 틀리면 제약이 지목하는 공간이 틀린다. 따라서 접힘 정확도는 제약 실험의
  **전제 조건**이고, 비싼 템플릿 오라클을 돌리기 전에 공짜로 확인할 수 있다.

무엇을 재는가
  복합체별로 각 단백질 사슬을 등재 구조와 **사슬 단위로 따로** 중첩한 뒤
    - RMSD (CB, 글리신은 CA)
    - 5 A 이내 잔기 비율 (TM 대용, 사슬 단위)
  조립(계면)은 보지 않는다. 순수하게 "이 단백질 하나를 제대로 접었는가"만 본다.

비교군
  8BU* 계열(공급 경로가 0/20 -> 20/20 으로 통하는 집합)과 EXP-20 대상 50개를 같은
  방식으로 재어 나란히 놓는다.
"""
from __future__ import annotations

import argparse
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_pilot import load as load_struct  # noqa: E402


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """P 를 Q 에 최적 중첩한 뒤 RMSD."""
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    V, S, Wt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(V @ Wt))
    D = np.diag([1.0, 1.0, d])
    R = V @ D @ Wt
    Pr = Pc @ R
    return float(np.sqrt(((Pr - Qc) ** 2).sum(1).mean())), Pr, Qc


def pair_chain(nat_seq: str, prd_seq: str):
    """서열 정렬로 (등재 인덱스, 예측 인덱스) 쌍을 만든다."""
    idx_n, idx_p = [], []
    for a, b, n in SequenceMatcher(None, nat_seq, prd_seq, autojunk=False).get_matching_blocks():
        for k in range(n):
            idx_n.append(a + k)
            idx_p.append(b + k)
    return np.asarray(idx_n, int), np.asarray(idx_p, int)


def find_pred(root: Path, cid: str):
    hits = sorted(root.glob(f"*/boltz_results_*/predictions/*{cid}/*{cid}_model_0.cif"))
    if hits:
        return hits[0]
    hits = sorted(root.glob(f"*/{cid}/{cid}_model_0.cif"))
    return hits[0] if hits else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--pred-root", type=Path, required=True)
    ap.add_argument("--label", default="set")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rows = {json.loads(l)["complex_id"]: json.loads(l)
            for l in args.rows.open(encoding="utf-8")}
    ids = [l.strip() for l in args.ids.read_text().split() if l.strip()]

    recs, skip = [], 0
    for cid in ids:
        r = rows.get(cid)
        pred = find_pred(args.pred_root, cid)
        if r is None or pred is None:
            skip += 1
            continue
        try:
            nat_ch, _ = load_struct(Path("data") / r["structure_path"])
            prd_ch, _ = load_struct(pred)
        except Exception:
            skip += 1
            continue
        prot = [e["protein"] for e in r["sequences"] if "protein" in e]
        per = []
        for p in prot:
            c = p["id"]
            if c not in nat_ch or c not in prd_ch:
                continue
            ns, ps = "".join(nat_ch[c]["seq"]), "".join(prd_ch[c]["seq"])
            i_n, i_p = pair_chain(ns, ps)
            if len(i_n) < 20:
                continue
            N = np.asarray(nat_ch[c]["rep"], float)[i_n]
            P = np.asarray(prd_ch[c]["rep"], float)[i_p]
            ok = np.isfinite(N).all(1) & np.isfinite(P).all(1)
            if ok.sum() < 20:
                continue
            rms, Pr, Qc = kabsch_rmsd(P[ok], N[ok])
            within5 = float((np.linalg.norm(Pr - Qc, axis=1) < 5.0).mean())
            per.append(dict(chain=c, n=int(ok.sum()), rmsd=round(rms, 2),
                            frac5=round(within5, 3)))
        if per:
            recs.append(dict(complex_id=cid, chains=per,
                             worst_rmsd=max(x["rmsd"] for x in per),
                             worst_frac5=min(x["frac5"] for x in per)))

    import statistics as st
    print("=== %s · 개별 사슬 접힘 정확도 (무제약 예측) ===" % args.label)
    print("복합체 %d개 (건너뜀 %d)" % (len(recs), skip))
    if not recs:
        return
    wr = [r["worst_rmsd"] for r in recs]
    wf = [r["worst_frac5"] for r in recs]
    print("  복합체 내 **최악 사슬** 기준")
    print("    RMSD  중앙 %.2f A · 사분위 %.2f~%.2f" %
          (st.median(wr), np.percentile(wr, 25), np.percentile(wr, 75)))
    print("    5A 이내 비율 중앙 %.3f" % st.median(wf))
    for thr in (0.8, 0.6):
        n = sum(1 for f in wf if f >= thr)
        print("    양쪽 사슬 모두 5A 이내 비율 >= %.1f : %d/%d (%.0f%%)"
              % (thr, n, len(wf), 100 * n / len(wf)))
    bad = sum(1 for f in wf if f < 0.5)
    print("    🔴 접힘 실패(<0.5) : %d/%d" % (bad, len(wf)))
    if args.out:
        args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs),
                            encoding="utf-8")
        print("-> %s" % args.out)


if __name__ == "__main__":
    main()

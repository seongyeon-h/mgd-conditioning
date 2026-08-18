#!/usr/bin/env python
"""EXP-21 (E-A) 사전점검 · 넣어 준 보조인자가 **P-loop 에 앉는가**.

왜 필요한가
  보조인자를 단순 리간드로 덧붙이면 모델이 그 결합 자리를 스스로 찾아야 한다. 찾지
  못하고 엉뚱한 곳에 뜨면 우리는 조성을 고친 것이 아니라 **떠다니는 분자 하나를 더한
  것**이고, a1/a2 의 결과는 가설을 검증하지 못한다. 그 경우에는
  `pocket: 뉴클레오타이드 -> P-loop` 제약을 덧댄 팔이 따로 필요하다.

무엇을 재는가
  1. 자기일관 지표(정답 구조 불필요) - 예측된 뉴클레오타이드의 어느 원자든 그 사슬의
     P-loop(`G.{4}GK[ST]`) 잔기 CB 로부터 5 A 이내인가.
  2. 오라클 지표 - KRAS 사슬을 등재에 중첩한 뒤 예측 뉴클레오타이드 중심과 등재
     뉴클레오타이드 중심 사이 거리.

  1번이 게이트다. 2번은 1번이 자기기만이 아님을 확인하는 대조다.

뉴클레오타이드 식별
  예측 파일은 리간드를 CCD 코드가 아니라 LIG/LIG1 로 적는다. 따라서 조성으로 고른다:
  인(P)을 포함하고 원자 수가 GNP(32)/GDP(28)에 가장 가까운 헤테로 그룹. 접착제 ZNI 는
  62원자에 인이 없으므로 섞이지 않는다.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_pilot import load as load_struct           # noqa: E402
from fold_quality import pair_chain                   # noqa: E402

PLOOP = re.compile(r"G.{4}GK[ST]")
NUC_ATOMS = {"GNP": 32, "GDP": 28}


def nucleotide(het, want_n):
    """인을 가진 헤테로 그룹 중 원자 수가 기대치에 가장 가까운 것."""
    cands = []
    for k, v in het.items():
        el = [str(e).upper() for e in (v.get("elem_list") or [])]
        if "P" not in el:
            continue
        cands.append((abs(len(v["xyz"]) - want_n), k, v))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0])
    return cands[0][2] if cands[0][0] <= 6 else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path,
                    default=Path("data/boltz_cache_input/cache_list.jsonl"))
    ap.add_argument("--pred", type=Path, required=True,
                    help="data/cof_flat/s17 처럼 팔 디렉터리들의 부모")
    ap.add_argument("--arm", default="a1")
    ap.add_argument("--stats", type=Path, default=Path("data/cof/cof_stats.jsonl"))
    ap.add_argument("--cut", type=float, default=5.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rows = {r["complex_id"]: r for r in
            (json.loads(l) for l in args.rows.open(encoding="utf-8"))}
    stats = {s["complex_id"]: s for s in
             (json.loads(l) for l in args.stats.open(encoding="utf-8"))}

    recs = []
    for cid, s in stats.items():
        want = next((NUC_ATOMS[c] for c in s["deposited"] if c in NUC_ATOMS), None)
        if want is None:
            continue
        pth = sorted((args.pred / args.arm / cid).glob("%s_model_*.cif" % cid))
        if not pth:
            recs.append(dict(complex_id=cid, status="예측없음"))
            continue
        prd, phet = load_struct(pth[0])
        nuc = nucleotide(phet, want)
        if nuc is None:
            recs.append(dict(complex_id=cid, status="뉴클레오타이드없음"))
            continue
        X = np.asarray(nuc["xyz"], float)

        # P-loop 을 가진 사슬을 입력 서열에서 찾는다
        hit = None
        for e in rows[cid]["sequences"]:
            if "protein" not in e:
                continue
            m = PLOOP.search(e["protein"]["sequence"])
            if m and e["protein"]["id"] in prd:
                hit = (e["protein"]["id"], m.start(), m.end(), e["protein"]["sequence"])
                break
        if hit is None:
            recs.append(dict(complex_id=cid, status="P-loop없음"))
            continue
        ch, a, b, seq = hit
        rep = np.asarray(prd[ch]["rep"], float)[a:b]
        rep = rep[np.isfinite(rep).all(1)]
        d_self = float(np.linalg.norm(rep[:, None, :] - X[None, :, :], axis=-1).min())

        # 오라클 대조: 그 사슬을 등재에 중첩한 뒤 뉴클레오타이드 중심 거리
        d_ref = None
        try:
            natp, nathet = load_struct(Path("data") / rows[cid]["structure_path"])
            ps = "".join(prd[ch]["seq"])
            best = None
            for nch, dd in natp.items():
                ns = "".join(dd["seq"])
                if len(ns) < 20:
                    continue
                i_n, i_p = pair_chain(ns, ps)
                cov = len(i_n) / max(1, min(len(ns), len(ps)))
                if best is None or cov > best[0]:
                    best = (cov, nch, i_n, i_p)
            if best and best[0] > 0.8:
                _, nch, i_n, i_p = best
                N = np.asarray(natp[nch]["rep"], float)[i_n]
                P = np.asarray(prd[ch]["rep"], float)[i_p]
                m = np.isfinite(N).all(1) & np.isfinite(P).all(1)
                N, P = N[m], P[m]
                pc, qc = P.mean(0), N.mean(0)
                V, S, Wt = np.linalg.svd((P - pc).T @ (N - qc))
                R = V @ np.diag([1, 1, np.sign(np.linalg.det(V @ Wt))]) @ Wt
                Xt = (X - pc) @ R + qc
                # 등재에서 그 사슬에 가장 가까운 인 함유 그룹
                ref = None
                for k, v in nathet.items():
                    nm = k[1] if isinstance(k, tuple) else str(k)
                    if nm in NUC_ATOMS:
                        Y = np.asarray(v["xyz"], float)
                        dm = float(np.linalg.norm(N[:, None, :] - Y[None, :, :],
                                                  axis=-1).min())
                        if ref is None or dm < ref[0]:
                            ref = (dm, Y)
                if ref is not None:
                    d_ref = float(np.linalg.norm(Xt.mean(0) - ref[1].mean(0)))
        except Exception as exc:                                  # noqa: BLE001
            d_ref = None
            recs.append(dict(complex_id=cid, status="오라클대조실패 %s" % exc))
            continue

        recs.append(dict(complex_id=cid, status="ok", chain=ch,
                         ploop="%d-%d" % (a + 1, b), n_atoms=len(X),
                         d_ploop=d_self, d_ref=d_ref,
                         seated=bool(d_self <= args.cut)))

    ok = [r for r in recs if r.get("status") == "ok"]
    rate = (sum(r["seated"] for r in ok) / len(ok)) if ok else 0.0
    print("팔 %s · 판정 가능 %d/%d" % (args.arm, len(ok), len(recs)))
    for r in sorted(recs, key=lambda x: x.get("d_ploop", 1e9)):
        if r.get("status") != "ok":
            print("   %-6s %s" % (r["complex_id"][9:], r["status"]))
        else:
            print("   %-6s 사슬%s P-loop %-7s 거리 %5.1f A %s · 등재대조 %s"
                  % (r["complex_id"][9:], r["chain"], r["ploop"], r["d_ploop"],
                     "안착" if r["seated"] else "미안착",
                     "-" if r["d_ref"] is None else "%.1f A" % r["d_ref"]))
    if ok:
        print("안착률 %.2f (%d/%d) · P-loop 거리 중앙 %.1f A · 등재 대조 중앙 %s"
              % (rate, sum(r["seated"] for r in ok), len(ok),
                 st.median(r["d_ploop"] for r in ok),
                 "%.1f A" % st.median([r["d_ref"] for r in ok if r["d_ref"] is not None])
                 if any(r["d_ref"] is not None for r in ok) else "-"))
    print("GATE=%s" % ("PASS" if rate >= 0.6 else "FAIL"))
    if args.out:
        args.out.write_text(json.dumps(
            dict(arm=args.arm, rate=rate, records=recs), ensure_ascii=False, indent=1),
            encoding="utf-8")


if __name__ == "__main__":
    main()

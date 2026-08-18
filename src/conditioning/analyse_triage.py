#!/usr/bin/env python
"""EXP-24 분석 · 조건화가 **화합물 판별**로 이전되는가 (히트 선별 축).

판정
  양성(같은 단백질 쌍에 실제로 결정된 다른 글루) 대 음성(교차 짝짓기)을 가르는가.
  점수는 **정답 구조를 전혀 쓰지 않는 것만** 쓴다---실제 스크리닝에서 쓸 수 있어야 하므로.

    protein_iptm   두 단백질이 서로에 대해 확신하는가
    ligand_iptm    리간드가 단백질에 대해 확신하는가
    iptm / ptm     전역 확신도
    bridge         예측에서 리간드가 **두 사슬 모두**에 5 A 이내로 닿는가 (글루의 정의)
    n_iface        예측 계면 접촉 수 (CB 8 A)

  AUC 는 Mann-Whitney U 로 계산한다(양성 점수가 음성보다 클 확률). 0.5 가 우연이다.
  계열마다 난이도가 다르므로 **계열 내 짝지은 비교**도 함께 낸다---양성과 음성이 같은
  단백질 쌍·같은 조건화를 공유하므로 이쪽이 교란이 적다.

⚠️ 이 설계의 한계는 결과와 함께 반드시 보고할 것
  - 활성/IC50 라벨이 존재하지 않는다. 음성은 '활성 없음'이 아니라 '다른 쌍의 글루'다.
  - 교차 글루가 우연히 이 쌍에도 붙을 수 있어 음성 라벨은 잡음을 포함한다.
  - n=30 대 30 이므로 AUC 표준오차는 약 0.08 이다. 파일럿이다.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_pilot import load as load_struct           # noqa: E402

KEYS = ["protein_iptm", "ligand_iptm", "iptm", "ptm", "complex_plddt",
        "confidence_score"]


def auc(pos, neg):
    """Mann-Whitney U 로 계산한 AUC. 동점은 0.5 로 센다."""
    if not pos or not neg:
        return float("nan")
    g = sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg)
    return g / (len(pos) * len(neg))


def auc_se(a, npos, nneg):
    """Hanley-McNeil 근사 표준오차."""
    if not (npos and nneg) or math.isnan(a):
        return float("nan")
    q1 = a / (2 - a)
    q2 = 2 * a * a / (1 + a)
    v = (a * (1 - a) + (npos - 1) * (q1 - a * a) + (nneg - 1) * (q2 - a * a))
    return math.sqrt(max(v, 0) / (npos * nneg))


def geom(pred_dir: Path, cid: str):
    """예측 내부 기하: 리간드가 두 사슬을 가교하는가, 계면 접촉 수."""
    p = sorted((pred_dir / cid).glob("%s_model_0.cif" % cid))
    if not p:
        return None
    prot, lig = load_struct(p[0])
    chs = [c for c in prot if len(prot[c]["seq"]) >= 5]
    if len(chs) < 2 or not lig:
        return None
    L = np.concatenate([np.asarray(v["xyz"], float) for v in lig.values()])
    touch = []
    for c in chs[:2]:
        R = np.asarray(prot[c]["rep"], float)
        d = np.nanmin(np.linalg.norm(R[:, None, :] - L[None, :, :], axis=-1), axis=1)
        touch.append(int(np.nansum(d < 5.0)))
    A = np.asarray(prot[chs[0]]["rep"], float)
    B = np.asarray(prot[chs[1]]["rep"], float)
    D = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)
    n_iface = int(np.nansum(D < 8.0))
    return dict(bridge=float(min(touch) >= 1), lig_touch=float(min(touch)),
                n_iface=float(n_iface))


def confidence(pred_dir: Path, cid: str):
    f = pred_dir / cid / ("confidence_%s_model_0.json" % cid)
    if not f.exists():
        return {}
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
    except Exception:                                            # noqa: BLE001
        return {}
    return {k: float(d[k]) for k in KEYS if k in d and d[k] is not None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=Path("data/tri/manifest.jsonl"))
    ap.add_argument("--flat", type=Path, default=Path("data/tri_flat"))
    ap.add_argument("--arms", default="off,on")
    args = ap.parse_args()

    man = [json.loads(l) for l in args.manifest.open(encoding="utf-8")]
    print("EXP-24 · 양성 %d · 음성 %d · 계열 %d"
          % (sum(m["label"] == 1 for m in man), sum(m["label"] == 0 for m in man),
             len({m["family"] for m in man})))

    for arm in args.arms.split(","):
        root = args.flat / arm
        if not root.exists():
            print("\n=== %s: 예측 없음" % arm)
            continue
        rec = []
        for m in man:
            g = geom(root, m["id"])
            if g is None:
                continue
            rec.append({**m, **g, **confidence(root, m["id"])})
        if not rec:
            print("\n=== %s: 판정 가능한 예측 없음" % arm)
            continue
        pos = [r for r in rec if r["label"] == 1]
        neg = [r for r in rec if r["label"] == 0]
        print("\n=== 팔 %s · 판정 가능 양성 %d / 음성 %d ==="
              % (arm, len(pos), len(neg)))
        print("%-16s %8s %8s %7s %7s   %s"
              % ("점수", "양성중앙", "음성중앙", "AUC", "±SE", "판정"))
        metrics = [k for k in ("protein_iptm", "ligand_iptm", "iptm", "ptm",
                               "confidence_score", "bridge", "lig_touch", "n_iface")
                   if any(k in r for r in rec)]
        for k in metrics:
            P = [r[k] for r in pos if k in r]
            N = [r[k] for r in neg if k in r]
            if not P or not N:
                continue
            a = auc(P, N)
            se = auc_se(a, len(P), len(N))
            z = abs(a - 0.5) / se if se and not math.isnan(se) else 0.0
            verdict = "유의" if z >= 1.96 else ("경향" if z >= 1.0 else "우연 수준")
            print("%-16s %8.3f %8.3f %7.3f %7.3f   %s"
                  % (k, st.median(P), st.median(N), a, se, verdict))

        # 계열 내 짝지은 비교 (같은 단백질 쌍 · 같은 조건화)
        print("  --- 계열 내 짝지은 비교 (양성이 음성보다 높은 계열 수) ---")
        for k in metrics:
            w = t = 0
            for fam in sorted({r["family"] for r in rec}):
                P = [r[k] for r in pos if r["family"] == fam and k in r]
                N = [r[k] for r in neg if r["family"] == fam and k in r]
                if not P or not N:
                    continue
                t += 1
                w += st.median(P) > st.median(N)
            if t:
                print("  %-16s %d/%d 계열" % (k, w, t))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""국소성 필터를 **모델 자신의 예측 좌표**로 다시 만든다.

🔴 왜 다시 만드는가
  `scripts_cache/build_locality_filter.py` 는 닻과 후보 잔기 사이 거리를
  `train_targets/<cid>.npz` 의 `token_xyz` 로 계산한다. 그 파일은 **정답 타깃**이며
  같은 파일의 `lig_nearest` 로 정답 포켓을 정의한다. 따라서 그 스크립트의 독스트링
  ("No ground truth enters")과 논문의 "정답은 어느 단계에서도 들어가지 않는다"는
  **사실이 아니다.**

  들어간 것을 정확히 구분하면:
    - 어느 잔기가 리간드에 닿는가(**라벨**)  -> 쓰지 않았다. 선택은 truth 를 참조하지 않는다
    - 약한 사슬의 **접힘 기하**(잔기 간 거리) -> 정답 구조에서 가져왔다

  접힘 기하는 단일 사슬 내부 성질이라 배포 상황에서도 모델의 예측 구조로 대체할 수
  있다. 그러나 "대체 가능하다"와 "대체해서 보였다"는 다르다. 이 스크립트가 후자를 만든다.

무엇을 쓰는가
  좌표 = **무제약 예측**(`ctl22`)의 CB 좌표. 배포 시 실제로 손에 쥐는 것과 같다.
  순위 = 학습된 약한쪽 예측기의 ranked-60 (원본과 동일)
  강한 쪽 = 동결 distogram head 자신의 예측 (원본과 동일)

  ⇒ 이 판본에는 정답이 **어느 형태로도** 들어가지 않는다.

출력
  yaml 과 함께 `locpred_stats.jsonl` 에 원본(정답 좌표) 선택과의 차이를 남긴다.
  선택 잔기 집합이 얼마나 달라지는지가 이 수정의 실질적 영향이다.
"""
from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_pilot import load as load_struct  # noqa: E402

MIN_DIST, MAX_DIST, NUM_BINS = 2.0, 22.0, 64


def load_head(ckpt: Path):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    W = [v for k, v in sd.items()
         if k.endswith("distogram_module.distogram.weight")][0].float().numpy()
    b = [v for k, v in sd.items() if k.endswith("distogram_module.distogram.bias")]
    B = b[0].float().numpy() if b else np.zeros(W.shape[0], np.float32)
    bd = torch.linspace(MIN_DIST, MAX_DIST, NUM_BINS - 1)
    h = bd[1] - bd[0]
    cen = torch.cat([bd[:1] - h / 2, (bd[:-1] + bd[1:]) / 2, bd[-1:] + h / 2])
    return W, B, cen.numpy()


def load_z(p: Path) -> np.ndarray:
    d = np.load(p)
    dt = str(d["_dtype"][0]) if "_dtype" in d else "bf16"
    a = d["z"]
    t = torch.from_numpy(a).view(torch.bfloat16) if dt == "bf16" else torch.from_numpy(a)
    return t.float().numpy()


def find_pred_cif(root: Path, cid: str) -> Path | None:
    hits = sorted(root.glob(f"*/boltz_results_*/predictions/*{cid}/*{cid}_model_0.cif"))
    return hits[0] if hits else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, default=Path("data/_mg88.jsonl"))
    ap.add_argument("--pred", type=Path, default=Path("data/pred_ranked60.jsonl"))
    ap.add_argument("--pred-struct", type=Path, default=Path("data/ctl22_out"),
                    help="무제약 예측 출력 루트 — 여기서 좌표를 읽는다")
    ap.add_argument("--cache-dir", type=Path, default=Path("data/trunk_cache"))
    ap.add_argument("--target-dir", type=Path, default=Path("train_targets"),
                    help="채점용 truth 계산에만 쓰고 선택에는 쓰지 않는다")
    ap.add_argument("--ckpt", type=Path,
                    default=Path(os.environ.get("BOLTZ_CKPT", "checkpoints/boltz2_conf.ckpt")))
    ap.add_argument("--yaml-src", type=Path, default=Path("data/yaml88_off"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/e18lp"))
    ap.add_argument("--radius", type=float, default=12.0)
    ap.add_argument("--caps", type=int, nargs="+", default=[9, 15])
    ap.add_argument("--max-distance", type=float, default=6.0)
    ap.add_argument("--pocket-cut", type=float, default=8.0)
    ap.add_argument("--prob", type=float, default=0.5)
    ap.add_argument("--min-per-chain", type=int, default=3)
    ap.add_argument("--max-per-chain", type=int, default=45)
    ap.add_argument("--fallback-topk", type=int, default=8)
    args = ap.parse_args()

    W, B, CEN = load_head(args.ckpt)
    rows = {r["complex_id"]: r for r in
            (json.loads(l) for l in args.rows.open(encoding="utf-8"))}
    pred = {r["complex_id"]: r for r in
            (json.loads(l) for l in args.pred.open(encoding="utf-8"))}

    arms = [f"locp{c}" for c in args.caps]
    for a in arms:
        (args.out_dir / a).mkdir(parents=True, exist_ok=True)

    stat, skip = [], []
    for cid, pr in sorted(pred.items()):
        r = rows.get(cid)
        src = args.yaml_src / f"{cid}.yaml"
        zf = args.cache_dir / f"{cid}.npz"
        tf = args.target_dir / f"{cid}.npz"
        cif = find_pred_cif(args.pred_struct, cid)
        if r is None or not src.exists() or not zf.exists() or cif is None:
            skip.append((cid, "입력 없음"))
            continue
        prot = [e["protein"] for e in r["sequences"] if "protein" in e]
        lig = [e["ligand"] for e in r["sequences"] if "ligand" in e]
        if len(prot) != 2 or len(lig) != 1:
            skip.append((cid, "2+1 아님"))
            continue
        na, nb = len(prot[0]["sequence"]), len(prot[1]["sequence"])
        cl = lig[0]["id"]
        if pr["weak_len"] == na:
            weak_id, strong_id, s_lo, s_hi, w_lo = prot[0]["id"], prot[1]["id"], na, na + nb, 0
        elif pr["weak_len"] == nb:
            weak_id, strong_id, s_lo, s_hi, w_lo = prot[1]["id"], prot[0]["id"], 0, na, na
        else:
            skip.append((cid, "약한 사슬 모호"))
            continue

        # ---- 좌표: 모델 자신의 무제약 예측에서 ------------------------------
        try:
            chains, _ = load_struct(cif)
        except Exception as e:  # noqa: BLE001
            skip.append((cid, f"cif 못 읽음 {e}"))
            continue
        if weak_id not in chains:
            skip.append((cid, f"예측에 사슬 {weak_id} 없음"))
            continue
        pxyz = np.asarray(chains[weak_id]["rep"], float)   # CB (GLY 는 CA)
        if len(pxyz) < pr["weak_len"]:
            skip.append((cid, f"예측 사슬 짧음 {len(pxyz)}<{pr['weak_len']}"))
            continue

        # ---- 채점용 truth (선택에는 쓰지 않는다) -----------------------------
        truth = set()
        if tf.exists():
            tg = np.load(tf)
            near = tg["lig_nearest"]
            base = tg["token_mask"] & tg["is_protein"] & np.isfinite(near)
            inW = np.zeros_like(base)
            inW[w_lo:w_lo + pr["weak_len"]] = True
            truth = {int(i) - w_lo + 1 for i in
                     np.where(base & inW & (near < args.pocket_cut))[0]}

        # ---- 강한 쪽: 동결 head 자신의 예측 (원본과 동일) ---------------------
        z = load_z(zf)
        n = z.shape[0]
        pi, lj = np.arange(na + nb), np.arange(na + nb, n)
        zs = z[np.ix_(pi, lj)] + z[np.ix_(lj, pi)].transpose(1, 0, 2)
        lo_ = zs @ W.T + B
        lo_ -= lo_.max(-1, keepdims=True)
        pp = np.exp(lo_)
        pp /= pp.sum(-1, keepdims=True)
        score = pp[..., CEN < args.pocket_cut].sum(-1).max(-1)
        sS = score[s_lo:s_hi]
        sel = np.where(sS > args.prob)[0]
        if len(sel) < args.min_per_chain:
            sel = np.argsort(-sS)[:args.fallback_topk]
        elif len(sel) > args.max_per_chain:
            sel = sel[np.argsort(-sS[sel])[:args.max_per_chain]]
        strong = sorted(int(i) + 1 for i in sel)
        if not strong:
            skip.append((cid, "강한 쪽 비어 있음"))
            continue

        # ---- 국소성 필터 · 좌표만 예측 구조에서 -----------------------------
        ranked = pr["ranked"]
        anchor = None
        for rr in ranked:
            k = rr - 1
            if 0 <= k < len(pxyz) and np.isfinite(pxyz[k]).all():
                anchor = pxyz[k]
                break
        if anchor is None:
            skip.append((cid, "닻 좌표 없음"))
            continue

        body = src.read_text(encoding="utf-8").rstrip("\n")
        for cap in args.caps:
            keep, depth = [], 0
            for rr in ranked:
                if len(keep) >= cap:
                    break
                depth += 1
                k = rr - 1
                if not (0 <= k < len(pxyz)) or not np.isfinite(pxyz[k]).all():
                    continue
                if float(np.linalg.norm(pxyz[k] - anchor)) <= args.radius:
                    keep.append(rr)
            if not keep:
                continue
            contacts = ", ".join([f"[{weak_id}, {i}]" for i in sorted(keep)]
                                 + [f"[{strong_id}, {j}]" for j in strong])
            (args.out_dir / f"locp{cap}" / f"{cid}.yaml").write_text(
                body + ("\nconstraints:\n  - pocket:\n      binder: %s\n"
                        "      contacts: [%s]\n      max_distance: %g\n"
                        % (cl, contacts, args.max_distance)), encoding="utf-8")
            nt = sum(1 for k in keep if k in truth)
            stat.append(dict(complex_id=cid, arm=f"locp{cap}", cap=cap,
                             n_kept=len(keep), depth_reached=depth,
                             n_true=nt, precision=round(nt / len(keep), 3),
                             recall=round(nt / max(1, len(truth)), 3),
                             kept=sorted(keep)))

    (args.out_dir / "locpred_stats.jsonl").write_text(
        "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in stat), encoding="utf-8")
    import collections
    import statistics as st
    print("복합체 %d개 · yaml %d개"
          % (len({s["complex_id"] for s in stat}),
             sum(len(list((args.out_dir / a).glob("*.yaml"))) for a in arms)))
    for a in arms:
        g = [s for s in stat if s["arm"] == a]
        if not g:
            continue
        print("%-7s 유지 중앙 %.0f · 도달 순위 중앙 %.0f · 정밀도 중앙 %.3f"
              % (a, st.median(s["n_kept"] for s in g),
                 st.median(s["depth_reached"] for s in g),
                 st.median(s["precision"] for s in g)))
    if skip:
        print("건너뜀 %d개:" % len(skip), collections.Counter(x[1] for x in skip))


if __name__ == "__main__":
    main()

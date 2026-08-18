#!/usr/bin/env python
"""EXP-20 · 영역 주장의 팔 생성 — 약한 쪽을 복합체마다 판정하는 일반화 버전.

`scripts_cache/build_bracket.py`(EXP-16b)의 논리를 그대로 옮기되 두 곳을 고친다.

🔴 고친 것 1 — 약한 쪽 하드코딩
  원본은 `inA[:na] = True` 로 **체인 A 를 약한 쪽으로 가정**한다. 8BU* 계열에서는
  우연히 맞지만 일반적으로 틀리다. MGD 코어 77개 중 **31개는 체인 B 가 약한 쪽**이다.
  프로젝트 정본 정의(`scripts_train/build_weakside_dataset.py:207`)를 따른다:
      weak = 리간드 접촉(lig_nearest < 8 A)이 **더 적은** 사슬,  단 양쪽 모두 > 0(가교)

🔴 고친 것 2 — 사슬 내 인덱스 오프셋
  원본은 `weak = ranked[0] + 1` 로 전역 토큰 인덱스를 그대로 잔기 번호로 쓴다. 체인 A가
  약한 쪽일 때는 전역 인덱스와 사슬 내 인덱스가 같아서 맞지만, **체인 B가 약한 쪽이면
  `na` 만큼 빼지 않으면 엉뚱한 잔기를 지목한다.** 여기서는 두 사슬 모두 명시적으로
  사슬 시작 오프셋을 빼고 1-based 로 변환한다.

팔
  gt_weak  약한 쪽 GT 포켓 전체            = 천장
  k1 / k2  리간드에 가장 가까운 참 잔기 1개 / 2개
  noise9   참 잔기 0개 · GT 포켓 중심에서 8~20 A 껍질의 비접촉 잔기 9개
           (EXP-16b 와 **같은 정의**. 비교 가능성을 위해 개수 9를 바꾸지 않는다)
  far9     참 잔기 0개 · 같은 방식이되 25~40 A 껍질
           → 20 A 는 되고 40 A 는 안 된다는 사이 구간을 처음으로 괄호친다

강한 쪽은 전 팔 공통으로 **동결 head 자신의 예측**이며, 이는 EXP-16/18/19 와 동일하다.

⭐ 사전등록 (팔을 돌리기 전에 기록)
  H-A  noise9 는 gt_weak 의 50% 이상을 회복한다        (영역 주장이 계열을 넘어 일반화)
  H-B  far9 는 바닥과 구분되지 않는다                  (영역에 상한이 있다)
  H-C  결과는 k1 <= k2 <= gt_weak 순서를 크게 뒤집지 않는다
  실패 시: noise9 가 바닥 수준이면 영역 주장은 8BU* 계열 고유 현상으로 축소 서술한다.
"""
from __future__ import annotations

import os
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path,
                    default=Path("data/boltz_cache_input/cache_list_mgd_core.jsonl"))
    ap.add_argument("--ids", type=Path, default=Path("data/_e20_targets.txt"))
    ap.add_argument("--cache-dir", type=Path, default=Path("data/trunk_cache"))
    ap.add_argument("--target-dir", type=Path, default=Path("train_targets"))
    ap.add_argument("--ckpt", type=Path,
                    default=Path(os.environ.get("BOLTZ_CKPT", "checkpoints/boltz2_conf.ckpt")))
    ap.add_argument("--yaml-src", type=Path, default=Path("data/yaml_mgdcore_off"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/e20"))
    ap.add_argument("--max-distance", type=float, default=6.0)
    ap.add_argument("--pocket-cut", type=float, default=8.0)
    ap.add_argument("--prob", type=float, default=0.5)
    ap.add_argument("--min-per-chain", type=int, default=3)
    ap.add_argument("--max-per-chain", type=int, default=45)
    ap.add_argument("--fallback-topk", type=int, default=8)
    ap.add_argument("--near-lo", type=float, default=8.0)
    ap.add_argument("--near-hi", type=float, default=20.0)
    ap.add_argument("--far-lo", type=float, default=25.0)
    ap.add_argument("--far-hi", type=float, default=40.0)
    ap.add_argument("--noise-n", type=int, default=9)
    args = ap.parse_args()

    W, B, CEN = load_head(args.ckpt)
    rows = {r["complex_id"]: r for r in
            (json.loads(l) for l in args.rows.open(encoding="utf-8"))}
    ids = [l.strip() for l in args.ids.read_text().split() if l.strip()]

    arms = ["gt_weak", "k1", "k2", "noise9", "far9"]
    for a in arms:
        (args.out_dir / a).mkdir(parents=True, exist_ok=True)

    stat, skip = [], []
    for cid in ids:
        r = rows.get(cid)
        src = args.yaml_src / f"{cid}.yaml"
        zf = args.cache_dir / f"{cid}.npz"
        tf = args.target_dir / f"{cid}.npz"
        if r is None or not src.exists() or not zf.exists() or not tf.exists():
            skip.append((cid, "입력 없음"))
            continue
        prot = [e["protein"] for e in r["sequences"] if "protein" in e]
        lig = [e["ligand"] for e in r["sequences"] if "ligand" in e]
        if len(prot) != 2 or len(lig) != 1:
            skip.append((cid, "2+1 아님"))
            continue
        na, nb = len(prot[0]["sequence"]), len(prot[1]["sequence"])
        ids_ch = [prot[0]["id"], prot[1]["id"]]
        cl = lig[0]["id"]

        tg = np.load(tf)
        near, xyz = tg["lig_nearest"], tg["token_xyz"]
        base = tg["token_mask"] & tg["is_protein"] & np.isfinite(near)
        hit = np.where(base & (near < args.pocket_cut))[0]
        nA = int((hit < na).sum())
        nB = int(((hit >= na) & (hit < na + nb)).sum())
        if nA == 0 or nB == 0:
            skip.append((cid, "가교 아님"))
            continue

        # ---- 정본 정의: 접촉이 적은 쪽이 약한 쪽 -------------------------------
        weak_is_A = nA <= nB
        w_lo, w_hi = (0, na) if weak_is_A else (na, na + nb)
        s_lo, s_hi = (na, na + nb) if weak_is_A else (0, na)
        c_weak = ids_ch[0] if weak_is_A else ids_ch[1]
        c_strong = ids_ch[1] if weak_is_A else ids_ch[0]

        inW = np.zeros_like(base)
        inW[w_lo:w_hi] = True
        true_idx = np.where(base & inW & (near < args.pocket_cut))[0]
        if len(true_idx) < 3:
            skip.append((cid, "GT 포켓 3개 미만"))
            continue
        ranked = true_idx[np.argsort(near[true_idx])]        # 리간드에 가까운 순
        cen = xyz[true_idx][np.isfinite(xyz[true_idx]).all(1)].mean(0)
        d_cen = np.linalg.norm(np.nan_to_num(xyz, nan=1e9) - cen, axis=1)
        non_contact = base & inW & (near >= args.pocket_cut)
        pool_near = np.where(non_contact & (d_cen >= args.near_lo)
                             & (d_cen <= args.near_hi))[0]
        pool_far = np.where(non_contact & (d_cen >= args.far_lo)
                            & (d_cen <= args.far_hi))[0]
        if len(pool_near) < args.noise_n:
            skip.append((cid, "근접 잡음 풀 부족"))
            continue

        # ---- 강한 쪽 = 동결 head 자신의 예측 (EXP-16/18/19 와 동일) -------------
        z = load_z(zf)
        n = z.shape[0]
        if n < na + nb + 1:
            skip.append((cid, "z 너무 작음"))
            continue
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
        strong = sorted(int(i) + 1 for i in sel)   # sS 는 이미 사슬 내 인덱스
        if not strong:
            skip.append((cid, "강한 쪽 비어 있음"))
            continue

        # 🔴 전역 토큰 인덱스 -> 사슬 내 1-based
        def to_res(gidx) -> int:
            return int(gidx) - w_lo + 1

        body = src.read_text(encoding="utf-8").rstrip("\n")
        gen = np.random.default_rng(
            int(hashlib.sha1(f"{cid}|e20".encode()).hexdigest()[:16], 16))
        truth = set(int(x) for x in true_idx)
        for arm in arms:
            if arm == "gt_weak":
                weak = sorted(to_res(i) for i in true_idx)
            elif arm == "k1":
                weak = [to_res(ranked[0])]
            elif arm == "k2":
                weak = sorted(to_res(i) for i in ranked[:2])
            elif arm == "noise9":
                weak = sorted(to_res(i) for i in
                              gen.choice(pool_near, size=args.noise_n, replace=False))
            else:
                if len(pool_far) < args.noise_n:
                    continue          # 이 복합체는 far9 만 건너뛴다
                weak = sorted(to_res(i) for i in
                              gen.choice(pool_far, size=args.noise_n, replace=False))
            contacts = ", ".join([f"[{c_weak}, {i}]" for i in weak]
                                 + [f"[{c_strong}, {j}]" for j in strong])
            (args.out_dir / arm / f"{cid}.yaml").write_text(
                body + ("\nconstraints:\n  - pocket:\n      binder: %s\n"
                        "      contacts: [%s]\n      max_distance: %g\n"
                        % (cl, contacts, args.max_distance)), encoding="utf-8")
            n_true = sum(1 for w in weak if (w - 1 + w_lo) in truth)
            stat.append(dict(complex_id=cid, arm=arm, weak_chain=c_weak,
                             weak_is_A=bool(weak_is_A), n_weak=len(weak),
                             n_true=n_true, n_gt=len(true_idx), n_strong=len(strong),
                             precision=round(n_true / len(weak), 3),
                             recall=round(n_true / len(true_idx), 3)))

    (args.out_dir / "e20_stats.jsonl").write_text(
        "".join(json.dumps(s) + "\n" for s in stat), encoding="utf-8")
    import collections
    import statistics as st
    print("복합체 %d개 · yaml %d개"
          % (len({s["complex_id"] for s in stat}),
             sum(len(list((args.out_dir / a).glob("*.yaml"))) for a in arms)))
    print("약한 쪽:", collections.Counter(s["weak_chain"] for s in stat if s["arm"] == "k1"))
    print("%-9s %6s %7s %9s %10s" % ("arm", "나열", "참", "재현율", "정밀도"))
    for a in arms:
        g = [s for s in stat if s["arm"] == a]
        if not g:
            continue
        print("%-9s %6.1f %7.2f %9.3f %10.3f"
              % (a, st.mean(s["n_weak"] for s in g), st.mean(s["n_true"] for s in g),
                 st.mean(s["recall"] for s in g), st.mean(s["precision"] for s in g)))
    if skip:
        print("건너뜀 %d개:" % len(skip), collections.Counter(x[1] for x in skip))


if __name__ == "__main__":
    main()

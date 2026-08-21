#!/usr/bin/env python
"""EXP-25 · 중심 어긋남(offset)과 퍼짐(diameter)을 갈라내는 CROSS 설계 팔 생성.

왜 이 실험이 필요한가
  논문은 결과를 "나열된 잔기 중 가장 먼 것이 참 자리에서 얼마나 떨어져 있나"
  (= maxdist) 로 정렬한다. 그런데 사후 분석에서 이 숫자는
        maxdist  ~=  (집합 중심의 어긋남 offset) + (집합의 반지름 radius)
  에 r = 0.971 로 들어맞았다. 즉 maxdist 하나로는
        (가) 집합이 **엉뚱한 곳에 놓였다**            <- offset
        (나) 집합이 **넓게 퍼졌다**                    <- diameter
  를 구분할 수 없다. 둘은 상관은 있으나 공선은 아니다(r = 0.444).
  이 실험은 둘을 **설계로** 분리한다. 지름을 고정한 채 offset 을 걷고,
  offset 을 고정한 채 지름을 걷는 십자(CROSS) 설계다.

모든 칸에서 고정되는 것 (이것이 비교를 깨끗하게 만든다)
  · 나열 잔기 정확히 k = 9 개
  · 참 접촉 0 개 (나열된 모든 잔기가 lig_nearest >= 8.0 A)
  · 강한 쪽 = 동결 distogram head 자신의 예측 (build_bracket_general.py 와 동일 경로)
  · max_distance 6, YAML 형식 동일

변하는 것 — 전체 격자가 아니라 십자 (8 칸)
  offset 행 (지름 목표 ~15 A):  o06 o12 o20 o28   중심 어긋남 6/12/20/28 A
  지름  행 (offset 목표 ~6 A):  d08 d18 d28 d38   지름      8/18/28/38 A
  여기서
    offset   = 나열 9개의 중심 -> 참 포켓 중심 거리
    diameter = 나열 9개 사이의 최대 쌍거리
  (o06 과 d18 은 십자의 교차점 근처라 거의 겹친다. 일부러 남겨 둔 일관성 점검이다.)

정본 정의는 build_bracket_general.py 에서 그대로 가져온다
    약한 쪽 = lig_nearest < 8.0 A 접촉이 **더 적은** 사슬 (양쪽 모두 > 0 = 가교)
    참 자리 = 약한 쪽에서 lig_nearest < 8.0 A 인 잔기
    중심    = 그 잔기들의 token_xyz 평균
    좌표    = 캐시 npz 의 token_xyz (= CB, GLY 는 CA)
    강한 쪽 = 동결 head 예측 (noise9 와 같은 코드 경로)
    방출    = 원본 YAML 뒤에 pocket 제약 블록, max_distance 6

선택 알고리즘 (결정적; 복합체 id 해시로 RNG 를 씨딩한다)
  후보를 열거한 뒤 칸마다 목표에 가장 가까운 후보를 고른다.
  앵커 = (ㄱ) 비접촉 잔기 자신, (ㄴ) 참 중심에서 여러 방향·거리로 띄운 가상 점.
  앵커마다 반지름 사다리를 돌며
      · 앵커에서 가장 가까운 9개              -> 지름을 낮춘다
      · 반지름 r 공 안에서 farthest-point 9개 -> 지름을 올린다
      · 반지름 rho 껍질(annulus)에서 FPS 9개  -> 중심은 앵커에 두고 지름만 키운다
  를 만들고, 참 중심 기준 거리 띠에서 무작위 9개도 섞는다(noise9/far9 의 일반화).
  점수 = |offset - t_off| / 4 + |diameter - t_dia| / 6  (miss). 가장 작은 것을 채택.

🔴 목표가 달성됐다고 가정하지 않는다. 통계에는 **달성값**(achieved)과 miss 를 적고,
   miss 가 --max-miss 를 넘으면 그 칸은 그 복합체에서 **비운다**(YAML 미생성).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import statistics as st
from pathlib import Path

import numpy as np
import torch

MIN_DIST, MAX_DIST, NUM_BINS = 2.0, 22.0, 64

# (칸 이름, offset 목표 A, diameter 목표 A)
CELLS = [
    ("o06", 6.0, 15.0),
    ("o12", 12.0, 15.0),
    ("o20", 20.0, 15.0),
    ("o28", 28.0, 15.0),
    ("d08", 6.0, 8.0),
    ("d18", 6.0, 18.0),
    ("d28", 6.0, 28.0),
    ("d38", 6.0, 38.0),
]
OFF_SCALE, DIA_SCALE = 4.0, 6.0          # miss 정규화 상수

# 참 중심 기준 거리 띠 — noise9(8~20) / far9(25~40) 를 포함하는 일반화
BANDS = [(0.0, 12.0), (8.0, 20.0), (10.0, 25.0), (12.0, 30.0),
         (20.0, 35.0), (25.0, 40.0), (30.0, 55.0), (0.0, 80.0)]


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


def unit_dirs() -> np.ndarray:
    """성분이 {-1,0,1} 인 26 방향 (0 벡터 제외) 을 정규화해 쓴다. 고정·결정적."""
    v = np.array([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1)
                  for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)], dtype=np.float64)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def fps(sub: np.ndarray, DD: np.ndarray, k: int) -> np.ndarray:
    """sub(풀 지역 인덱스) 안에서 farthest-point sampling 으로 k 개. 시작점은 sub[0]."""
    Ds = DD[np.ix_(sub, sub)]
    sel = [0]
    dm = Ds[0].copy()
    dm[0] = -1.0
    for _ in range(k - 1):
        j = int(np.argmax(dm))                 # 동점이면 낮은 인덱스 = 결정적
        sel.append(j)
        dm = np.minimum(dm, Ds[j])
        dm[sel] = -1.0
    return sub[np.array(sel)]


def enumerate_candidates(X: np.ndarray, DD: np.ndarray, cen: np.ndarray,
                         d_cen: np.ndarray, gen, ladder, k: int,
                         max_anchor: int, sub_cap: int, n_rand: int) -> np.ndarray:
    """후보 집합들을 (N, k) 풀-지역 인덱스 배열로 돌려준다."""
    P = len(X)
    cands: set = set()

    # ---- 앵커 (ㄱ) 비접촉 잔기 자신 -------------------------------------------
    a_idx = np.arange(P)
    if P > max_anchor:
        a_idx = np.sort(gen.choice(P, size=max_anchor, replace=False))
    anchors = [X[a_idx]]
    # ---- 앵커 (ㄴ) 참 중심에서 띄운 가상 점 -----------------------------------
    dirs = unit_dirs()
    anchors.append(cen[None, :])
    for t in (4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0):
        anchors.append(cen[None, :] + t * dirs)
    A = np.vstack(anchors)

    for a in A:
        d = np.linalg.norm(X - a[None, :], axis=1)
        order = np.argsort(d, kind="stable")
        ds = d[order]
        cands.add(tuple(sorted(int(i) for i in order[:k])))       # 뭉침
        for r in ladder:
            m = int(np.searchsorted(ds, r, side="right"))
            if m < k:
                continue
            sub = order[:m]
            if len(sub) > sub_cap:                                 # 비용 상한
                sub = sub[:: max(1, len(sub) // sub_cap)]
                if len(sub) < k:
                    continue
            cands.add(tuple(sorted(int(i) for i in fps(sub, DD, k))))   # 퍼짐
        for rho in ladder:
            w = max(3.0, 0.35 * rho)
            lo = int(np.searchsorted(ds, rho - w, side="left"))
            hi = int(np.searchsorted(ds, rho + w, side="right"))
            if hi - lo < k:
                continue
            sub = order[lo:hi]
            if len(sub) > sub_cap:
                sub = sub[:: max(1, len(sub) // sub_cap)]
                if len(sub) < k:
                    continue
            cands.add(tuple(sorted(int(i) for i in fps(sub, DD, k))))   # 껍질 퍼짐
            cands.add(tuple(sorted(int(i) for i in sub[:k])))            # 껍질 뭉침

    # ---- 참 중심 기준 거리 띠에서 무작위 (noise9 / far9 의 일반화) -------------
    for lo, hi in BANDS:
        band = np.where((d_cen >= lo) & (d_cen <= hi))[0]
        if len(band) < k:
            continue
        for _ in range(n_rand):
            cands.add(tuple(sorted(int(i) for i in
                                   gen.choice(band, size=k, replace=False))))
        sub = band if len(band) <= sub_cap else band[:: max(1, len(band) // sub_cap)]
        if len(sub) >= k:
            cands.add(tuple(sorted(int(i) for i in fps(sub, DD, k))))
    return np.array(sorted(cands), dtype=np.int64)


def candidate_metrics(C: np.ndarray, X: np.ndarray, cen: np.ndarray):
    """후보마다 (offset, diameter, radius, maxdist) 를 한꺼번에 계산한다."""
    pts = X[C]                                     # (N, k, 3)
    ctr = pts.mean(1)                              # (N, 3)
    off = np.linalg.norm(ctr - cen[None, :], axis=1)
    dif = pts[:, :, None, :] - pts[:, None, :, :]
    dia = np.linalg.norm(dif, axis=-1).max((1, 2))
    rad = np.linalg.norm(pts - ctr[:, None, :], axis=-1).max(1)
    mxd = np.linalg.norm(pts - cen[None, None, :], axis=-1).max(1)
    return off, dia, rad, mxd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path,
                    default=Path("data/boltz_cache_input/cache_list_mgd_core.jsonl"))
    ap.add_argument("--ids", type=Path, default=Path("data/_e20_targets.txt"))
    ap.add_argument("--cache-dir", type=Path, default=Path("data/trunk_cache"))
    ap.add_argument("--target-dir", type=Path, default=Path("train_targets"))
    ap.add_argument("--ckpt", type=Path,
                    default=Path("/data/aiffel/mgd/boltz_cache/boltz2_conf.ckpt"))
    ap.add_argument("--yaml-src", type=Path, default=Path("data/yaml_mgdcore_off"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/grid/mgd50"))
    ap.add_argument("--cohort", default="mgd50", help="통계에 적히는 코호트 이름")
    ap.add_argument("--max-distance", type=float, default=6.0)
    ap.add_argument("--pocket-cut", type=float, default=8.0)
    ap.add_argument("--prob", type=float, default=0.5)
    ap.add_argument("--min-per-chain", type=int, default=3)
    ap.add_argument("--max-per-chain", type=int, default=45)
    ap.add_argument("--fallback-topk", type=int, default=8)
    ap.add_argument("--noise-n", type=int, default=9, help="나열 잔기 개수 k (고정)")
    ap.add_argument("--max-miss", type=float, default=2.0,
                    help="이 miss 를 넘으면 그 칸은 비운다")
    ap.add_argument("--max-anchor", type=int, default=300)
    ap.add_argument("--sub-cap", type=int, default=300)
    ap.add_argument("--n-rand", type=int, default=24)
    ap.add_argument("--ladder", default="4,6,8,10,12,14,16,18,20,22,24,26")
    args = ap.parse_args()

    k = args.noise_n
    ladder = [float(x) for x in args.ladder.split(",") if x.strip()]
    W, B, CEN = load_head(args.ckpt)
    rows = {r["complex_id"]: r for r in
            (json.loads(l) for l in args.rows.open(encoding="utf-8"))}
    ids = [l.strip() for l in args.ids.read_text().split() if l.strip()]

    cell_names = [c[0] for c in CELLS]
    for c in cell_names:
        (args.out_dir / c).mkdir(parents=True, exist_ok=True)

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
        fin = np.isfinite(xyz).all(1)
        cen = xyz[true_idx][fin[true_idx]].mean(0)
        if not np.isfinite(cen).all():
            skip.append((cid, "참 중심 계산 불가"))
            continue

        # ---- 후보 풀: 약한 쪽 · 비접촉 · 좌표 유한 -----------------------------
        pool_g = np.where(base & inW & (near >= args.pocket_cut) & fin)[0]
        if len(pool_g) < k:
            skip.append((cid, "비접촉 풀 부족"))
            continue
        X = xyz[pool_g].astype(np.float64)
        DD = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
        d_cen = np.linalg.norm(X - cen[None, :], axis=1)

        # ---- 강한 쪽 = 동결 head 자신의 예측 (EXP-16/18/19/20 과 동일) ---------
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

        gen = np.random.default_rng(
            int(hashlib.sha1(f"{cid}|grid".encode()).hexdigest()[:16], 16))
        C = enumerate_candidates(X, DD, cen, d_cen, gen, ladder, k,
                                 args.max_anchor, args.sub_cap, args.n_rand)
        if len(C) == 0:
            skip.append((cid, "후보 0개"))
            continue
        off, dia, rad, mxd = candidate_metrics(C, X, cen)

        body = src.read_text(encoding="utf-8").rstrip("\n")
        truth = set(int(x) for x in true_idx)
        for name, t_off, t_dia in CELLS:
            miss = np.abs(off - t_off) / OFF_SCALE + np.abs(dia - t_dia) / DIA_SCALE
            j = int(np.argmin(miss))
            picked_g = pool_g[C[j]]
            weak = sorted(to_res(i) for i in picked_g)
            n_true = sum(1 for w in weak if (w - 1 + w_lo) in truth)
            ok = bool(miss[j] <= args.max_miss)
            if n_true != 0:                      # 설계상 불가능. 나면 버그다.
                ok = False
            if ok:
                contacts = ", ".join([f"[{c_weak}, {i}]" for i in weak]
                                     + [f"[{c_strong}, {j2}]" for j2 in strong])
                (args.out_dir / name / f"{cid}.yaml").write_text(
                    body + ("\nconstraints:\n  - pocket:\n      binder: %s\n"
                            "      contacts: [%s]\n      max_distance: %g\n"
                            % (cl, contacts, args.max_distance)), encoding="utf-8")
            stat.append(dict(
                complex_id=cid, cohort=args.cohort, cell=name,
                weak_chain=c_weak, weak_is_A=bool(weak_is_A),
                t_offset=t_off, t_diameter=t_dia,
                offset=round(float(off[j]), 2), diameter=round(float(dia[j]), 2),
                radius=round(float(rad[j]), 2), maxdist=round(float(mxd[j]), 2),
                miss=round(float(miss[j]), 3), written=ok,
                n_listed=len(weak), n_true_in_list=n_true,
                n_gt=len(true_idx), n_strong=len(strong),
                n_pool=int(len(pool_g)), n_cand=int(len(C)),
                residues=weak))

    (args.out_dir / "grid_stats.jsonl").write_text(
        "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in stat),
        encoding="utf-8")

    # ---- 요약: 칸마다 채워진 복합체 수 · 달성 중앙값 · miss 중앙값 -------------
    summary = dict(cohort=args.cohort, n_ids=len(ids),
                   n_complexes=len({s["complex_id"] for s in stat}),
                   max_miss=args.max_miss, k=k, cells=[])
    print("\n[%s] 복합체 %d/%d · yaml %d개 (max-miss %.2f)"
          % (args.cohort, len({s["complex_id"] for s in stat}), len(ids),
             sum(len(list((args.out_dir / c).glob("*.yaml"))) for c in cell_names),
             args.max_miss))
    print("%-5s %8s %8s %6s %8s %8s %8s %8s"
          % ("cell", "t_off", "t_dia", "n", "off_med", "dia_med", "miss_med", "mxd_med"))
    for name, t_off, t_dia in CELLS:
        g = [s for s in stat if s["cell"] == name]
        gw = [s for s in g if s["written"]]
        row = dict(cell=name, t_offset=t_off, t_diameter=t_dia,
                   n_attempted=len(g), n_filled=len(gw))
        if g:
            row.update(
                offset_med=round(st.median(s["offset"] for s in gw or g), 2),
                diameter_med=round(st.median(s["diameter"] for s in gw or g), 2),
                maxdist_med=round(st.median(s["maxdist"] for s in gw or g), 2),
                miss_med=round(st.median(s["miss"] for s in gw or g), 3),
                miss_med_all=round(st.median(s["miss"] for s in g), 3),
                n_le_1=sum(1 for s in g if s["miss"] <= 1.0),
                n_le_15=sum(1 for s in g if s["miss"] <= 1.5),
                n_le_2=sum(1 for s in g if s["miss"] <= 2.0),
                n_le_3=sum(1 for s in g if s["miss"] <= 3.0),
                n_true_max=max(s["n_true_in_list"] for s in g))
            print("%-5s %8.1f %8.1f %6d %8.2f %8.2f %8.3f %8.2f"
                  % (name, t_off, t_dia, len(gw), row["offset_med"],
                     row["diameter_med"], row["miss_med"], row["maxdist_med"]))
        summary["cells"].append(row)
    summary["weak_chain"] = dict(collections.Counter(
        s["weak_chain"] for s in stat if s["cell"] == CELLS[0][0]))
    summary["skip"] = dict(collections.Counter(x[1] for x in skip))
    (args.out_dir / "grid_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if skip:
        print("건너뜀 %d개:" % len(skip), summary["skip"])


if __name__ == "__main__":
    main()

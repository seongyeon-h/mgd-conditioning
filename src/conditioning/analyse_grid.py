#!/usr/bin/env python
"""EXP-2B 분석 — docs/prereg_exp2b.md 에 고정된 규칙만 실행한다.

사전등록 요약
  H-A  지름 15 A 고정, 오프셋 6->28 A: o06 - o28 >= 0.15 이고 구간이 0 배제
  H-B  오프셋 6 A 고정, 지름 18->38 A: |d18 - d38| <= 0.10 이고 구간이 0 포함
  H-C  정합쌍 o12 대 d28 (|dMaxdist| <= 2 A 인 복합체만): d28 > o12 이고 구간이 0 배제
  H-D  복합체 고정효과 로지스틱, 표준화한 달성 오프셋·지름 (+ 통제 못한 mindist)
  주 층은 mgd50. 의사복제(한 등재 구조의 사슬 복제본)는 주 분석 전에 접는다.

성공은 PPI = DockQ >= 0.49. 구간은 전부 복합체 군집 부트스트랩 10,000 회.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

CELLS_O = ["o06", "o12", "o20", "o28"]
CELLS_D = ["d18", "d28", "d38"]
CELLS = CELLS_O + CELLS_D
SEEDS = ["17", "7", "8"]
PPI_CUT = 0.49
NBOOT = 10000
RNG = 20260821


def pdb_of(cid: str) -> str:
    """복합체 id 에서 등재 구조 식별자를 뽑는다 (의사복제 접기용)."""
    s = re.sub(r"^(MGBENCH|NEWPDB|MGD)_", "", cid)
    return s.split("_")[0].upper()


# ------------------------------------------------------------------ 자료 적재
def load_geometry(root: Path, cohorts):
    geo = {}
    for co in cohorts:
        p = root / "data" / "grid" / co / "grid_stats.jsonl"
        if not p.exists():
            continue
        for line in p.open(encoding="utf-8"):
            d = json.loads(line)
            if not d.get("written", True):
                continue
            geo[(co, d["cell"], d["complex_id"])] = d
    return geo


def load_outcomes(root: Path, cohorts):
    """(cohort, cell, complex) -> {seed: 0/1}"""
    out = defaultdict(dict)
    missing = []
    for co in cohorts:
        for sd in SEEDS:
            for c in CELLS:
                p = root / "data" / ("grid_score_%s_s%s_%s.jsonl" % (co, sd, c))
                if not p.exists():
                    missing.append(p.name); continue
                for line in p.open(encoding="utf-8"):
                    r = json.loads(line)
                    cid = r.get("complex_id")
                    if cid is None:
                        continue
                    out[(co, c, cid)][sd] = int(float(r.get("dockq", 0)) >= PPI_CUT)
    return out, missing


def add_mindist(root: Path, geo):
    """참 부위 중심에서 가장 가까운 나열 잔기까지의 거리. 통제하지 못한 세 번째 축."""
    cache = {}
    n_ok = 0
    for key, d in geo.items():
        res = d.get("residues")
        if not res:
            continue
        cid = d["complex_id"]
        if cid not in cache:
            p = root / "data" / "train_targets" / (cid + ".npz")
            cache[cid] = np.load(p) if p.exists() else None
        z = cache[cid]
        if z is None:
            continue
        try:
            xyz = z["token_xyz"]; near = z["lig_nearest"]
            mask = z["token_mask"] & z["is_protein"] & np.isfinite(near)
            idx = np.where(mask & (near < 8.0))[0]
            if len(idx) < 3:
                continue
            cen = xyz[idx][np.isfinite(xyz[idx]).all(1)].mean(0)
            # residues 는 (chain, resnum) 또는 전역 토큰 색인일 수 있다. 둘 다 받는다.
            gi = []
            for r in res:
                gi.append(int(r[1]) if isinstance(r, (list, tuple)) else int(r))
            w_lo = 0 if d.get("weak_is_A", True) else int(d.get("n_gt_offset", 0))
            pts = []
            for g in gi:
                t = g - 1 + w_lo
                if 0 <= t < len(xyz) and np.isfinite(xyz[t]).all():
                    pts.append(xyz[t])
            if len(pts) < 2:
                continue
            dd = np.linalg.norm(np.asarray(pts) - cen, axis=1)
            d["mindist"] = float(dd.min())
            n_ok += 1
        except Exception:                                        # noqa: BLE001
            continue
    return n_ok


# ------------------------------------------------------------------ 통계
def boot_rate(succ_by_complex, rng, nboot=NBOOT):
    """복합체 군집 부트스트랩으로 성공률 구간."""
    keys = list(succ_by_complex)
    if not keys:
        return None
    vals = np.array([np.mean(succ_by_complex[k]) for k in keys], float)
    idx = rng.integers(0, len(keys), size=(nboot, len(keys)))
    reps = vals[idx].mean(1)
    return dict(rate=float(vals.mean()), n=len(keys),
                lo=float(np.percentile(reps, 2.5)),
                hi=float(np.percentile(reps, 97.5)))


def boot_paired(a_by_complex, b_by_complex, rng, nboot=NBOOT):
    """같은 복합체를 한 번만 재표집하는 대응 부트스트랩. a - b."""
    keys = sorted(set(a_by_complex) & set(b_by_complex))
    if not keys:
        return None
    A = np.array([np.mean(a_by_complex[k]) for k in keys], float)
    B = np.array([np.mean(b_by_complex[k]) for k in keys], float)
    D = A - B
    idx = rng.integers(0, len(keys), size=(nboot, len(keys)))
    reps = D[idx].mean(1)
    obs = float(D.mean())
    return dict(diff=obs, n=len(keys),
                lo=float(np.percentile(reps, 2.5)),
                hi=float(np.percentile(reps, 97.5)),
                wrong_side=int((reps <= 0).sum() if obs > 0 else (reps >= 0).sum()),
                nboot=nboot)


def fe_logistic(X, y, groups, l2=1.0, iters=60):
    """복합체 고정효과 로지스틱 (능형). 계수와 정규근사 구간을 돌려준다."""
    gs = sorted(set(groups))
    gi = {g: i for i, g in enumerate(gs)}
    D = np.zeros((len(y), len(gs)))
    for r, g in enumerate(groups):
        D[r, gi[g]] = 1.0
    Z = np.hstack([X, D])
    w = np.zeros(Z.shape[1])
    P = np.eye(Z.shape[1]) * l2
    for _ in range(iters):
        eta = Z @ w
        mu = 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))
        W = np.clip(mu * (1 - mu), 1e-6, None)
        H = Z.T @ (Z * W[:, None]) + P
        g = Z.T @ (y - mu) - P @ w
        try:
            w = w + np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
    cov = np.linalg.pinv(H)
    se = np.sqrt(np.clip(np.diag(cov)[:X.shape[1]], 0, None))
    return w[:X.shape[1]], se


# ------------------------------------------------------------------ 본체
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/data/aiffel/run"))
    ap.add_argument("--out", type=Path, default=Path("/data/aiffel/run/data/grid_analysis.json"))
    ap.add_argument("--txt", type=Path, default=Path("/data/aiffel/run/data/grid_analysis.txt"))
    a = ap.parse_args()

    cohorts = ["mgd50", "bu20"]
    geo = load_geometry(a.root, cohorts)
    out, missing = load_outcomes(a.root, cohorts)
    n_mind = add_mindist(a.root, geo)

    rng = np.random.default_rng(RNG)
    R = dict(prereg="docs/prereg_exp2b.md", ppi_cut=PPI_CUT, nboot=NBOOT,
             seeds=SEEDS, cells=CELLS, missing_score_files=missing,
             mindist_computed=n_mind, cohorts={})
    lines = ["EXP-2B — 오프셋 × 지름 십자 설계",
             "=" * 92,
             "성공 = DockQ >= %.2f · 부트스트랩 %d회 · 씨드 %s" % (PPI_CUT, NBOOT, "/".join(SEEDS)),
             "주 층 mgd50(독립 단백질) · 보조 bu20(한 스캐폴드)", ""]
    if missing:
        lines.append("⚠️ 채점 파일 없음 %d개: %s ..." % (len(missing), ", ".join(missing[:4])))
        lines.append("")

    for co in cohorts:
        # (cell -> complex -> [seed outcomes])
        per = {c: defaultdict(list) for c in CELLS}
        dep = {c: defaultdict(list) for c in CELLS}      # 등재 구조 단위
        for (cc, cell, cid), sm in out.items():
            if cc != co or cell not in per:
                continue
            vals = [sm[s] for s in SEEDS if s in sm]
            if not vals:
                continue
            per[cell][cid].extend(vals)
            dep[cell][pdb_of(cid)].extend(vals)
        if not any(per[c] for c in CELLS):
            continue

        block = dict(cells={}, cells_by_deposition={})
        lines.append("[%s] 셀별 성공률" % co)
        lines.append("  %-5s %-7s %-22s %-22s %s" % ("셀", "n복합", "복합체 부트 95%", "등재구조 부트 95%", "달성 off/dia/max"))
        for c in CELLS:
            b = boot_rate(per[c], rng); bd = boot_rate(dep[c], rng)
            if b is None:
                continue
            g = [geo[(co, c, cid)] for cid in per[c] if (co, c, cid) in geo]
            mo = float(np.median([x["offset"] for x in g])) if g else float("nan")
            md = float(np.median([x["diameter"] for x in g])) if g else float("nan")
            mm = float(np.median([x["maxdist"] for x in g])) if g else float("nan")
            block["cells"][c] = dict(b, med_offset=mo, med_diameter=md, med_maxdist=mm)
            block["cells_by_deposition"][c] = bd
            lines.append("  %-5s %-7d %-22s %-22s %.1f / %.1f / %.1f"
                         % (c, b["n"], "%.3f [%.3f, %.3f]" % (b["rate"], b["lo"], b["hi"]),
                            "%.3f [%.3f, %.3f]" % (bd["rate"], bd["lo"], bd["hi"]), mo, md, mm))
        lines.append("")

        # ---- H-A / H-B
        for tag, hi_c, lo_c, rule in (("H-A", "o06", "o28", ">= 0.15, 구간 0 배제"),
                                      ("H-B", "d18", "d38", "<= 0.10, 구간 0 포함")):
            pr = boot_paired(per[hi_c], per[lo_c], rng)
            prd = boot_paired(dep[hi_c], dep[lo_c], rng)
            if pr is None:
                continue
            block[tag] = dict(pair=[hi_c, lo_c], complex=pr, deposition=prd, rule=rule)
            lines.append("  %s  %s - %s = %+.3f [%+.3f, %+.3f]  (n=%d, 반대쪽 %d/%d) | 등재 %+.3f [%+.3f, %+.3f]"
                         % (tag, hi_c, lo_c, pr["diff"], pr["lo"], pr["hi"], pr["n"],
                            pr["wrong_side"], pr["nboot"], prd["diff"], prd["lo"], prd["hi"]))

        # ---- H-C 정합쌍
        matched = {}
        for cid in set(per["o12"]) & set(per["d28"]):
            g1, g2 = geo.get((co, "o12", cid)), geo.get((co, "d28", cid))
            if g1 and g2 and abs(g1["maxdist"] - g2["maxdist"]) <= 2.0:
                matched[cid] = True
        aa = {k: v for k, v in per["d28"].items() if k in matched}
        bb = {k: v for k, v in per["o12"].items() if k in matched}
        hc = boot_paired(aa, bb, rng)
        ad = defaultdict(list); bd2 = defaultdict(list)
        for k in matched:
            ad[pdb_of(k)].extend(per["d28"][k]); bd2[pdb_of(k)].extend(per["o12"][k])
        hcd = boot_paired(ad, bd2, rng)
        if hc:
            block["H-C"] = dict(pair=["d28", "o12"], matched_n=len(matched),
                                complex=hc, deposition=hcd)
            lines.append("  H-C  d28 - o12 (정합 %d개) = %+.3f [%+.3f, %+.3f]  반대쪽 %d/%d | 등재 %+.3f [%+.3f, %+.3f] (n=%d)"
                         % (len(matched), hc["diff"], hc["lo"], hc["hi"],
                            hc["wrong_side"], hc["nboot"],
                            hcd["diff"], hcd["lo"], hcd["hi"], hcd["n"]))

        # ---- H-D 고정효과 로지스틱
        rows = []
        for c in CELLS:
            for cid, vals in per[c].items():
                g = geo.get((co, c, cid))
                if not g:
                    continue
                for v in vals:
                    rows.append((g["offset"], g["diameter"], g.get("mindist", np.nan), v, cid))
        if rows:
            arr = np.array([(r[0], r[1], r[2]) for r in rows], float)
            y = np.array([r[3] for r in rows], float)
            grp = [r[4] for r in rows]
            keep = [g for g in set(grp) if 0 < np.mean(y[[i for i, x in enumerate(grp) if x == g]]) < 1]
            sel = [i for i, g in enumerate(grp) if g in keep]
            block["H-D"] = dict(n_points=len(rows), n_var_complexes=len(keep))
            if len(sel) > 20 and len(keep) >= 3:
                Xr = arr[sel]; yr = y[sel]; gr = [grp[i] for i in sel]
                use_m = np.isfinite(Xr[:, 2]).all()
                cols = [0, 1] + ([2] if use_m else [])
                names = ["offset", "diameter"] + (["mindist"] if use_m else [])
                X = Xr[:, cols]
                sd_ = X.std(0); sd_[sd_ == 0] = 1.0
                Xs = (X - X.mean(0)) / sd_
                bcoef, se = fe_logistic(Xs, yr, gr)
                lines.append("  H-D  복합체 고정효과 로지스틱 (표준화, 변동 복합체 %d, 점 %d)" % (len(keep), len(sel)))
                for nm, bv, sv, s1 in zip(names, bcoef, se, sd_):
                    ci = (bv - 1.96 * sv, bv + 1.96 * sv)
                    block["H-D"][nm] = dict(beta=float(bv), lo=float(ci[0]), hi=float(ci[1]),
                                            per_angstrom=float(bv / s1))
                    lines.append("        %-9s beta %+.3f [%+.3f, %+.3f]  (Å당 %+.4f)"
                                 % (nm, bv, ci[0], ci[1], bv / s1))
            else:
                lines.append("  H-D  변동 복합체가 부족해 적합하지 않음 (%d)" % len(keep))
        lines.append("")
        R["cohorts"][co] = block

    a.out.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    a.txt.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("->", a.out)


if __name__ == "__main__":
    main()

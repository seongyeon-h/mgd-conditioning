#!/usr/bin/env python
"""제약 잔기 집합의 **중심 오프셋**과 **집합 지름**을 분리한다 (사후 분석).

왜
  논문의 영역 법칙은 "나열된 잔기 중 참 부위에서 **가장 먼** 것의 거리"라는 단일 축으로
  결과를 정렬한다. 그 축은 서로 다른 두 가지를 뭉뚱그린다.
    (i)  중심 오프셋 offset  — 나열 집합의 *중심*이 참 부위에서 얼마나 벗어났는가
    (ii) 집합 지름   diameter — 나열 집합이 얼마나 *퍼져* 있는가
  20 A 라는 같은 maxdist 가 "15 A 에 뭉쳐 있음"으로도 "5 A 에 흩뿌려짐"으로도 나온다.
  기전 서술(40 A 떨어진 잔기들에 대한 연언적 근접 요구는 기하학적으로 만족 불가)은
  지름 이야기이고, wrong-face 결과는 오프셋 이야기다. 12 A 국소성 필터는 지름만 줄인다.

무엇을
  이미 돌린 팔들의 YAML 을 읽어 (복합체, 팔) 마다 offset/diameter/maxdist 를 재고,
  이미 아는 PPI 결과와 붙인다. 새 추론은 하지 않는다.

좌표계
  🔴 CIF 를 다시 파싱하지 않는다. 팔의 잔기 번호는 **YAML 서열의 1-based 사슬 내 인덱스**로
  쓰였고, 그 인덱스 공간의 정본 좌표는 `train_targets/<cid>.npz` 의 `token_xyz`
  (CB, GLY 는 CA — `random_null.py` 독스트링의 규약과 동일)이다. 같은 파일의
  `lig_nearest` 로 참 부위를 정의한다(< 8 A). CIF 로 우회하면 서열-잔기번호 정렬을
  다시 추정해야 하고 그것이 이 프로젝트에서 이미 두 번 버그를 냈다.

약한 쪽 판정 (정본)
  리간드 접촉(lig_nearest < 8 A)이 **더 적은** 사슬, 단 양쪽 모두 > 0.

결과 판정 (정본)
  PPI = DockQ >= 0.49, 2 샘플을 protein_iptm 으로 고른 뒤.
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import statistics as st
from pathlib import Path

import numpy as np

ROOT = Path(r"C:/Users/Hwang/Desktop/황성연/aigen")
STAGE = ROOT / "data" / "geo_stage"
TGT = STAGE / "train_targets"
PPI_T = 0.49
POCKET_CUT = 8.0

CONTACT_RE = re.compile(r"\[\s*([A-Za-z0-9]+)\s*,\s*(\d+)\s*\]")


# --------------------------------------------------------------- 입력 행 적재
def load_rows() -> dict:
    rows = {}
    for f in [STAGE / "_mg88.jsonl",
              STAGE / "boltz_cache_input" / "cache_list_mgd_core.jsonl",
              STAGE / "boltz_cache_input" / "cache_list.jsonl"]:
        if not f.exists():
            continue
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            rows.setdefault(r["complex_id"], r)
    return rows


def chain_layout(row):
    """-> (idsA, idsB, na, nb) 또는 None"""
    prot = [e["protein"] for e in row["sequences"] if "protein" in e]
    lig = [e["ligand"] for e in row["sequences"] if "ligand" in e]
    if len(prot) != 2 or len(lig) != 1:
        return None
    return (prot[0]["id"], prot[1]["id"],
            len(prot[0]["sequence"]), len(prot[1]["sequence"]))


# ------------------------------------------------------------ 복합체 기하 준비
class Geo:
    """한 복합체의 약한 쪽 좌표계와 참 부위."""

    def __init__(self, cid, row):
        self.cid = cid
        self.ok = False
        lay = chain_layout(row)
        f = TGT / (cid + ".npz")
        if lay is None or not f.exists():
            self.why = "행/타깃 없음"
            return
        idA, idB, na, nb = lay
        d = np.load(f)
        near, xyz = d["lig_nearest"], d["token_xyz"]
        base = d["token_mask"] & d["is_protein"] & np.isfinite(near)
        if len(base) < na + nb:
            self.why = "토큰 수 부족"
            return
        hit = np.where(base & (near < POCKET_CUT))[0]
        nA = int((hit < na).sum())
        nB = int(((hit >= na) & (hit < na + nb)).sum())
        if nA == 0 or nB == 0:
            self.why = "가교 아님"
            return
        weak_is_A = nA <= nB
        self.weak_is_A = weak_is_A
        self.w_lo, self.w_hi = (0, na) if weak_is_A else (na, na + nb)
        self.weak_id = idA if weak_is_A else idB
        self.strong_id = idB if weak_is_A else idA
        self.n_weak_chain = na if weak_is_A else nb
        inW = np.zeros_like(base)
        inW[self.w_lo:self.w_hi] = True
        true_idx = np.where(base & inW & (near < POCKET_CUT))[0]
        if len(true_idx) < 3:
            self.why = "참 포켓 3개 미만"
            return
        fin = np.isfinite(xyz[true_idx]).all(1)
        if fin.sum() < 3:
            self.why = "참 포켓 좌표 없음"
            return
        self.true_idx = set(int(i) for i in true_idx)
        self.true_cen = xyz[true_idx][fin].mean(0)
        self.site_radius = float(np.linalg.norm(
            xyz[true_idx][fin] - self.true_cen, axis=1).max())
        self.n_true_site = int(len(true_idx))
        self.xyz = xyz
        self.base = base
        self.ok = True
        self.why = ""

    def measure(self, res_nums):
        """사슬 내 1-based 잔기 번호 리스트 -> 기하 요약."""
        g, dropped = [], 0
        for r in res_nums:
            gi = self.w_lo + int(r) - 1
            if not (self.w_lo <= gi < self.w_hi):
                dropped += 1
                continue
            if not np.isfinite(self.xyz[gi]).all():
                dropped += 1
                continue
            g.append(gi)
        if not g:
            return None
        P = self.xyz[g]
        cen = P.mean(0)
        offset = float(np.linalg.norm(cen - self.true_cen))
        dmat = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
        diameter = float(dmat.max()) if len(g) > 1 else 0.0
        dcen = np.linalg.norm(P - self.true_cen, axis=1)
        maxdist = float(dcen.max())
        mindist = float(dcen.min())
        ntrue = sum(1 for i in g if i in self.true_idx)
        # 반지름 = 자기 중심으로부터의 최대 거리 (지름의 절반 대체 지표)
        radius = float(np.linalg.norm(P - cen, axis=1).max())
        return dict(n_listed=len(g), n_dropped=dropped,
                    offset=round(offset, 3), diameter=round(diameter, 3),
                    maxdist=round(maxdist, 3), mindist=round(mindist, 3),
                    radius=round(radius, 3),
                    n_true_in_list=ntrue,
                    precision=round(ntrue / len(g), 4))


# ------------------------------------------------------------------ YAML 파싱
def parse_yaml_contacts(path: Path):
    txt = path.read_text(encoding="utf-8")
    i = txt.rfind("contacts:")
    if i < 0:
        return None
    seg = txt[i:]
    j = seg.find("]\n")
    seg = seg[:seg.find("max_distance")] if "max_distance" in seg else seg
    out = []
    for m in CONTACT_RE.finditer(seg):
        out.append((m.group(1), int(m.group(2))))
    return out


# ------------------------------------------------------------------ 결과 적재
def read_scores(flat: Path, arm: str, samples=2):
    per = {}
    for i in range(samples):
        p = flat / f"_score_{arm}_m{i}.jsonl"
        if p.exists():
            per[i] = {r["complex_id"]: r for r in
                      (json.loads(l) for l in p.open(encoding="utf-8"))}
    return per


def read_conf_local(flat: Path, arm: str):
    out = {}
    for f in glob.glob(str(flat / arm / "*" / "confidence_*_model_*.json")):
        b = os.path.basename(f)
        try:
            cid = b.split("confidence_")[1].rsplit("_model_", 1)[0]
            m = int(b.rsplit("_model_", 1)[1].split(".")[0])
            v = json.load(open(f))["protein_iptm"]
        except Exception:
            continue
        out.setdefault(cid, {})[m] = v
    return out


def load_conf_tsv(p: Path):
    out = {}
    if not p.exists():
        return out
    for line in p.open(encoding="utf-8"):
        fl, arm, cid, m, v = line.rstrip("\n").split("\t")
        out.setdefault((fl, arm), {}).setdefault(cid, {})[int(m)] = float(v)
    return out


def per_complex_ppi(per, conf):
    """-> {cid: (ppi01, dockq, sample_used)}"""
    ids = sorted(set().union(*[set(v) for v in per.values()])) if per else []
    res = {}
    for cid in ids:
        cand = [(i, per[i][cid]) for i in per if cid in per[i]]
        if not cand:
            continue
        k, best = max(cand, key=lambda t: conf.get(cid, {}).get(t[0], -1))
        res[cid] = (int(best["dockq"] >= PPI_T), float(best["dockq"]), k)
    return res


# ----------------------------------------------------------------- 통계 도구
def pearson(x, y):
    n = len(x)
    if n < 3:
        return None
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    if sx == 0 or sy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    return pearson(rank(x), rank(y))


def logistic_fit(X, y, l2=1e-3, iters=300):
    """뉴턴법 로지스틱 회귀. X 는 절편 포함 열, -> (beta, cov)"""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, p = X.shape
    b = np.zeros(p)
    for _ in range(iters):
        eta = X @ b
        mu = 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))
        W = np.clip(mu * (1 - mu), 1e-8, None)
        g = X.T @ (y - mu) - l2 * b
        H = X.T @ (X * W[:, None]) + l2 * np.eye(p)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return None, None
        b = b + step
        if np.max(np.abs(step)) < 1e-9:
            break
    eta = X @ b
    mu = 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))
    W = np.clip(mu * (1 - mu), 1e-8, None)
    H = X.T @ (X * W[:, None]) + l2 * np.eye(p)
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov = None
    return b, cov


def auc(scores, labels):
    """상위 = 양성이 되도록 점수를 준다. -> AUC 또는 None (Mann-Whitney, 동점 보정)."""
    s = np.asarray(scores, float)
    l = np.asarray(labels, int)
    npos, nneg = int((l == 1).sum()), int((l == 0).sum())
    if npos == 0 or nneg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    r = np.empty(len(s), float)
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((r[l == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def boot_auc(scores, labels, n=2000, seed=0):
    a = auc(scores, labels)
    if a is None:
        return None, None, None
    rng = np.random.default_rng(seed)
    s = np.asarray(scores, float)
    l = np.asarray(labels, int)
    m = len(s)
    vals = []
    for _ in range(n):
        k = rng.integers(0, m, size=m)
        v = auc(s[k], l[k])
        if v is not None:
            vals.append(v)
    if len(vals) < 50:
        return a, None, None
    return a, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# --------------------------------------------------------------------- 팔 정의
# (arm_key, yaml_dir(glob 허용), flat_dir, flat_arm_name, conf_source, seed, family)
def arm_specs():
    S = STAGE
    L = ROOT / "data"
    A = []
    # EXP-16b · 8BU* 괄호치기 (seed 17)
    for a in ["k1", "k2", "noise9"]:
        A.append(dict(arm=a, family="e16b", seed=17,
                      yaml=[S / "e16b" / a], flat=L / "e16b_flat",
                      flat_arm=a, conf="local"))
    # EXP-16 · 형태 스윕 (seed 17)
    for a in ["dense6_p0.4", "dense6_p0.6", "dense6_p0.8", "dense6_p1.0",
              "dense12_p0.4", "dense12_p0.6", "dense12_p0.8", "dense12_p1.0",
              "sparse6_p0.4", "sparse6_p0.6", "sparse6_p0.8", "sparse6_p1.0"]:
        A.append(dict(arm=a, family="e16", seed=17,
                      yaml=[S / "e16" / a], flat=L / "e16_flat",
                      flat_arm=a, conf="local"))
    # EXP-20 · MGD 코어 (seeds 7/8/17)
    for seed, fl in [(17, "e20arm_s17_flat"), (7, "e20arm_s7_flat"),
                     (8, "e20arm_s8_flat")]:
        for a in ["gt_weak", "k1", "k2", "noise9", "far9"]:
            A.append(dict(arm=a, family="e20", seed=seed,
                          yaml=[S / "e20" / a], flat=S / fl,
                          flat_arm=a, conf=("tsv", fl)))
    # EXP-18/19 · 검색·예측기·국소성 (seeds 7/8/17)
    y18 = {"retr_top3": [S / "e18s" / "retr_top3"],
           "retr_flat": [S / "e18s" / "retr_flat"],
           "retr_top5": [S / "e18s" / "retr_top5"],
           "pred_top3": [S / "e18s" / "pred_top3"],
           "pred_top9": [S / "e18p2" / "pred_top9"],
           "pred_top15": [S / "e18p2" / "pred_top15"],
           "loc9": [S / "e18l" / "loc9"],
           "loc15": [S / "e18l" / "loc15"],
           "gtA_predB": sorted((S / "ho_sh_gtA_predB").glob("*"))}
    for seed, fl in [(7, "e19_s7_flat"), (8, "e19_s8_flat")]:
        for a in ["retr_top3", "retr_flat", "pred_top3", "pred_top9",
                  "loc9", "gtA_predB"]:
            A.append(dict(arm=a, family="e19", seed=seed, yaml=y18[a],
                          flat=S / fl, flat_arm=a, conf=("tsv", fl)))
    for fl, arms in [("v17_e18l_flat", ["loc9", "loc15"]),
                     ("v17_e18p2_flat", ["pred_top9", "pred_top15"]),
                     ("v17_e18s_flat", ["retr_top3", "retr_top5",
                                        "retr_flat", "pred_top3"])]:
        for a in arms:
            A.append(dict(arm=a, family="e19", seed=17, yaml=y18[a],
                          flat=S / fl, flat_arm=a, conf=("tsv", fl)))
    return A


GEOM_ONLY = [
    dict(arm="locp9", family="e18lp", yaml=[STAGE / "e18lp" / "locp9"]),
    dict(arm="locp15", family="e18lp", yaml=[STAGE / "e18lp" / "locp15"]),
    dict(arm="ppsc_on", family="ppsc", yaml=[STAGE / "ppsc_on_yaml"]),
    dict(arm="valpatch", family="valpatch", yaml=[STAGE / "valpatch_yaml"]),
]


# --------------------------------------------------------------------- 본체
def main():
    rows = load_rows()
    conf_tsv = load_conf_tsv(STAGE / "conf_iptm.tsv")

    geos, geo_fail = {}, {}
    def geo(cid):
        if cid not in geos and cid not in geo_fail:
            r = rows.get(cid)
            if r is None:
                geo_fail[cid] = "행 없음"
            else:
                g = Geo(cid, r)
                if g.ok:
                    geos[cid] = g
                else:
                    geo_fail[cid] = g.why
        return geos.get(cid)

    points, notes = [], []

    def collect(spec, with_outcome=True):
        got = []
        for d in spec["yaml"]:
            if not Path(d).is_dir():
                continue
            for p in sorted(Path(d).glob("*.yaml")):
                cid = p.stem
                # e19 스테이징 접두사 제거 (arm__cid.yaml)
                if "__" in cid:
                    cid = cid.split("__", 1)[1]
                got.append((cid, p))
        return got

    for spec in arm_specs():
        files = collect(spec)
        if not files:
            notes.append(f"yaml 없음: {spec['family']}/{spec['arm']}@s{spec['seed']}")
            continue
        flat = Path(spec["flat"])
        per = read_scores(flat, spec["flat_arm"])
        if spec["conf"] == "local":
            cf = read_conf_local(flat, spec["flat_arm"])
        else:
            cf = conf_tsv.get((spec["conf"][1], spec["flat_arm"]), {})
        outc = per_complex_ppi(per, cf) if per else {}
        if not per:
            notes.append(f"점수 없음: {spec['family']}/{spec['arm']}@s{spec['seed']}")
        for cid, p in files:
            g = geo(cid)
            if g is None:
                continue
            contacts = parse_yaml_contacts(p)
            if not contacts:
                continue
            listed = [n for c, n in contacts if c == g.weak_id]
            n_strong = sum(1 for c, n in contacts if c == g.strong_id)
            if not listed:
                continue
            m = g.measure(listed)
            if m is None:
                continue
            o = outc.get(cid)
            points.append(dict(
                complex_id=cid, family=spec["family"], arm=spec["arm"],
                seed=spec["seed"], weak_chain=g.weak_id,
                n_weak_chain=g.n_weak_chain, n_true_site=g.n_true_site,
                site_radius=round(g.site_radius, 3), n_strong_listed=n_strong,
                ppi=(None if o is None else o[0]),
                dockq=(None if o is None else round(o[1], 4)),
                **m))

    geom_rows = []
    for spec in GEOM_ONLY:
        for d in spec["yaml"]:
            if not Path(d).is_dir():
                continue
            for p in sorted(Path(d).glob("*.yaml")):
                cid = p.stem.split("__", 1)[-1]
                g = geo(cid)
                if g is None:
                    continue
                contacts = parse_yaml_contacts(p)
                if not contacts:
                    continue
                listed = [n for c, n in contacts if c == g.weak_id]
                if not listed:
                    continue
                m = g.measure(listed)
                if m is None:
                    continue
                geom_rows.append(dict(complex_id=cid, family=spec["family"],
                                      arm=spec["arm"], **m))

    # ------------------------------------------------- 무결성 검사 (매핑 검증)
    checks = {}
    def sub(f, a, seed=None):
        return [p for p in points if p["family"] == f and p["arm"] == a
                and (seed is None or p["seed"] == seed)]
    for label, f, a in [("e20/gt_weak", "e20", "gt_weak"),
                        ("e16b/k1", "e16b", "k1"),
                        ("e16b/k2", "e16b", "k2"),
                        ("e16b/noise9", "e16b", "noise9"),
                        ("e20/noise9", "e20", "noise9"),
                        ("e20/far9", "e20", "far9"),
                        ("e19/gtA_predB", "e19", "gtA_predB"),
                        ("e16/dense6_p1.0", "e16", "dense6_p1.0")]:
        s = sub(f, a, seed=(17 if f in ("e16", "e16b") else None))
        if not s:
            continue
        checks[label] = dict(
            n=len(s),
            precision_median=round(st.median(p["precision"] for p in s), 3),
            precision_min=round(min(p["precision"] for p in s), 3),
            maxdist_median=round(st.median(p["maxdist"] for p in s), 2),
            mindist_median=round(st.median(p["mindist"] for p in s), 2))

    # -------------------------------------------------------- 1. 팔 요약 표
    def agg(ps):
        with_o = [p for p in ps if p["ppi"] is not None]
        return dict(
            n_points=len(ps), n_scored=len(with_o),
            n_complexes=len({p["complex_id"] for p in ps}),
            offset_median=round(st.median(p["offset"] for p in ps), 2),
            offset_iqr=[round(np.percentile([p["offset"] for p in ps], 25), 2),
                        round(np.percentile([p["offset"] for p in ps], 75), 2)],
            diameter_median=round(st.median(p["diameter"] for p in ps), 2),
            diameter_iqr=[round(np.percentile([p["diameter"] for p in ps], 25), 2),
                          round(np.percentile([p["diameter"] for p in ps], 75), 2)],
            maxdist_median=round(st.median(p["maxdist"] for p in ps), 2),
            n_listed_median=round(st.median(p["n_listed"] for p in ps), 1),
            precision_median=round(st.median(p["precision"] for p in ps), 3),
            ppi=(sum(p["ppi"] for p in with_o) if with_o else None),
            ppi_rate=(round(sum(p["ppi"] for p in with_o) / len(with_o), 3)
                      if with_o else None))

    arm_table = []
    keys = sorted({(p["family"], p["arm"]) for p in points})
    for f, a in keys:
        ps = [p for p in points if p["family"] == f and p["arm"] == a]
        row = dict(family=f, arm=a, seeds=sorted({p["seed"] for p in ps}))
        row.update(agg(ps))
        arm_table.append(row)
    arm_table.sort(key=lambda r: (r["family"], r["offset_median"]))

    # per (family, arm, seed) 도 남긴다
    arm_seed_table = []
    for f, a, s in sorted({(p["family"], p["arm"], p["seed"]) for p in points}):
        ps = [p for p in points if p["family"] == f and p["arm"] == a
              and p["seed"] == s]
        row = dict(family=f, arm=a, seed=s)
        row.update(agg(ps))
        arm_seed_table.append(row)

    # ---------------------------------------- 2. 교란 여부: offset vs diameter
    scored = [p for p in points if p["ppi"] is not None]
    # 씨드 중복 제거한 '기하 점' (기하는 씨드와 무관하다)
    uniq = {}
    for p in points:
        uniq[(p["family"], p["arm"], p["complex_id"])] = p
    U = list(uniq.values())
    off = [p["offset"] for p in U]
    dia = [p["diameter"] for p in U]
    mx = [p["maxdist"] for p in U]
    confound = dict(
        n_unique_points=len(U),
        pearson_offset_diameter=round(pearson(off, dia), 4),
        spearman_offset_diameter=round(spearman(off, dia), 4),
        pearson_offset_maxdist=round(pearson(off, mx), 4),
        pearson_diameter_maxdist=round(pearson(dia, mx), 4),
        spearman_offset_maxdist=round(spearman(off, mx), 4),
        spearman_diameter_maxdist=round(spearman(dia, mx), 4),
    )
    # 팔 중앙값 수준의 상관 (설계 축을 보는 관점)
    ao = [r["offset_median"] for r in arm_table]
    ad = [r["diameter_median"] for r in arm_table]
    confound["arm_level_n"] = len(arm_table)
    confound["arm_level_pearson_offset_diameter"] = round(pearson(ao, ad), 4)
    confound["arm_level_spearman_offset_diameter"] = round(spearman(ao, ad), 4)

    # 격자 점유: offset/diameter 2x2 (중앙값 분할)
    mo, md = st.median(off), st.median(dia)
    cells = {"lo_off_lo_dia": 0, "lo_off_hi_dia": 0,
             "hi_off_lo_dia": 0, "hi_off_hi_dia": 0}
    for p in U:
        k = ("hi" if p["offset"] > mo else "lo") + "_off_" + \
            ("hi" if p["diameter"] > md else "lo") + "_dia"
        cells[k] += 1
    confound["median_split"] = dict(offset_median=round(mo, 2),
                                    diameter_median=round(md, 2), cells=cells)

    # ------------------------------------- 3. 어떤 축이 결과를 더 잘 정렬하나
    def zs(v):
        m, s = float(np.mean(v)), float(np.std(v))
        return [(x - m) / (s if s > 0 else 1.0) for x in v], m, (s if s > 0 else 1.0)

    y = [p["ppi"] for p in scored]
    o = [p["offset"] for p in scored]
    d = [p["diameter"] for p in scored]
    x = [p["maxdist"] for p in scored]
    oz, om, osd = zs(o)
    dz, dm, dsd = zs(d)
    xz, xm, xsd = zs(x)

    models = {}
    def fit(name, cols, colnames):
        X = np.column_stack([np.ones(len(y))] + cols)
        b, cov = logistic_fit(X, y)
        if b is None:
            return
        se = np.sqrt(np.diag(cov)) if cov is not None else [None] * len(b)
        eta = X @ b
        mu = 1 / (1 + np.exp(-np.clip(eta, -30, 30)))
        ll = float(np.sum(np.asarray(y) * np.log(np.clip(mu, 1e-9, 1)) +
                          (1 - np.asarray(y)) * np.log(np.clip(1 - mu, 1e-9, 1))))
        models[name] = dict(
            n=len(y), loglik=round(ll, 3),
            coef={cn: dict(beta=round(float(bb), 4),
                           se=(None if se[i] is None else round(float(se[i]), 4)),
                           ci95=(None if se[i] is None else
                                 [round(float(bb - 1.96 * se[i]), 4),
                                  round(float(bb + 1.96 * se[i]), 4)]))
                  for i, (cn, bb) in enumerate(zip(["intercept"] + colnames, b))})

    fit("offset_only", [np.asarray(oz)], ["offset_z"])
    fit("diameter_only", [np.asarray(dz)], ["diameter_z"])
    fit("maxdist_only", [np.asarray(xz)], ["maxdist_z"])
    fit("offset_plus_diameter", [np.asarray(oz), np.asarray(dz)],
        ["offset_z", "diameter_z"])
    models["_z_scales"] = dict(offset_mean=round(om, 3), offset_sd=round(osd, 3),
                               diameter_mean=round(dm, 3), diameter_sd=round(dsd, 3),
                               maxdist_mean=round(xm, 3), maxdist_sd=round(xsd, 3))

    # AUC (부호: 작을수록 성공이므로 음수를 점수로)
    aucs = {}
    for nm, v in [("offset", o), ("diameter", d), ("maxdist", x)]:
        a, lo, hi = boot_auc([-t for t in v], y, n=2000, seed=1)
        aucs[nm] = dict(auc=(None if a is None else round(a, 4)),
                        ci95=(None if lo is None else [round(lo, 4), round(hi, 4)]))

    # 층화: 한 축을 좁게 고정하고 다른 축을 본다
    strata = {}
    for nm, fix, other in [("offset_fixed_low", "offset", "diameter"),
                           ("diameter_fixed_low", "diameter", "offset")]:
        vals = [p[fix] for p in scored]
        q1 = float(np.percentile(vals, 33))
        band = [p for p in scored if p[fix] <= q1]
        if len(band) >= 20:
            ov = [p[other] for p in band]
            yy = [p["ppi"] for p in band]
            med = float(np.median(ov))
            loB = [p for p in band if p[other] <= med]
            hiB = [p for p in band if p[other] > med]
            strata[nm] = dict(
                fixed=fix, fixed_max=round(q1, 2), n=len(band),
                varying=other, split=round(med, 2),
                low_n=len(loB), low_ppi=sum(p["ppi"] for p in loB),
                low_rate=round(sum(p["ppi"] for p in loB) / max(1, len(loB)), 3),
                high_n=len(hiB), high_ppi=sum(p["ppi"] for p in hiB),
                high_rate=round(sum(p["ppi"] for p in hiB) / max(1, len(hiB)), 3),
                auc_within_band=(lambda t: None if t is None else round(t, 4))(
                    auc([-p[other] for p in band], yy)))
            strata[nm]["fixed_median_in_band"] = round(
                float(np.median([p[fix] for p in band])), 2)

    # 2x2 결과 격자
    grid = {}
    for k in cells:
        pass
    for p in scored:
        k = ("hi" if p["offset"] > mo else "lo") + "_off_" + \
            ("hi" if p["diameter"] > md else "lo") + "_dia"
        g0 = grid.setdefault(k, dict(n=0, ppi=0))
        g0["n"] += 1
        g0["ppi"] += p["ppi"]
    for k, v in grid.items():
        v["rate"] = round(v["ppi"] / v["n"], 3)

    # --------------------------------- 4. 국소성 필터 전/후 (같은 복합체 짝짓기)
    def geom_map(family, arm, seed=None):
        m = {}
        for p in points:
            if p["family"] == family and p["arm"] == arm and \
                    (seed is None or p["seed"] == seed):
                m[p["complex_id"]] = p
        return m

    def geom_map_only(family, arm):
        return {r["complex_id"]: r for r in geom_rows
                if r["family"] == family and r["arm"] == arm}

    filt = {}
    pairs = [("pred_top9", "loc9", "e19", "e19", "GT좌표 12A 필터"),
             ("pred_top15", "loc15", "e19", "e19", "GT좌표 12A 필터"),
             ("pred_top9", "locp9", "e19", "e18lp", "예측좌표 12A 필터"),
             ("pred_top15", "locp15", "e19", "e18lp", "예측좌표 12A 필터")]
    for a0, a1, f0, f1, tag in pairs:
        m0 = geom_map(f0, a0)
        m1 = geom_map(f1, a1) if f1 == "e19" else geom_map_only(f1, a1)
        common = sorted(set(m0) & set(m1))
        if len(common) < 5:
            continue
        do = [m1[c]["offset"] - m0[c]["offset"] for c in common]
        dd = [m1[c]["diameter"] - m0[c]["diameter"] for c in common]
        dx = [m1[c]["maxdist"] - m0[c]["maxdist"] for c in common]
        dn = [m1[c]["n_listed"] - m0[c]["n_listed"] for c in common]
        dp = [m1[c]["precision"] - m0[c]["precision"] for c in common]
        ent = dict(
            before=a0, after=a1, tag=tag, n=len(common),
            offset_before=round(st.median(m0[c]["offset"] for c in common), 2),
            offset_after=round(st.median(m1[c]["offset"] for c in common), 2),
            diameter_before=round(st.median(m0[c]["diameter"] for c in common), 2),
            diameter_after=round(st.median(m1[c]["diameter"] for c in common), 2),
            maxdist_before=round(st.median(m0[c]["maxdist"] for c in common), 2),
            maxdist_after=round(st.median(m1[c]["maxdist"] for c in common), 2),
            n_listed_before=round(st.median(m0[c]["n_listed"] for c in common), 1),
            n_listed_after=round(st.median(m1[c]["n_listed"] for c in common), 1),
            precision_before=round(st.median(m0[c]["precision"] for c in common), 3),
            precision_after=round(st.median(m1[c]["precision"] for c in common), 3),
            d_offset_median=round(st.median(do), 2),
            d_offset_iqr=[round(float(np.percentile(do, 25)), 2),
                          round(float(np.percentile(do, 75)), 2)],
            d_diameter_median=round(st.median(dd), 2),
            d_diameter_iqr=[round(float(np.percentile(dd, 25)), 2),
                            round(float(np.percentile(dd, 75)), 2)],
            d_maxdist_median=round(st.median(dx), 2),
            d_n_listed_median=round(st.median(dn), 1),
            d_precision_median=round(st.median(dp), 3),
            n_offset_increase=sum(1 for v in do if v > 0.5),
            n_offset_decrease=sum(1 for v in do if v < -0.5),
            n_diameter_decrease=sum(1 for v in dd if v < -0.5),
        )
        # 결과: 짝지은 PPI (씨드별)
        for seed in (7, 8, 17):
            b = geom_map("e19", a0, seed)
            a = geom_map("e19", a1, seed)
            cc = [c for c in common if c in b and c in a
                  and b[c]["ppi"] is not None and a[c]["ppi"] is not None]
            if cc:
                ent[f"ppi_s{seed}"] = dict(
                    n=len(cc), before=sum(b[c]["ppi"] for c in cc),
                    after=sum(a[c]["ppi"] for c in cc))
        filt[f"{a0}->{a1}"] = ent

    # ------------------------------------------------- 2b. 층별 (데이터셋 분리)
    # 🔴 e20(미공개 MGD 코어)은 어떤 팔에서도 거의 전부 실패한다. 그 층을 8BU* 계열과
    #    한 회귀에 넣으면 '데이터셋 난이도'가 기하 계수로 새어 들어온다. 층을 나눈다.
    def stratum_of(p):
        return "mgd_core(e20)" if p["family"] == "e20" else "bu_family(e16/e16b/e19)"

    strat_summary = {}
    for name in ["bu_family(e16/e16b/e19)", "mgd_core(e20)"]:
        ps = [p for p in scored if stratum_of(p) == name]
        if len(ps) < 30:
            continue
        yy = [p["ppi"] for p in ps]
        oo = [p["offset"] for p in ps]
        dd2 = [p["diameter"] for p in ps]
        xx = [p["maxdist"] for p in ps]
        ent = dict(n=len(ps), n_complexes=len({p["complex_id"] for p in ps}),
                   n_arms=len({p["arm"] for p in ps}),
                   ppi=sum(yy), ppi_rate=round(sum(yy) / len(yy), 3))
        uq = {}
        for p in ps:
            uq[(p["arm"], p["complex_id"])] = p
        UU = list(uq.values())
        ent["n_unique_geom"] = len(UU)
        ent["pearson_offset_diameter"] = round(
            pearson([p["offset"] for p in UU], [p["diameter"] for p in UU]), 4)
        ent["spearman_offset_diameter"] = round(
            spearman([p["offset"] for p in UU], [p["diameter"] for p in UU]), 4)
        for nm, v in [("offset", oo), ("diameter", dd2), ("maxdist", xx)]:
            a, lo, hi = boot_auc([-t for t in v], yy, n=2000, seed=3)
            ent["auc_" + nm] = dict(auc=(None if a is None else round(a, 4)),
                                    ci95=(None if lo is None else
                                          [round(lo, 4), round(hi, 4)]))
        ozz, _, _ = zs(oo)
        dzz, _, _ = zs(dd2)
        X = np.column_stack([np.ones(len(yy)), ozz, dzz])
        b, cov = logistic_fit(X, yy)
        if b is not None and cov is not None:
            se = np.sqrt(np.diag(cov))
            ent["logistic_offset_plus_diameter"] = {
                cn: dict(beta=round(float(b[i]), 4), se=round(float(se[i]), 4),
                         ci95=[round(float(b[i] - 1.96 * se[i]), 4),
                               round(float(b[i] + 1.96 * se[i]), 4)])
                for i, cn in enumerate(["intercept", "offset_z", "diameter_z"])}
            ent["z_scales"] = dict(offset_sd=round(float(np.std(oo)), 3),
                                   diameter_sd=round(float(np.std(dd2)), 3))
        strat_summary[name] = ent

    # ------------------------------ 2c. 복합체 내 짝짓기 (복합체 고정효과 대용)
    # 같은 복합체가 여러 팔에 등장한다. 복합체마다 자기 중앙값으로 낮/높음을 나누고
    # 성공률 차이를 구한 뒤, 복합체 사이에서 평균낸다. 복합체 난이도를 상쇄한다.
    def within_complex(ps, axis):
        diffs, det = [], []
        by = {}
        for p in ps:
            by.setdefault(p["complex_id"], []).append(p)
        for cid, g in sorted(by.items()):
            v = [p[axis] for p in g]
            if len(g) < 6 or max(v) - min(v) < 1.0:
                continue
            med = float(np.median(v))
            lo = [p for p in g if p[axis] <= med]
            hi = [p for p in g if p[axis] > med]
            if not lo or not hi:
                continue
            rl = sum(p["ppi"] for p in lo) / len(lo)
            rh = sum(p["ppi"] for p in hi) / len(hi)
            diffs.append(rl - rh)
            det.append(dict(complex_id=cid, n=len(g), split=round(med, 2),
                            low_rate=round(rl, 3), high_rate=round(rh, 3)))
        if len(diffs) < 5:
            return None
        rng = np.random.default_rng(11)
        arr = np.asarray(diffs)
        bs = [float(np.mean(rng.choice(arr, size=len(arr), replace=True)))
              for _ in range(4000)]
        return dict(axis=axis, n_complexes=len(diffs),
                    mean_gain_low_minus_high=round(float(arr.mean()), 4),
                    ci95=[round(float(np.percentile(bs, 2.5)), 4),
                          round(float(np.percentile(bs, 97.5)), 4)],
                    median_gain=round(float(np.median(arr)), 4),
                    n_positive=int((arr > 0).sum()), n_negative=int((arr < 0).sum()),
                    per_complex=det)

    within = {}
    for name in ["bu_family(e16/e16b/e19)", "mgd_core(e20)", "ALL"]:
        ps = scored if name == "ALL" else [p for p in scored if stratum_of(p) == name]
        for axis in ["offset", "diameter", "maxdist"]:
            r = within_complex(ps, axis)
            if r:
                within[f"{name}|{axis}"] = r

    # ------------------------------------- 2d. 이미 돌린 '깨끗한' 대조 짝 찾기
    # 한 축은 거의 같고 다른 축만 크게 다른 팔 쌍을, 공통 복합체로 짝지어 본다.
    def arm_points(fam, arm):
        return [p for p in scored if p["family"] == fam and p["arm"] == arm]

    def contrast(f0, a0, f1, a1, label):
        p0 = arm_points(f0, a0)
        p1 = arm_points(f1, a1)
        if not p0 or not p1:
            return None
        c0 = {p["complex_id"] for p in p0}
        c1 = {p["complex_id"] for p in p1}
        common = c0 & c1
        if len(common) < 5:
            return None
        p0 = [p for p in p0 if p["complex_id"] in common]
        p1 = [p for p in p1 if p["complex_id"] in common]
        return dict(
            label=label, arm_a=f"{f0}/{a0}", arm_b=f"{f1}/{a1}",
            n_complexes=len(common), n_points_a=len(p0), n_points_b=len(p1),
            offset_a=round(st.median(p["offset"] for p in p0), 2),
            offset_b=round(st.median(p["offset"] for p in p1), 2),
            diameter_a=round(st.median(p["diameter"] for p in p0), 2),
            diameter_b=round(st.median(p["diameter"] for p in p1), 2),
            maxdist_a=round(st.median(p["maxdist"] for p in p0), 2),
            maxdist_b=round(st.median(p["maxdist"] for p in p1), 2),
            precision_a=round(st.median(p["precision"] for p in p0), 3),
            precision_b=round(st.median(p["precision"] for p in p1), 3),
            ppi_a=f"{sum(p['ppi'] for p in p0)}/{len(p0)}",
            ppi_b=f"{sum(p['ppi'] for p in p1)}/{len(p1)}",
            rate_a=round(sum(p["ppi"] for p in p0) / len(p0), 3),
            rate_b=round(sum(p["ppi"] for p in p1) / len(p1), 3))

    contrasts = []
    for args_ in [
        ("e20", "noise9", "e20", "far9",
         "지름 고정 · 오프셋만 이동 (8-20A 껍질 대 25-40A 껍질)"),
        ("e19", "loc9", "e16b", "noise9",
         "오프셋 거의 고정 · 지름만 이동 (18A 대 32A)"),
        ("e16", "sparse6_p0.4", "e16", "dense6_p0.4",
         "오프셋 고정 · 지름/개수만 이동 (27A/7개 대 34A/23개)"),
        ("e19", "pred_top9", "e19", "loc9", "필터: 두 축 모두 이동"),
        ("e19", "pred_top9", "e16b", "noise9",
         "지름 43A/오프셋 12A 대 지름 32A/오프셋 8A"),
        ("e16b", "k1", "e16b", "k2", "지름 0 대 9A · 오프셋 거의 동일"),
        ("e19", "retr_flat", "e19", "retr_top3",
         "지름 18A/16개 대 9A/3개 · 오프셋 1.3 대 2.5"),
    ]:
        c = contrast(*args_)
        if c:
            contrasts.append(c)

    # 씨드별로도 쪼갠 대조 (씨드 3개는 독립 표본이 아니다 — 분모를 정직하게 적는다)
    for c in contrasts:
        fa, aa = c["arm_a"].split("/")
        fb, ab = c["arm_b"].split("/")
        per_seed = {}
        for s in sorted({p["seed"] for p in scored}):
            A = [p for p in scored if p["family"] == fa and p["arm"] == aa
                 and p["seed"] == s]
            Bp = [p for p in scored if p["family"] == fb and p["arm"] == ab
                  and p["seed"] == s]
            com = {p["complex_id"] for p in A} & {p["complex_id"] for p in Bp}
            if len(com) < 5:
                continue
            A = [p for p in A if p["complex_id"] in com]
            Bp = [p for p in Bp if p["complex_id"] in com]
            per_seed[f"s{s}"] = dict(
                n=len(com),
                a=f"{sum(p['ppi'] for p in A)}/{len(A)}",
                b=f"{sum(p['ppi'] for p in Bp)}/{len(Bp)}")
        c["per_seed"] = per_seed

    # -------------------------- 2e. 복합체 고정효과 로지스틱 (팔 사이 변이만 사용)
    fe = {}
    for name in ["bu_family(e16/e16b/e19)", "mgd_core(e20)"]:
        ps = [p for p in scored if stratum_of(p) == name]
        cids = sorted({p["complex_id"] for p in ps})
        if len(ps) < 50 or len(cids) < 5:
            continue
        oo = [p["offset"] for p in ps]
        dd2 = [p["diameter"] for p in ps]
        osd = float(np.std(oo)) or 1.0
        dsd = float(np.std(dd2)) or 1.0
        cix = {c: i for i, c in enumerate(cids)}
        D = np.zeros((len(ps), len(cids)))
        for i, p in enumerate(ps):
            D[i, cix[p["complex_id"]]] = 1.0
        X = np.column_stack([D,
                             (np.asarray(oo) - np.mean(oo)) / osd,
                             (np.asarray(dd2) - np.mean(dd2)) / dsd])
        yy = [p["ppi"] for p in ps]
        b, cov = logistic_fit(X, yy, l2=1.0)
        if b is None or cov is None:
            continue
        se = np.sqrt(np.diag(cov))
        fe[name] = dict(
            n=len(ps), n_complexes=len(cids), note="복합체 더미 + L2(1.0); "
            "계수는 같은 복합체 안에서 팔 사이 변이로만 식별된다",
            offset_z=dict(beta=round(float(b[-2]), 4), se=round(float(se[-2]), 4),
                          ci95=[round(float(b[-2] - 1.96 * se[-2]), 4),
                                round(float(b[-2] + 1.96 * se[-2]), 4)],
                          per_angstrom=round(float(b[-2]) / osd, 4)),
            diameter_z=dict(beta=round(float(b[-1]), 4), se=round(float(se[-1]), 4),
                            ci95=[round(float(b[-1] - 1.96 * se[-1]), 4),
                                  round(float(b[-1] + 1.96 * se[-1]), 4)],
                            per_angstrom=round(float(b[-1]) / dsd, 4)),
            offset_sd=round(osd, 3), diameter_sd=round(dsd, 3))

    # -------------------------- 2f. 비대각 칸 인구조사 (설계 실험의 여지 확인)
    census = {}
    for name in ["bu_family(e16/e16b/e19)", "mgd_core(e20)"]:
        ps = [p for p in scored if stratum_of(p) == name]
        if not ps:
            continue
        uq = {}
        for p in ps:
            uq[(p["arm"], p["complex_id"])] = p
        UU = list(uq.values())
        ent = {}
        for lab, f in [("lowoff_hidia (오프셋<8, 지름>35)",
                        lambda p: p["offset"] < 8 and p["diameter"] > 35),
                       ("hioff_lodia (오프셋>15, 지름<20)",
                        lambda p: p["offset"] > 15 and p["diameter"] < 20),
                       ("lowoff_lodia (오프셋<8, 지름<20)",
                        lambda p: p["offset"] < 8 and p["diameter"] < 20),
                       ("hioff_hidia (오프셋>15, 지름>35)",
                        lambda p: p["offset"] > 15 and p["diameter"] > 35)]:
            sel = [p for p in ps if f(p)]
            selu = [p for p in UU if f(p)]
            ent[lab] = dict(
                n_points=len(sel), n_unique=len(selu),
                arms=sorted({f"{p['family']}/{p['arm']}" for p in selu}),
                ppi=(sum(p["ppi"] for p in sel) if sel else None),
                rate=(round(sum(p["ppi"] for p in sel) / len(sel), 3) if sel else None))
        census[name] = ent

    # ---------- 2g. 🔴 결과 변이가 0인 복합체를 뺀 재분석 (조건부 우도의 정본 처리)
    # 8VL9/8VLB 는 어떤 팔에서도 성공하지 않는다(0/18). 이 둘이 고오프셋·저지름 칸을
    # 통째로 채우고 있어서, 그 칸의 0% 는 '오프셋 탓'이 아니라 '복합체 탓'일 수 있다.
    # 조건부 로지스틱이라면 애초에 버려지는 층이다. 명시적으로 버리고 다시 센다.
    varying = set()
    zero_var = {}
    by_c = {}
    for p in scored:
        by_c.setdefault(p["complex_id"], []).append(p)
    for c, g in by_c.items():
        v = {p["ppi"] for p in g}
        if len(v) > 1:
            varying.add(c)
        else:
            zero_var[c] = dict(n=len(g), ppi=sum(p["ppi"] for p in g),
                               all_success=(1 in v))

    def grid_table(ps, obins, dbins):
        T = {}
        for p in ps:
            oi = int(np.searchsorted(obins, p["offset"], side="right"))
            di = int(np.searchsorted(dbins, p["diameter"], side="right"))
            k = "off[%s)|dia[%s)" % (
                "%g-%g" % (obins[oi - 1] if oi else 0,
                           obins[oi] if oi < len(obins) else 999),
                "%g-%g" % (dbins[di - 1] if di else 0,
                           dbins[di] if di < len(dbins) else 999))
            t = T.setdefault(k, dict(n=0, ppi=0, complexes=set(), arms=set()))
            t["n"] += 1
            t["ppi"] += p["ppi"]
            t["complexes"].add(p["complex_id"])
            t["arms"].add(f"{p['family']}/{p['arm']}")
        for k, t in T.items():
            t["rate"] = round(t["ppi"] / t["n"], 3)
            t["n_complexes"] = len(t["complexes"])
            t["arms"] = sorted(t["arms"])
            del t["complexes"]
        return dict(sorted(T.items()))

    OB, DB = [8.0, 15.0], [20.0, 35.0]
    conditional = dict(
        zero_variance_complexes=zero_var,
        note="결과 변이가 0인 복합체는 어떤 조건부 분석에도 정보를 주지 않는다. "
             "고오프셋·저지름 칸이 그 복합체들로만 채워져 있으면 그 칸은 오프셋의 증거가 아니다.")
    for name in ["bu_family(e16/e16b/e19)", "mgd_core(e20)"]:
        ps = [p for p in scored if stratum_of(p) == name]
        psv = [p for p in ps if p["complex_id"] in varying]
        ent = dict(n_all=len(ps), n_varying=len(psv),
                   n_complexes_all=len({p["complex_id"] for p in ps}),
                   n_complexes_varying=len({p["complex_id"] for p in psv}),
                   dropped=sorted({p["complex_id"] for p in ps} -
                                  {p["complex_id"] for p in psv}))
        ent["grid_all"] = grid_table(ps, OB, DB)
        ent["grid_varying_only"] = grid_table(psv, OB, DB)
        if len(psv) >= 50:
            oo = [p["offset"] for p in psv]
            dd2 = [p["diameter"] for p in psv]
            yy = [p["ppi"] for p in psv]
            osd = float(np.std(oo)) or 1.0
            dsd = float(np.std(dd2)) or 1.0
            cids = sorted({p["complex_id"] for p in psv})
            cix = {c: i for i, c in enumerate(cids)}
            D = np.zeros((len(psv), len(cids)))
            for i, p in enumerate(psv):
                D[i, cix[p["complex_id"]]] = 1.0
            X = np.column_stack([D, (np.asarray(oo) - np.mean(oo)) / osd,
                                 (np.asarray(dd2) - np.mean(dd2)) / dsd])
            b, cov = logistic_fit(X, yy, l2=1.0)
            if b is not None and cov is not None:
                se = np.sqrt(np.diag(cov))
                ent["fe_logistic_varying_only"] = dict(
                    offset_z=dict(beta=round(float(b[-2]), 4),
                                  ci95=[round(float(b[-2] - 1.96 * se[-2]), 4),
                                        round(float(b[-2] + 1.96 * se[-2]), 4)],
                                  per_angstrom=round(float(b[-2]) / osd, 4)),
                    diameter_z=dict(beta=round(float(b[-1]), 4),
                                    ci95=[round(float(b[-1] - 1.96 * se[-1]), 4),
                                          round(float(b[-1] + 1.96 * se[-1]), 4)],
                                    per_angstrom=round(float(b[-1]) / dsd, 4)),
                    offset_sd=round(osd, 3), diameter_sd=round(dsd, 3))
            for nm, v in [("offset", oo), ("diameter", dd2),
                          ("maxdist", [p["maxdist"] for p in psv])]:
                a, lo, hi = boot_auc([-t for t in v], yy, n=2000, seed=5)
                ent["auc_" + nm] = dict(auc=(None if a is None else round(a, 4)),
                                        ci95=(None if lo is None else
                                              [round(lo, 4), round(hi, 4)]))
        conditional[name] = ent

    # ------------- 2h. 짝지은 불일치 (McNemar) — 지름 맞춘 오프셋 대조의 유일한 사례
    paired = {}
    for (f0, a0, f1, a1, lab) in [
            ("e20", "noise9", "e20", "far9", "지름 맞춤 · 오프셋 8A 대 28A"),
            ("e16", "sparse6_p0.4", "e16", "dense6_p0.4", "오프셋 맞춤 · 지름 27A 대 34A"),
            ("e16b", "k1", "e16b", "k2", "오프셋 맞춤 · 지름 0 대 9A")]:
        rec = dict(label=lab, arm_a=f"{f0}/{a0}", arm_b=f"{f1}/{a1}", per_seed={})
        tot = [0, 0, 0, 0]      # a1b0, a0b1, a1b1, a0b0
        for s in sorted({p["seed"] for p in scored}):
            A = {p["complex_id"]: p for p in scored if p["family"] == f0
                 and p["arm"] == a0 and p["seed"] == s}
            Bm = {p["complex_id"]: p for p in scored if p["family"] == f1
                  and p["arm"] == a1 and p["seed"] == s}
            com = sorted(set(A) & set(Bm))
            if len(com) < 5:
                continue
            c = [0, 0, 0, 0]
            for cid in com:
                x, yv = A[cid]["ppi"], Bm[cid]["ppi"]
                if x and not yv:
                    c[0] += 1
                elif yv and not x:
                    c[1] += 1
                elif x and yv:
                    c[2] += 1
                else:
                    c[3] += 1
            for i in range(4):
                tot[i] += c[i]
            rec["per_seed"][f"s{s}"] = dict(
                n=len(com), a_only=c[0], b_only=c[1], both=c[2], neither=c[3],
                d_offset=round(st.median(A[cid]["offset"] for cid in com) -
                               st.median(Bm[cid]["offset"] for cid in com), 2),
                d_diameter=round(st.median(A[cid]["diameter"] for cid in com) -
                                 st.median(Bm[cid]["diameter"] for cid in com), 2))
        if rec["per_seed"]:
            n01, n10 = tot[0], tot[1]
            # 이항 정확검정 (씨드 3개는 독립이 아니므로 낙관적 — caveat 로 적는다)
            k, n = min(n01, n10), n01 + n10
            p2 = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)) \
                if n > 0 else 1.0
            rec["pooled"] = dict(a_only=tot[0], b_only=tot[1], both=tot[2],
                                 neither=tot[3], discordant=n,
                                 binom_p_two_sided_optimistic=round(p2, 6))
            paired[f"{a0}_vs_{a1}"] = rec

    # ------------- 2i. 축 분리: 한 축 밴드를 고정하고 다른 축만 움직였을 때의 차이
    #  복합체 단위 부트스트랩 (같은 복합체의 여러 점은 독립이 아니다)
    def cluster_boot_diff(g1, g2, n=4000, seed=7):
        cl = {}
        for tag, g in (("1", g1), ("2", g2)):
            for p in g:
                cl.setdefault(p["complex_id"], {"1": [], "2": []})[tag].append(p["ppi"])
        cids = sorted(cl)
        if len(cids) < 4:
            return None
        rng = np.random.default_rng(seed)
        vals = []
        for _ in range(n):
            pick = rng.choice(len(cids), size=len(cids), replace=True)
            a1 = [v for i in pick for v in cl[cids[i]]["1"]]
            a2 = [v for i in pick for v in cl[cids[i]]["2"]]
            if not a1 or not a2:
                continue
            vals.append(float(np.mean(a1)) - float(np.mean(a2)))
        if len(vals) < 100:
            return None
        return dict(
            rate_1=round(float(np.mean([p["ppi"] for p in g1])), 3), n_1=len(g1),
            cx_1=len({p["complex_id"] for p in g1}),
            rate_2=round(float(np.mean([p["ppi"] for p in g2])), 3), n_2=len(g2),
            cx_2=len({p["complex_id"] for p in g2}),
            diff=round(float(np.mean([p["ppi"] for p in g1])) -
                       float(np.mean([p["ppi"] for p in g2])), 3),
            ci95_cluster_boot=[round(float(np.percentile(vals, 2.5)), 3),
                               round(float(np.percentile(vals, 97.5)), 3)])

    iso = {}
    for name in ["bu_family(e16/e16b/e19)", "mgd_core(e20)"]:
        ps = [p for p in scored if stratum_of(p) == name
              and p["complex_id"] in varying]
        if len(ps) < 50:
            continue
        ent = {}
        # 지름 효과 (오프셋 밴드 고정)
        for lo, hi, lab in [(0, 8, "offset<8"), (8, 15, "offset 8-15"),
                            (15, 999, "offset>15")]:
            band = [p for p in ps if lo <= p["offset"] < hi]
            if len(band) < 20:
                continue
            small = [p for p in band if p["diameter"] < 20]
            big = [p for p in band if p["diameter"] >= 35]
            r = cluster_boot_diff(small, big)
            if r:
                ent[f"diameter_effect_within_{lab}"] = dict(
                    contrast="diameter<20  minus  diameter>=35", **r)
            mid = [p for p in band if 20 <= p["diameter"] < 35]
            r2 = cluster_boot_diff(small, mid)
            if r2:
                ent[f"diameter_effect_within_{lab}_20to35"] = dict(
                    contrast="diameter<20  minus  20<=diameter<35", **r2)
        # 오프셋 효과 (지름 밴드 고정)
        for lo, hi, lab in [(0, 20, "diameter<20"), (20, 35, "diameter 20-35"),
                            (35, 999, "diameter>=35")]:
            band = [p for p in ps if lo <= p["diameter"] < hi]
            if len(band) < 20:
                continue
            near = [p for p in band if p["offset"] < 8]
            far = [p for p in band if p["offset"] >= 15]
            r = cluster_boot_diff(near, far)
            if r:
                ent[f"offset_effect_within_{lab}"] = dict(
                    contrast="offset<8  minus  offset>=15", **r)
            mid = [p for p in band if 8 <= p["offset"] < 15]
            r2 = cluster_boot_diff(near, mid)
            if r2:
                ent[f"offset_effect_within_{lab}_8to15"] = dict(
                    contrast="offset<8  minus  8<=offset<15", **r2)
        iso[name] = ent

    # ------------- 2j. 팔 **안에서** (같은 공급자·같은 개수) 어떤 축이 성패를 가르나
    #  팔을 고정하면 잔기 내용·개수·공급자가 상수라, 남는 변이는 복합체 사이의 기하다.
    within_arm = {}
    for f, a in sorted({(p["family"], p["arm"]) for p in scored}):
        ps = [p for p in scored if p["family"] == f and p["arm"] == a]
        yy = [p["ppi"] for p in ps]
        if min(sum(yy), len(yy) - sum(yy)) < 5:
            continue
        ent = dict(n=len(ps), n_complexes=len({p["complex_id"] for p in ps}),
                   ppi=sum(yy), rate=round(sum(yy) / len(yy), 3))
        for nm in ["offset", "diameter", "maxdist", "precision"]:
            v = [p[nm] for p in ps]
            sgn = 1.0 if nm == "precision" else -1.0
            aa, lo, hi = boot_auc([sgn * t for t in v], yy, n=2000, seed=9)
            ent["auc_" + nm] = dict(auc=(None if aa is None else round(aa, 4)),
                                    ci95=(None if lo is None else
                                          [round(lo, 4), round(hi, 4)]),
                                    median_success=round(
                                        st.median([t for t, l in zip(v, yy) if l]), 2),
                                    median_failure=round(
                                        st.median([t for t, l in zip(v, yy) if not l]), 2))
        within_arm[f"{f}/{a}"] = ent

    # ---- 2k. 세 축의 구조적 관계: maxdist 는 사실상 offset + radius 인가?
    #      그렇다면 논문의 단일 축은 두 축의 **합**이고, 셋 중 자유로운 것은 둘뿐이다.
    A_off = np.array([p["offset"] for p in U])
    A_rad = np.array([p["radius"] for p in U])
    A_max = np.array([p["maxdist"] for p in U])
    A_dia = np.array([p["diameter"] for p in U])
    identity = dict(
        n=len(U),
        pearson_maxdist_vs_offset_plus_radius=round(
            pearson(list(A_max), list(A_off + A_rad)), 4),
        median_abs_error_A=round(float(np.median(np.abs(A_max - (A_off + A_rad)))), 3),
        p90_abs_error_A=round(float(np.percentile(np.abs(A_max - (A_off + A_rad)), 90)), 3),
        pearson_radius_vs_half_diameter=round(
            pearson(list(A_rad), list(A_dia / 2.0)), 4),
        note="maxdist <= offset + radius 는 삼각부등식으로 항상 참이고, 집합이 대략 공 모양이면"
             " 거의 등호다. 확인되면 '가장 먼 잔기 거리'는 두 축의 합이며 독립 축이 아니다.")

    # ---- 2l. 짝지은 대조에서 축이 정말 맞춰졌는지 (복합체별 차이 분포)
    match_check = {}
    for (f0, a0, f1, a1, lab) in [("e20", "noise9", "e20", "far9", "noise9-far9"),
                                  ("e16", "sparse6_p0.4", "e16", "dense6_p0.4",
                                   "sparse-dense p0.4")]:
        m0 = {p["complex_id"]: p for p in points
              if p["family"] == f0 and p["arm"] == a0}
        m1 = {p["complex_id"]: p for p in points
              if p["family"] == f1 and p["arm"] == a1}
        com = sorted(set(m0) & set(m1))
        if len(com) < 5:
            continue
        dd_ = [m0[c]["diameter"] - m1[c]["diameter"] for c in com]
        do_ = [m0[c]["offset"] - m1[c]["offset"] for c in com]
        dx_ = [m0[c]["maxdist"] - m1[c]["maxdist"] for c in com]
        match_check[lab] = dict(
            n=len(com),
            d_diameter_median=round(float(np.median(dd_)), 2),
            d_diameter_iqr=[round(float(np.percentile(dd_, 25)), 2),
                            round(float(np.percentile(dd_, 75)), 2)],
            d_diameter_abs_median=round(float(np.median(np.abs(dd_))), 2),
            d_offset_median=round(float(np.median(do_)), 2),
            d_offset_iqr=[round(float(np.percentile(do_, 25)), 2),
                          round(float(np.percentile(do_, 75)), 2)],
            d_maxdist_median=round(float(np.median(dx_)), 2))

    # ---- 2m. 🔴 지름을 **복합체별로** 맞춘 부분집합에서의 오프셋 대조
    #      2l 이 보여주듯 noise9/far9 의 지름은 평균적으로만 맞고 복합체별로는 |8.5 A| 어긋난다.
    #      그래서 |dDiameter| 가 작은 복합체만 남겨 진짜 짝지은 대조를 만든다.
    matched = {}
    for tol in [3.0, 5.0, 8.0]:
        m0 = {}
        m1 = {}
        for p in scored:
            if p["family"] == "e20" and p["arm"] == "noise9":
                m0.setdefault(p["complex_id"], []).append(p)
            if p["family"] == "e20" and p["arm"] == "far9":
                m1.setdefault(p["complex_id"], []).append(p)
        com = [c for c in sorted(set(m0) & set(m1))
               if abs(m0[c][0]["diameter"] - m1[c][0]["diameter"]) <= tol]
        if len(com) < 5:
            continue
        a_only = b_only = both = neither = 0
        disc_cx, per_seed_disc = set(), {}
        for c in com:
            by_s0 = {p["seed"]: p["ppi"] for p in m0[c]}
            by_s1 = {p["seed"]: p["ppi"] for p in m1[c]}
            for s in sorted(set(by_s0) & set(by_s1)):
                x, yv = by_s0[s], by_s1[s]
                if x and not yv:
                    a_only += 1
                    disc_cx.add(c)
                    per_seed_disc[s] = per_seed_disc.get(s, 0) + 1
                elif yv and not x:
                    b_only += 1
                    disc_cx.add(c)
                    per_seed_disc[s] = per_seed_disc.get(s, 0) + 1
                elif x and yv:
                    both += 1
                else:
                    neither += 1
        matched[f"|d_diameter|<={tol:g}A"] = dict(
            n_complexes=len(com),
            n_paired_runs=a_only + b_only + both + neither,
            n_discordant_complexes=len(disc_cx),
            discordant_per_seed={f"s{k}": v for k, v in sorted(per_seed_disc.items())},
            median_abs_d_diameter=round(float(np.median(
                [abs(m0[c][0]["diameter"] - m1[c][0]["diameter"]) for c in com])), 2),
            median_d_offset=round(float(np.median(
                [m0[c][0]["offset"] - m1[c][0]["offset"] for c in com])), 2),
            noise9_only=a_only, far9_only=b_only, both=both, neither=neither,
            noise9_rate=round((a_only + both) / max(1, a_only + b_only + both + neither), 3),
            far9_rate=round((b_only + both) / max(1, a_only + b_only + both + neither), 3))

    out = dict(
        meta=dict(
            generated="geometry_factorial.py",
            coordinate_source="train_targets/<cid>.npz token_xyz (CB, GLY=CA)",
            true_site="weak-chain residues with lig_nearest < 8.0 A",
            weak_side="chain with fewer lig-contacting residues, both > 0",
            ppi="DockQ >= 0.49 after protein_iptm selection over 2 samples",
            n_complexes_with_geometry=len(geos),
            geometry_failures=geo_fail,
            notes=notes),
        integrity_checks=checks,
        arm_table=arm_table,
        arm_seed_table=arm_seed_table,
        confounding=confound, axis_identity=identity,
        paired_axis_match=match_check, diameter_matched_offset_contrast=matched,
        outcome_models=dict(logistic=models, auc=aucs, strata=strata,
                            grid_2x2=grid, by_stratum=strat_summary,
                            within_complex=within, clean_contrasts=contrasts,
                            complex_fixed_effects=fe, cell_census=census,
                            conditional=conditional, paired_mcnemar=paired,
                            axis_isolation=iso, within_arm=within_arm),
        locality_filter=filt,
        geometry_only=geom_rows,
        points=points,
    )
    (ROOT / "data" / "geometry_factorial.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("점 %d개 · 복합체 %d개 · 실패 %d" % (len(points), len(geos), len(geo_fail)))
    print("-> data/geometry_factorial.json")


if __name__ == "__main__":
    main()

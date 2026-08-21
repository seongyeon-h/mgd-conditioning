#!/usr/bin/env python
"""복합체 수준 부트스트랩 신뢰구간 — EXP-22 / EXP-23 의 팔들.

왜
  논문은 팔의 성과를 22개 복합체 위의 개수와 확산 시드 폭("12.3/22, 폭 1")으로 보고한다.
  시드 폭은 **표집 잡음**만 재고, **어떤 복합체가 코호트에 들어왔는가**는 재지 않는다.
  자체 학습 팔에는 최소검출효과 기준을 들이대면서 조건화 이득에는 구간이 없다는 지적이
  두 심사자에게서 똑같이 나왔다. 그것을 메운다.

무엇을
  (a) 팔별 주변 구간   복합체를 복원추출 -> 개수의 평균과 95% 백분위 구간
  (b) 팔쌍 **대응** 구간  두 팔은 같은 복합체를 공유하므로, 한 복제에서 복합체를 한 번만
                          뽑아 두 팔의 차이를 취한다. 주변 구간 두 개를 겹쳐 보는 것보다
                          훨씬 좁고, 이쪽이 옳은 검정이다.
  (c) **계열 수준** 부트스트랩  재표집 단위를 복합체가 아니라 단백질 계열로 바꾼다.
                          유효 n 이 급감하므로 거의 정보가 없는 구간이 나온다. 그래도
                          보고한다. 두 구간의 대비 자체가 결과다.

성공 정의
  PPI 성공 = DockQ >= 0.49. (부수적으로 MG 성공 = 리간드 RMSD < 2.0 A 도 같이 낸다.)

표본 선택 규칙 (명시)
  채점기 `score_pilot.py` 는 복합체마다 **확산 표본 2개 중 DockQ 최선**을 이미 골라 한 행만
  남긴다. 따라서 채점 파일은 복합체당 정확히 한 행이고, 이 스크립트에는 표본을 고를 여지가
  없다. 모든 팔과 기준선이 같은 규칙을 쓰므로 팔 사이 비교는 성립하지만, 절대값은
  진짜 top-1 보다 낙관적이다. 이것은 논문의 "single top-ranked sample" 서술과 어긋난다.
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import numpy as np

ROOT = Path(r"C:/Users/Hwang/Desktop/황성연/aigen")
SRC = ROOT / "data" / "ci_src"
OUT_JSON = ROOT / "data" / "bootstrap_ci.json"
OUT_TXT = ROOT / "data" / "bootstrap_ci.txt"

PPI_CUT, MG_CUT = 0.49, 2.0
B = 10000
SEED = 20260821

R22 = """MGBENCH_7EG1 MGBENCH_8EWV MGBENCH_8JYC MGBENCH_8JYE MGBENCH_8OV6
MGBENCH_8PPZ MGBENCH_8TBF MGBENCH_8TBG MGBENCH_8TBH MGBENCH_8TBI MGBENCH_8TBK
MGBENCH_8TBM MGBENCH_8TBN MGBENCH_8TNQ MGBENCH_8TNR MGBENCH_8VOJ MGBENCH_9BGH
MGBENCH_9BHO MGBENCH_9BHP MGBENCH_9BHQ MGBENCH_9BI1 MGBENCH_9BI2""".split()

# ---------------------------------------------------------------- 팔 정의
# (표시명, 표, 파일 템플릿, 시드 목록, 논문 공표 평균 PPI)
# 파일 템플릿의 {s} 자리에 시드가 들어간다. 시드가 [None] 이면 단일 실행 파일이다.
ARMS = [
    # --- Table 2 (tab:contact-arms) ---
    ("unconstrained",   "T2", "orc_score_ctl.jsonl",            [None],        1.0),
    ("pocket",          "T2", "orc_score_pocket_both.jsonl",    [None],        0.0),
    ("3 contacts",      "T2", "orc_score_contact_true.jsonl",   [None],        2.0),
    ("control",         "T2", "frc_score_s{s}_b0p.jsonl",       [17, 7, 8],    0.7),
    ("20 contacts",     "T2", "frc_score_s{s}_b6.jsonl",        [17, 7, 8],    5.7),
    ("pocket+20",       "T2", "frc_score_s{s}_b7.jsonl",        [17, 7, 8],    8.0),
    ("all",             "T2", "frc_score_s{s}_b9.jsonl",        [17, 7, 8],   12.3),
    # --- Table 2 에 없지만 같은 실험에서 나온 팔 (참고) ---
    ("20+sampler",      "T2x", "frc_score_s{s}_b8.jsonl",       [17, 7, 8],    None),
    ("3 contacts+force", "T2x", "frc_score_s{s}_b1.jsonl",      [17],          None),
    ("pocket+3",        "T2x", "frc_score_s{s}_b2.jsonl",       [17],          None),
    ("3+force 8A",      "T2x", "frc_score_s{s}_b3.jsonl",       [17],          None),
    ("pocket+3+force",  "T2x", "frc_score_s{s}_b4.jsonl",       [17],          None),
    ("3+force+sampler", "T2x", "frc_score_s{s}_b5.jsonl",       [17],          None),
    # --- Table 3 (tab:supplier-req) ---
    ("GT 3 pairs",      "T3x", "ec_score_s{s}_c3.jsonl",        [17],          None),
    ("GT 6 pairs",      "T3", "ec_score_s{s}_c6.jsonl",         [17, 7, 8],    8.0),
    ("GT 10 pairs",     "T3", "ec_score_s{s}_c10.jsonl",        [17, 7, 8],   11.3),
    ("GT 20 pairs",     "T3", "ec_score_s{s}_c20.jsonl",        [17, 7, 8],   13.0),
    ("6 clustered",     "T3", "ec_score_s{s}_d6.jsonl",         [17, 7, 8],    6.0),
    ("displaced 5-10A", "T3", "ec_score_s{s}_s10.jsonl",        [17],          5.0),
    ("displaced 10-20A", "T3", "ec_score_s{s}_s20.jsonl",       [17, 7, 8],    0.7),
    ("displaced 25-40A", "T3", "ec_score_s{s}_s40.jsonl",       [17],          2.0),
    ("own 20 pairs",    "T3", "ec_score_s{s}_self.jsonl",       [17, 7, 8],    0.3),
]

# 대응 부트스트랩을 돌릴 쌍 (A, B) — 차이는 A - B
PAIRS = [
    ("all", "control", "논문 헤드라인 · 12.3 대 0.7"),
    ("GT 20 pairs", "GT 10 pairs", "개수는 정말 10에서 포화하는가"),
    ("GT 6 pairs", "6 clustered", "흩뿌림 효과 +2.0 — 논문에서 가장 약한 주장"),
    ("displaced 10-20A", "GT 20 pairs", "방향 붕괴"),
    ("own 20 pairs", "control", "자기조건화 영가설"),
    # 추가로 읽어 둘 만한 쌍
    ("all", "pocket+20", "샘플러 강화의 순증"),
    ("all", "unconstrained", "무제약 대비 총 이득"),
    ("pocket+20", "20 contacts", "포켓 채널의 순증"),
    ("20 contacts", "control", "접촉 채널 단독의 순증"),
    ("GT 10 pairs", "GT 6 pairs", "6 -> 10 증분"),
    ("GT 6 pairs", "GT 3 pairs", "3 -> 6 증분"),
    ("displaced 5-10A", "GT 20 pairs", "가장 가벼운 이동의 대가"),
    ("20+sampler", "control", "포켓 없는 최고 팔 대 대조"),
]


# ---------------------------------------------------------------- 적재
def load_rows(name: str) -> dict:
    p = SRC / name
    if not p.exists():
        return {}
    return {r["complex_id"]: r
            for r in (json.loads(l) for l in p.open(encoding="utf-8"))}


def outcome_vectors(tmpl: str, seeds: list, ids: list):
    """팔 하나에 대해 시드별 0/1 벡터를 만든다. 결측 복합체가 있으면 예외."""
    ppi, mg, dq, used = {}, {}, {}, []
    for s in seeds:
        nm = tmpl if s is None else tmpl.format(s=s)
        d = load_rows(nm)
        if not d:
            continue
        miss = [c for c in ids if c not in d]
        if miss:
            raise SystemExit("결측 %s: %s" % (nm, miss))
        ppi[str(s)] = np.array([1 if d[c].get("dockq", 0.0) >= PPI_CUT else 0
                                for c in ids], dtype=float)
        mg[str(s)] = np.array(
            [1 if (d[c].get("lig_rmsd") is not None
                   and d[c]["lig_rmsd"] < MG_CUT) else 0 for c in ids],
            dtype=float)
        dq[str(s)] = np.array([float(d[c].get("dockq", 0.0)) for c in ids])
        used.append(str(s))
    return ppi, mg, dq, used


# ---------------------------------------------------------------- 부트스트랩
def pct_ci(v: np.ndarray):
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def boot_complex(y: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """idx: (B, n) 복원추출 인덱스. 반환: 복제별 성공 개수 (n 규모)."""
    return y[idx].sum(axis=1)


def make_complex_idx(rng, n, b=B):
    return rng.integers(0, n, size=(b, n))


def make_family_idx(rng, groups, b=B):
    """계열 복원추출: 계열을 K 개 뽑아 그 안의 복합체를 전부 이어 붙인다.
    계열 크기가 다르므로 복제마다 표본 크기가 달라진다 -> 비율로 읽고 22 규모로 환산한다."""
    K = len(groups)
    picks = rng.integers(0, K, size=(b, K))
    return picks


def family_stat(y: np.ndarray, groups, picks, scale) -> np.ndarray:
    out = np.empty(len(picks))
    sums = np.array([y[g].sum() for g in groups])
    sizes = np.array([len(g) for g in groups], dtype=float)
    for i, p in enumerate(picks):
        tot = sizes[p].sum()
        out[i] = sums[p].sum() / tot * scale
    return out


def fmt(v, lo, hi, dec=1):
    return "%.*f [%.*f, %.*f]" % (dec, v, dec, lo, dec, hi)


# ---------------------------------------------------------------- 본체
def main() -> None:
    ids = list(R22)
    n = len(ids)
    fam = json.load((SRC / "families.json").open(encoding="utf-8"))
    labels = fam["labels"]
    fam_names = sorted({labels[c] for c in ids},
                       key=lambda f: (-sum(1 for c in ids if labels[c] == f), f))
    groups = [np.array([i for i, c in enumerate(ids) if labels[c] == f])
              for f in fam_names]

    rng = np.random.default_rng(SEED)
    cidx = make_complex_idx(rng, n)
    fpicks = make_family_idx(rng, groups)

    arms = {}
    for name, tab, tmpl, seeds, published in ARMS:
        ppi, mg, dq, used = outcome_vectors(tmpl, seeds, ids)
        if not used:
            print("!! 파일 없음, 건너뜀:", name)
            continue
        per_seed = {}
        for s in used:
            cnt = boot_complex(ppi[s], cidx)
            lo, hi = pct_ci(cnt)
            fam_cnt = family_stat(ppi[s], groups, fpicks, n)
            flo, fhi = pct_ci(fam_cnt)
            per_seed[s] = dict(
                observed_ppi=int(ppi[s].sum()),
                observed_mg=int(mg[s].sum()),
                median_dockq=float(np.median(dq[s])),
                complex_boot_mean=float(cnt.mean()), complex_ci=[lo, hi],
                family_boot_mean=float(fam_cnt.mean()), family_ci=[flo, fhi])
        # 시드 통합: 복합체별 시드 평균 성공률
        ybar = np.mean([ppi[s] for s in used], axis=0)
        ybar_mg = np.mean([mg[s] for s in used], axis=0)
        cnt = boot_complex(ybar, cidx)
        lo, hi = pct_ci(cnt)
        fcnt = family_stat(ybar, groups, fpicks, n)
        flo, fhi = pct_ci(fcnt)
        cnt_mg = boot_complex(ybar_mg, cidx)
        mlo, mhi = pct_ci(cnt_mg)
        arms[name] = dict(
            table=tab, file_template=tmpl, seeds=used, n_complexes=n,
            published_mean_ppi=published,
            observed_ppi_per_seed={s: int(ppi[s].sum()) for s in used},
            observed_mean_ppi=float(np.mean([ppi[s].sum() for s in used])),
            seed_spread=int(max(ppi[s].sum() for s in used)
                            - min(ppi[s].sum() for s in used)),
            observed_mean_mg=float(np.mean([mg[s].sum() for s in used])),
            pooled_complex=dict(mean=float(cnt.mean()), ci95=[lo, hi],
                                width=float(hi - lo)),
            pooled_family=dict(mean=float(fcnt.mean()), ci95=[flo, fhi],
                               width=float(fhi - flo)),
            pooled_complex_mg=dict(mean=float(cnt_mg.mean()), ci95=[mlo, mhi]),
            per_seed=per_seed,
            reproduces_published=(None if published is None else
                                  abs(float(np.mean([ppi[s].sum() for s in used]))
                                      - published) <= 0.05),
            _ybar=ybar)

    # ------------------------------------------------------------ 대응 쌍
    pairs = {}
    for a, b, why in PAIRS:
        if a not in arms or b not in arms:
            continue
        ya, yb = arms[a]["_ybar"], arms[b]["_ybar"]
        seeds_a, seeds_b = arms[a]["seeds"], arms[b]["seeds"]
        d = ya - yb
        rep = boot_complex(d, cidx)
        lo, hi = pct_ci(rep)
        frep = family_stat(d, groups, fpicks, n)
        flo, fhi = pct_ci(frep)
        obs = float(d.sum())
        # 부호가 뒤집힌 복제 비율 (관측 차이의 반대편)
        wrong = float((rep <= 0).mean()) if obs > 0 else float((rep >= 0).mean())
        fwrong = float((frep <= 0).mean()) if obs > 0 else float((frep >= 0).mean())
        # 시드별 대응 (두 팔이 같은 시드를 가진 경우만)
        common_seeds = [s for s in seeds_a if s in seeds_b]
        per_seed = {}
        for s in common_seeds:
            pa, _, _, _ = outcome_vectors(arms[a]["file_template"],
                                          [None if s == "None" else int(s)], ids)
            pb, _, _, _ = outcome_vectors(arms[b]["file_template"],
                                          [None if s == "None" else int(s)], ids)
            ds = pa[s] - pb[s]
            r = boot_complex(ds, cidx)
            l2, h2 = pct_ci(r)
            per_seed[s] = dict(observed=float(ds.sum()), mean=float(r.mean()),
                               ci95=[l2, h2],
                               frac_wrong_side=float((r <= 0).mean() if ds.sum() > 0
                                                     else (r >= 0).mean()))
        pairs["%s vs %s" % (a, b)] = dict(
            why=why, arm_a=a, arm_b=b,
            seeds_a=seeds_a, seeds_b=seeds_b,
            paired_over_common_seeds=common_seeds,
            observed_difference=obs,
            complex_level=dict(mean=float(rep.mean()), ci95=[lo, hi],
                               frac_wrong_side=wrong,
                               n_replicates_wrong=int(round(wrong * B)),
                               frac_below_zero=float((rep < 0).mean()),
                               frac_exactly_zero=float((rep == 0).mean()),
                               frac_above_zero=float((rep > 0).mean())),
            family_level=dict(mean=float(frep.mean()), ci95=[flo, fhi],
                              frac_wrong_side=fwrong,
                              n_replicates_wrong=int(round(fwrong * B)),
                              frac_below_zero=float((frep < 0).mean()),
                              frac_exactly_zero=float((frep == 0).mean()),
                              frac_above_zero=float((frep > 0).mean())),
            wrong_side_definition=(
                "replicates NOT strictly on the same side of zero as the observed "
                "difference; when the observed difference is 0 this is 1.0 by "
                "construction and carries no information"),
            per_seed=per_seed)

    for a in arms.values():
        a.pop("_ybar", None)

    # ------------------------------------------------------------ 코호트 F
    import bootstrap_ci_F
    print()
    docF = bootstrap_ci_F.main()
    print()

    doc = dict(
        generated="bootstrap_ci.py",
        success_rule="PPI = DockQ >= 0.49 (MG = ligand RMSD < 2.0 A, secondary)",
        sample_selection=("score_pilot.py keeps ONE row per complex, the best DockQ "
                          "over the 2 diffusion samples and over admissible chain "
                          "assignments. The score files therefore contain exactly one "
                          "row per complex and no further selection was applied here. "
                          "This is best-of-2, not a true top-1 ranked sample."),
        bootstrap=dict(replicates=B, rng_seed=SEED, method="percentile",
                       complex_unit="the 22 complexes, resampled with replacement",
                       family_unit=("the %d sequence-identity families, resampled with "
                                    "replacement; the statistic is the success RATE over "
                                    "the drawn families rescaled to the /22 axis, because "
                                    "families have unequal size" % len(groups))),
        cohort=dict(name="R (residual failures)", n=n, ids=ids),
        families={f: [ids[i] for i in g] for f, g in zip(fam_names, groups)},
        family_threshold=fam["threshold"],
        max_cross_family_identity=fam["max_cross_family_identity"],
        arms=arms, pairs=pairs,
        cohort_F=docF,
        note_on_families=(
            "The paper's '20 of 22 at identity 1.000 + 2 novel' describes cohort F "
            "(Table 4), NOT cohort R which carries Tables 2 and 3. R resolves into %d "
            "sequence-identity families (largest %d of %d), so its family-level "
            "bootstrap is far more informative than F's, whose effective n really is 2."
            % (len(groups), max(len(g) for g in groups), n)))
    OUT_JSON.write_text(json.dumps(doc, ensure_ascii=False, indent=1),
                        encoding="utf-8")

    # ------------------------------------------------------------ 사람이 읽는 표
    L = []
    L.append("복합체 수준 부트스트랩 신뢰구간 — EXP-22 / EXP-23")
    L.append("=" * 96)
    L.append("성공: PPI = DockQ >= 0.49 · 코호트 R = 잔여 실패 %d개 · 복제 %d회 · rng %d"
             % (n, B, SEED))
    L.append("표본 규칙: 채점기가 확산 표본 2개 중 DockQ 최선을 이미 골라 복합체당 1행."
             " 여기서 추가 선택 없음 (best-of-2, 진짜 top-1 아님).")
    L.append("계열: %d개 — %s (계열 간 최대 동일성 %.3f)"
             % (len(groups), ", ".join("%s n=%d" % (f, len(g))
                                       for f, g in zip(fam_names, groups)),
                fam["max_cross_family_identity"]))
    L.append("")
    L.append("[표 A] 팔별 주변 구간 (시드 통합, /%d)" % n)
    L.append("%-19s %-4s %-9s %6s %7s  %-22s %-24s %s"
             % ("팔", "표", "시드", "공표", "관측", "복합체 부트 95%", "계열 부트 95%",
                "출처 파일"))
    L.append("-" * 130)
    for name, a in arms.items():
        pub = "-" if a["published_mean_ppi"] is None else "%.1f" % a["published_mean_ppi"]
        ok = "" if a["reproduces_published"] in (None, True) else "  << 불일치"
        sd = "단일실행" if a["seeds"] == ["None"] else "/".join(a["seeds"])
        L.append("%-19s %-4s %-9s %6s %7.1f  %-22s %-24s %s%s"
                 % (name, a["table"], sd, pub,
                    a["observed_mean_ppi"],
                    fmt(a["pooled_complex"]["mean"], *a["pooled_complex"]["ci95"]),
                    fmt(a["pooled_family"]["mean"], *a["pooled_family"]["ci95"]),
                    a["file_template"], ok))
    L.append("")
    L.append("[표 B] 팔쌍 대응 부트스트랩 — 차이 A - B (같은 복합체를 한 번만 재표집)")
    L.append("%-34s %7s  %-24s %10s  %-24s %10s"
             % ("쌍", "관측차", "복합체 95%", "반대쪽복제", "계열 95%", "반대쪽복제"))
    L.append("-" * 118)
    for k, p in pairs.items():
        L.append("%-34s %7.1f  %-24s %6d/%d  %-24s %6d/%d"
                 % (k, p["observed_difference"],
                    fmt(p["complex_level"]["mean"], *p["complex_level"]["ci95"]),
                    p["complex_level"]["n_replicates_wrong"], B,
                    fmt(p["family_level"]["mean"], *p["family_level"]["ci95"]),
                    p["family_level"]["n_replicates_wrong"], B))
    L.append("")
    L.append("[표 C] 시드별 주변 구간 (복합체 수준)")
    for name, a in arms.items():
        for s, v in a["per_seed"].items():
            L.append("  %-19s s%-4s PPI %2d/%d  복합체 %-20s 계열 %-22s"
                     % (name, s, v["observed_ppi"], n,
                        fmt(v["complex_boot_mean"], *v["complex_ci"]),
                        fmt(v["family_boot_mean"], *v["family_ci"])))
    L.append("")
    L.append("=" * 96)
    L.append("[표 D] 코호트 F (논문 Table 4, 공급기 계열) — 계열이 진짜로 20 + 2 인 경우")
    L.append("표본 규칙: protein_iptm 으로 표본 2개 중 하나를 고름 (analyse_e19.py 와 동일)."
             " R 의 best-of-2 와 다르므로 절대값을 서로 비교하지 말 것.")
    L.append("계열: %s (계열 간 최대 동일성 %.3f)"
             % (", ".join("%s n=%d" % (k, len(v))
                          for k, v in docF["families"].items()),
                docF["max_cross_family_identity"]))
    L.append("%-12s %-9s %-14s %-22s %-24s"
             % ("팔", "시드", "논문(지지층20)", "복합체 부트 95% (/22)", "계열 부트 95% (/22)"))
    L.append("-" * 96)
    for a, v in docF["arms"].items():
        L.append("%-12s %-9s %-14s %-22s %-24s%s"
                 % (a, "/".join(v["seeds"]),
                    "/".join(str(x) for x in (v["published_supported_stratum"] or [])),
                    fmt(v["pooled_complex"]["mean"], *v["pooled_complex"]["ci95"]),
                    fmt(v["pooled_family"]["mean"], *v["pooled_family"]["ci95"]),
                    "" if v["reproduces_published"] else "  << 불일치"))
    L.append("")
    L.append("[표 E] 코호트 F · 대응 부트스트랩")
    L.append("%-30s %7s  %-24s %10s  %-24s %10s"
             % ("쌍", "관측차", "복합체 95%", "반대쪽복제", "계열 95%", "반대쪽복제"))
    L.append("-" * 114)
    for k, p in docF["pairs"].items():
        L.append("%-30s %7.1f  %-24s %6d/%d  %-24s %6d/%d"
                 % (k, p["observed_difference"],
                    fmt(p["complex_level"]["mean"], *p["complex_level"]["ci95"]),
                    p["complex_level"]["n_replicates_wrong"], B,
                    fmt(p["family_level"]["mean"], *p["family_level"]["ci95"]),
                    p["family_level"]["n_replicates_wrong"], B))
    L.append("")
    L.append("주의 1 — 계열 부트스트랩의 유효 표본은 코호트 R 에서 %d 계열(최대 %d/%d), "
             "코호트 F 에서 **2 계열**(20 + 2)이다. F 에서는 복제의 25%%가 신규 2개만 "
             "뽑으므로 어떤 팔의 차이든 구간이 0 을 포함한다. 넓은 것이 아니라 "
             "정보가 없는 것이고, 그것이 정직한 상한이다."
             % (len(groups), max(len(g) for g in groups), n))
    L.append("주의 2 — Table 2 의 unconstrained / pocket / 3 contacts, Table 3 의 "
             "displaced 5-10A / 25-40A / GT 3 pairs 는 **시드 하나(17)** 로만 돌았다. "
             "논문 캡션의 '세 시드 평균' 은 이 행들에는 해당하지 않는다.")
    L.append("주의 3 — 코호트 R 의 채점기는 확산 표본 2개 중 DockQ 최선을 취한다. "
             "논문 본문의 'single top-ranked sample' 서술과 어긋나며, 모든 팔에 "
             "똑같이 적용되므로 팔 사이 비교는 유효하지만 절대값은 낙관적이다.")
    OUT_TXT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print("\n-> %s\n-> %s" % (OUT_JSON, OUT_TXT))


if __name__ == "__main__":
    main()

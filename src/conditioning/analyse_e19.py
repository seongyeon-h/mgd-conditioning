#!/usr/bin/env python
"""EXP-19 readout · does draft2 §8's headline table survive seed replication?

WHY
  §9 (EXP-17) established the rule "report structure-level counts over >= 3 seeds",
  and §8's entire table was run at `--seed 17` alone.  This recomputes every arm
  over three seeds and applies the pre-registered decision rules verbatim.

⭐ PRE-REGISTERED — fixed before seeds 7 and 8 existed; see run_e19.sh for the
   full text.  Seed-17 values in parentheses.
     H1  loc9 - pred_top9        PPI  (+15)  PASS >= +10 in all 3 seeds
     H2  pred_top3 - pred_top9   PPI  (+13)  PASS >= +7  in all 3 seeds
     H3  retr_flat - retr_top3   MG   (+6)   PASS >= +3 in all 3 AND mean >= +4
         🔴 the PPI margin (+1) is pre-declared noise; no PPI claim either way.
     H4  loc9 >= gtA_predB - 1 on the COMMON 20 complexes, all 3 seeds
         (§8.4 compares loc9 20/22 against the oracle's 20/20, but the oracle arm
          never ran 8VL9/8VLB — the two complexes where retrieval fails.  This
          restriction closes that denominator hole.)

  Reporting rule: every margin is printed with the seed spread (max-min) beside it,
  per the project convention that an effect is quoted with its denominator.

READOUT (identical to §8: this is why the arms are comparable)
  PPI = DockQ >= 0.49 ; MG = ligand RMSD < 2.0 A ; 2 diffusion samples selected by
  `protein_iptm`.  Consumes the `_score_<arm>_m<i>.jsonl` files that
  scripts_cache/analyse_e16.py writes, so both readouts share one scorer.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
from collections import defaultdict
from pathlib import Path

ARMS = ["retr_top3", "retr_flat", "pred_top3", "pred_top9", "loc9", "gtA_predB"]
PPI_T, MG_T = 0.49, 2.0


def read_scores(flat: Path, arm: str, samples: int = 2) -> dict[int, dict]:
    per = {}
    for i in range(samples):
        p = flat / f"_score_{arm}_m{i}.jsonl"
        if p.exists():
            per[i] = {r["complex_id"]: r for r in
                      (json.loads(l) for l in p.open(encoding="utf-8"))}
    return per


def read_conf(flat: Path, arm: str) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = defaultdict(dict)
    for f in glob.glob(str(flat / arm / "*" / "confidence_*_model_*.json")):
        b = os.path.basename(f)
        cid = b.split("confidence_")[1].rsplit("_model_", 1)[0]
        m = int(b.rsplit("_model_", 1)[1].split(".")[0])
        try:
            out[cid][m] = json.load(open(f))["protein_iptm"]
        except Exception:
            pass
    return out


def tally(per, conf, subset=None) -> tuple[int, int, int, int]:
    """-> (ppi, mg, n, n_lig) after protein_iptm selection over samples."""
    ids = sorted(set().union(*[set(v) for v in per.values()])) if per else []
    if subset is not None:
        ids = [c for c in ids if c in subset]
    ppi = mg = n_lig = 0
    for cid in ids:
        cand = [(i, per[i][cid]) for i in per if cid in per[i]]
        if not cand:
            continue
        # -1 default: an arm whose confidence json is missing falls back to sample 0
        best = max(cand, key=lambda t: conf.get(cid, {}).get(t[0], -1))[1]
        ppi += int(best["dockq"] >= PPI_T)
        if best.get("lig_rmsd") is not None:
            n_lig += 1
            mg += int(best["lig_rmsd"] < MG_T)
    return ppi, mg, len(ids), n_lig


def verdict(name: str, margins: dict[int, int], pass_all: int,
            partial_all: int | None = None, mean_pass: float | None = None) -> str:
    vals = list(margins.values())
    lo, hi = min(vals), max(vals)
    mean = st.mean(vals)
    ok_pass = all(v >= pass_all for v in vals) and (mean_pass is None or mean >= mean_pass)
    if ok_pass:
        v = "PASS"
    elif partial_all is not None and all(v >= partial_all for v in vals):
        v = "PARTIAL"
    else:
        v = "FAIL"
    detail = " · ".join(f"s{s}:{m:+d}" for s, m in sorted(margins.items()))
    return (f"  {name:38s} {v:7s}  {detail}   평균 {mean:+.1f} · "
            f"씨드폭 {hi - lo}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed-flat", nargs="+", required=True,
                    help="SEED=FLATDIR, e.g. 17=data/v17_e18s_flat 7=data/e19_s7_flat")
    ap.add_argument("--out", type=Path, default=Path("data/e19_summary.json"))
    args = ap.parse_args()

    # a seed may need several flat dirs (seed 17's arms live in three older runs)
    flats: dict[int, list[Path]] = defaultdict(list)
    for spec in args.seed_flat:
        s, d = spec.split("=", 1)
        flats[int(s)].append(Path(d))

    rows: dict[int, dict[str, dict]] = defaultdict(dict)
    for seed, dirs in sorted(flats.items()):
        for arm in ARMS:
            per, conf = {}, {}
            for d in dirs:
                p = read_scores(d, arm)
                if p:
                    per, conf = p, read_conf(d, arm)
                    break
            if not per:
                continue
            rows[seed][arm] = dict(per=per, conf=conf)

    # the common-20 subset is defined by the ceiling arm itself, not hardcoded
    common = None
    for seed in rows:
        if "gtA_predB" in rows[seed]:
            g = rows[seed]["gtA_predB"]
            common = set().union(*[set(v) for v in g["per"].values()])
            break
    if common is None:
        print("⚠️ gtA_predB 팔이 없다 — H4 를 판정할 수 없고 공통 부분집합도 정의되지 않는다")

    table: dict[str, dict] = {}
    print("=== 팔 × 씨드 · PPI(DockQ>=0.49) / MG(리간드<2.0 A) ===")
    print("%-11s %-28s %s" % ("arm", "전체 (n=22, 천장은 20)", "공통 20개 (8BU*)"))
    for arm in ARMS:
        cells_full, cells_sub = [], []
        for seed in sorted(rows):
            if arm not in rows[seed]:
                cells_full.append("   -    ")
                cells_sub.append("   -    ")
                continue
            r = rows[seed][arm]
            ppi, mg, n, nl = tally(r["per"], r["conf"])
            if common is None:
                # no ceiling arm -> the subset is undefined; never silently show
                # the full numbers in the subset column
                p2 = m2 = n2 = nl2 = None
                cells_sub.append("   -    ")
            else:
                p2, m2, n2, nl2 = tally(r["per"], r["conf"], common)
                cells_sub.append(f"{p2:2d}/{n2:<2d} {m2:2d}/{nl2:<2d}")
            table[f"{arm}@{seed}"] = dict(seed=seed, arm=arm, n=n, ppi=ppi, mg=mg,
                                          n_lig=nl, n20=n2, ppi20=p2, mg20=m2)
            cells_full.append(f"{ppi:2d}/{n:<2d} {mg:2d}/{nl:<2d}")
        print("%-11s %s   %s" % (arm, "  ".join(cells_full), "  ".join(cells_sub)))
    print("      (씨드 순서: %s)" % ", ".join(str(s) for s in sorted(rows)))

    def marg(a: str, b: str, key: str, sub: bool) -> dict[int, int]:
        k = (key + "20") if sub else key
        out = {}
        for seed in sorted(rows):
            ra, rb = table.get(f"{a}@{seed}"), table.get(f"{b}@{seed}")
            if ra and rb:
                out[seed] = ra[k] - rb[k]
        return out

    print("\n=== 사전등록 판정 (run_e19.sh 에 결과 이전에 고정) ===")
    lines = []
    h1 = marg("loc9", "pred_top9", "ppi", False)
    if h1:
        lines.append(verdict("H1 loc9−pred_top9 (PPI)", h1, 10, 5))
    h2 = marg("pred_top3", "pred_top9", "ppi", False)
    if h2:
        lines.append(verdict("H2 pred_top3−pred_top9 (PPI)", h2, 7, 1))
    h3 = marg("retr_flat", "retr_top3", "mg", False)
    if h3:
        lines.append(verdict("H3 retr_flat−retr_top3 (MG)", h3, 3, 2, mean_pass=4.0))
    h4 = marg("loc9", "gtA_predB", "ppi", True)
    if h4:
        lines.append(verdict("H4 loc9−천장 (PPI, 공통 20)", h4, -1))
    print("\n".join(lines) if lines else "  판정 불가 — 데이터 부족")

    h3p = marg("retr_flat", "retr_top3", "ppi", False)
    if h3p:
        print("\n  [H3 참고] PPI 마진 %s — 사전 선언대로 잡음으로 간주하고 주장하지 않는다"
              % (" · ".join(f"s{s}:{m:+d}" for s, m in sorted(h3p.items()))))

    args.out.write_text(json.dumps(
        dict(cells=table, seeds=sorted(rows),
             common_20=sorted(common) if common else None,
             margins=dict(H1=h1, H2=h2, H3_mg=h3, H3_ppi=h3p, H4_20=h4)),
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()

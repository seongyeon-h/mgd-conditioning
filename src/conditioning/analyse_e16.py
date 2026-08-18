#!/usr/bin/env python
"""EXP-16 readout · the precision -> performance transfer function per constraint form.

WHAT THIS DECIDES
  The weak-side supply gap is 7x (best probe on `z` reaches precision@9 0.111, the
  constraint needs 0.80).  But 0.80 was measured with boltz's `pocket:` form, which
  asserts the ligand is within max_distance of EVERY listed residue, so one wrong
  residue demands an impossible geometry.  This sweep corrupts a known-good pocket
  to controlled precision and pushes it through three forms, so the output is a
  SPEC: how precise must a weak-side predictor be, under which form.

⭐ PRE-REGISTERED (published before the run: Notion EXP-16, and the docstring of
   scripts_cache/build_precision_sweep.py)
  H1 cliff      dense6 drops sharply between p=1.0 and p=0.6
  H2 sparsity   sparse6 >= dense6 at p=1.0 but < dense6 at p=0.4;
                CROSSOVER PREDICTED BETWEEN p=0.6 AND p=0.4
  H3 tolerance  dense12 < dense6 at p=1.0 but > dense6 at p<=0.6;
                CROSSOVER PREDICTED BETWEEN p=0.8 AND p=0.6
  DECISION      required precision of a form := the lowest p at which it still
                reaches >= 50% of that form's OWN p=1.0 PPI count.
                any form <= 0.5  -> the spec drops from 0.80 and the supply lanes
                                    become tractable
                all forms >= 0.8 -> the constraint form is not the bottleneck

REFERENCE POINTS ALREADY MEASURED ON THE SAME 20 COMPLEXES, SAME CONDITIONS
  floor    no constraint (oracle `ctl`)                     PPI  0/20
  ceiling  GT weak side + predicted strong (`gtA_predB`)    PPI 20/20
  so a cell's PPI count is directly interpretable on a pinned 0-20 scale.

Readout per cell: 2 diffusion samples selected by `protein_iptm` (EXP-17 measured
that a single sample carries ~+-11 pp of binomial noise on this family), plus the
per-sample means so the selector is not doing hidden work.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import statistics as st
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

FORMS = ["dense6", "sparse6", "dense12"]
# EXP-18-S reuses this readout; its cells are arms with no precision level
ARMS_E18S = ["retr_top3", "retr_top5", "retr_flat"]


def flatten(src: Path, dst: Path) -> dict[str, list[str]]:
    """e16_out/<shard>/boltz_results_*/predictions/<cell>__<cid>/ -> dst/<cell>/<cid>/"""
    if dst.exists():
        shutil.rmtree(dst)
    cells: dict[str, list[str]] = defaultdict(list)
    for d in src.glob("*/boltz_results_*/predictions/*"):
        if not d.is_dir() or "__" not in d.name:
            continue
        cell, cid = d.name.split("__", 1)
        out = dst / cell / cid
        out.mkdir(parents=True, exist_ok=True)
        for f in d.iterdir():
            # rename <cell>__<cid>_model_N.* -> <cid>_model_N.*
            shutil.copy2(f, out / f.name.replace(f"{cell}__", ""))
        cells[cell].append(cid)
    return cells


def score(preds: Path, jsonl: Path, out: Path, idx: int, scorer: Path) -> bool:
    r = subprocess.run([sys.executable, str(scorer), "--preds", str(preds),
                        "--jsonl", str(jsonl), "--model-index", str(idx),
                        "--out", str(out)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print("   채점 실패:", r.stderr.strip().splitlines()[-1:] or r.stdout[-200:])
        return False
    return True


def read(p: Path) -> dict:
    if not p.exists():
        return {}
    return {r["complex_id"]: r for r in
            (json.loads(l) for l in p.open(encoding="utf-8"))}


def conf(cell_dir: Path) -> dict:
    out: dict[str, dict[int, float]] = defaultdict(dict)
    for f in glob.glob(str(cell_dir / "*" / "confidence_*_model_*.json")):
        b = os.path.basename(f)
        cid = b.split("confidence_")[1].rsplit("_model_", 1)[0]
        m = int(b.rsplit("_model_", 1)[1].split(".")[0])
        try:
            out[cid][m] = json.load(open(f))["protein_iptm"]
        except Exception:
            pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=Path("data/e16_out"))
    ap.add_argument("--flat", type=Path, default=Path("data/e16_flat"))
    ap.add_argument("--jsonl", type=Path,
                    default=Path("data/boltz_cache_input/cache_list.jsonl"))
    ap.add_argument("--scorer", type=Path, default=Path("scripts_cache/score_pilot.py"))
    ap.add_argument("--stats", type=Path, default=Path("data/e16/sweep_stats.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/e16_summary.json"))
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--ppi", type=float, default=0.49)
    ap.add_argument("--mg", type=float, default=2.0)
    ap.add_argument("--ceiling", type=int, default=20, help="gtA_predB PPI on 8BU*")
    ap.add_argument("--floor", type=int, default=0, help="no-constraint PPI on 8BU*")
    ap.add_argument("--skip-flatten", action="store_true")
    ap.add_argument("--forms", nargs="+", default=None,
                    help="cell prefixes to tabulate; default = the EXP-16 three forms")
    ap.add_argument("--no-levels", action="store_true",
                    help="cell names carry no _p<level> suffix (EXP-18-S arms)")
    args = ap.parse_args()

    if not args.skip_flatten:
        cells = flatten(args.src, args.flat)
        print("셀 %d개 · 예측 %d개" % (len(cells), sum(len(v) for v in cells.values())))
    cell_dirs = sorted(p for p in args.flat.iterdir() if p.is_dir())

    realized = defaultdict(list)
    if args.stats.exists():
        for l in args.stats.open(encoding="utf-8"):
            s = json.loads(l)
            realized[(s["form"], round(s["level"], 1))].append(s["realized_precision"])

    rows = {}
    for cd in cell_dirs:
        per = {}
        for i in range(args.samples):
            o = cd.parent / f"_score_{cd.name}_m{i}.jsonl"
            if score(cd, args.jsonl, o, i, args.scorer):
                per[i] = read(o)
        if not per:
            continue
        C = conf(cd)
        ids = sorted(set().union(*[set(v) for v in per.values()]))
        sel_ppi = sel_mg = 0
        n_lig = 0
        per_sample = {i: [0, 0, 0] for i in per}
        for cid in ids:
            cand = [(i, per[i][cid]) for i in per if cid in per[i]]
            if not cand:
                continue
            for i, r in cand:
                per_sample[i][0] += int(r["dockq"] >= args.ppi)
                if r.get("lig_rmsd") is not None:
                    per_sample[i][1] += int(r["lig_rmsd"] < args.mg)
                    per_sample[i][2] += 1
            best = max(cand, key=lambda t: C.get(cid, {}).get(t[0], -1))[1]
            sel_ppi += int(best["dockq"] >= args.ppi)
            if best.get("lig_rmsd") is not None:
                n_lig += 1
                sel_mg += int(best["lig_rmsd"] < args.mg)
        if args.no_levels or "_p" not in cd.name:
            form, lvl = cd.name, 1.0
        else:
            form, lvl = cd.name.rsplit("_p", 1)
        rows[cd.name] = dict(form=form, level=float(lvl), n=len(ids),
                             ppi=sel_ppi, mg=sel_mg, n_lig=n_lig,
                             per_sample={str(i): v for i, v in per_sample.items()},
                             realized=(round(st.median(realized[(form, round(float(lvl), 1))]), 3)
                                       if realized.get((form, round(float(lvl), 1))) else None))

    forms = args.forms or (ARMS_E18S if args.no_levels else FORMS)
    levels = sorted({r["level"] for r in rows.values()}, reverse=True)
    print("\n=== 전달함수: PPI / 20 (2샘플 protein_iptm 선택) ===")
    print("%-9s" % "form" + "".join("   p*=%.1f" % l for l in levels))
    for f in forms:
        line = "%-9s" % f
        for l in levels:
            r = rows.get(f if args.no_levels else f"{f}_p{l:.1f}")
            line += "   %5s " % (f"{r['ppi']}/{r['n']}" if r else "-")
        print(line)
    print("\n=== MG (<2 A) ===")
    print("%-9s" % "form" + "".join("   p*=%.1f" % l for l in levels))
    for f in forms:
        line = "%-9s" % f
        for l in levels:
            r = rows.get(f if args.no_levels else f"{f}_p{l:.1f}")
            line += "   %5s " % (f"{r['mg']}/{r['n_lig']}" if r else "-")
        print(line)

    print("\n=== 사전등록 판정 ===")
    print("바닥(제약 없음) PPI %d/20 · 천장(정답 약한쪽) PPI %d/20"
          % (args.floor, args.ceiling))
    required = {}
    for f in forms:
        base = rows.get(f if args.no_levels else f"{f}_p1.0")
        if not base or base["ppi"] == 0:
            print("  %-9s p=1.0에서 %s → 요구 정밀도 판정 불가"
                  % (f, "데이터 없음" if not base else "PPI 0"))
            required[f] = None
            continue
        half = base["ppi"] / 2.0
        got = None
        for l in levels:
            r = rows.get(f if args.no_levels else f"{f}_p{l:.1f}")
            if r and r["ppi"] >= half:
                got = l
        required[f] = got
        print("  %-9s p=1.0 PPI %d/%d · 절반 문턱 %.1f → 요구 정밀도 %s"
              % (f, base["ppi"], base["n"], half,
                 ("%.1f" % got) if got is not None else "미달"))
    ok = [f for f, v in required.items() if v is not None and v <= 0.5]
    print()
    if ok:
        print("⭐ 판정: %s 이(가) 요구 정밀도 <= 0.5 → 규격이 0.80에서 내려간다."
              % ", ".join(ok))
        print("   공급 레인(검색/예측기)이 손닿는 과제가 된다.")
    else:
        print("판정: 어떤 형식도 0.5 이하로 내려가지 않는다 → 제약 형식은 병목이 아니다.")
        print("   공급 쪽이 스스로 높은 정밀도를 달성해야 한다.")

    args.out.write_text(json.dumps(dict(cells=rows, required=required,
                                        floor=args.floor, ceiling=args.ceiling),
                                   indent=1), encoding="utf-8")
    print("-> %s" % args.out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""EXP-22 (E-B) 판정기 · 강제된 접촉 제약이 무엇을 바꾸었는가.

세 가지를 한 표에 놓는다. 앞의 둘은 **정답 구조 없이** 계산된다.

  1. 충족률   제약이 지정한 잔기 쌍이 실제로 그 거리 안에 들어왔는가.
              force=False 인 기존 팔에서는 0.00 이었다. 이것이 1 차 지표다.
  2. 손상     자문에서 지적한 곁사슬 충돌. 사슬 간 중원자 쌍이 2.2 A 미만인 개수와,
              사슬 자체의 접힘(서열 매칭 후 5 A 이내 비율)이 무너지지 않았는가.
              🔴 접힘은 반드시 **서열**로 등재 사슬을 짝지어야 한다. 체인 ID 로 짝지으면
              사본이 여럿인 구조에서 가짜 '접힘 실패' 가 나온다.
  3. 결과     DockQ.

판독
  충족 오름 + DockQ 오름                -> 채널이 약했을 뿐이다. force 가 답이다.
  충족 오름 + DockQ 바닥 + 손상 있음     -> 충돌이다. 완화판(8 A)으로 간다.
  충족 오름 + DockQ 바닥 + 손상 없음     -> GT 접촉쌍 3개는 강제해도 정보가 부족하다.
                                          쌍의 개수/배치를 바꾸는 E-C 로 간다.
  충족 그대로                            -> 퍼텐셜이 이 경로에 닿지 않는다. 코드로.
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
from fold_quality import kabsch_rmsd, pair_chain      # noqa: E402

CLASH = 2.2


def contact_pairs(yaml_path: Path):
    """(chain1, res1, chain2, res2, max_distance, force) 목록."""
    txt = yaml_path.read_text(encoding="utf-8")
    out = []
    for blk in re.findall(
            r"-\s*contact:\s*\n\s*token1:\s*\[\s*(\w+)\s*,\s*(\d+)\s*\]\s*\n"
            r"\s*token2:\s*\[\s*(\w+)\s*,\s*(\d+)\s*\]\s*\n"
            r"\s*max_distance:\s*([\d.]+)((?:\s*\n\s*force:\s*\w+)?)", txt):
        out.append((blk[0], int(blk[1]), blk[2], int(blk[3]), float(blk[4]),
                    "true" in blk[5].lower()))
    return out


def measure(cid, yaml_dir: Path, pred_dir: Path, rows):
    y = yaml_dir / ("%s.yaml" % cid)
    p = sorted((pred_dir / cid).glob("%s_model_0.cif" % cid))
    if not y.exists() or not p:
        return None
    prd, _ = load_struct(p[0])
    prs = contact_pairs(y)

    # 1. 충족률 (주문한 거리 그대로, 그리고 8 A 완화 기준 둘 다)
    d_ord, d_rel, dd = [], [], []
    for c1, i1, c2, i2, mx, _f in prs:
        if c1 not in prd or c2 not in prd:
            continue
        a = np.asarray(prd[c1]["rep"], float)
        b = np.asarray(prd[c2]["rep"], float)
        x, z = i1 - 1, i2 - 1
        if not (0 <= x < len(a) and 0 <= z < len(b)):
            continue
        if not (np.isfinite(a[x]).all() and np.isfinite(b[z]).all()):
            continue
        d = float(np.linalg.norm(a[x] - b[z]))
        dd.append(d)
        d_ord.append(d <= mx)
        d_rel.append(d <= 8.0)
    if not dd:
        return None

    # 2. 손상 — 사슬 간 중원자 충돌
    chs = [e["protein"]["id"] for e in rows[cid]["sequences"]
           if "protein" in e and e["protein"]["id"] in prd]
    n_clash = 0
    if len(chs) == 2:
        A = np.concatenate([np.asarray(x, float) for x in prd[chs[0]]["res_atoms"]
                            if x is not None and len(x)])
        B = np.concatenate([np.asarray(x, float) for x in prd[chs[1]]["res_atoms"]
                            if x is not None and len(x)])
        for i in range(0, len(A), 2000):
            n_clash += int((np.linalg.norm(A[i:i + 2000, None, :] - B[None, :, :],
                                           axis=-1) < CLASH).sum())

    # 2b. 접힘 — 서열로 등재 사슬을 짝지어 잰다
    worst = None
    try:
        natp, _ = load_struct(Path("data") / rows[cid]["structure_path"])
        vals = []
        for ch in chs:
            ps = "".join(prd[ch]["seq"])
            best = None
            for nch, dd2 in natp.items():
                ns = "".join(dd2["seq"])
                if len(ns) < 20:
                    continue
                i_n, i_p = pair_chain(ns, ps)
                cov = len(i_n) / max(1, min(len(ns), len(ps)))
                if best is None or cov > best[0]:
                    best = (cov, nch, i_n, i_p)
            if best is None or best[0] < 0.8:
                continue
            _, nch, i_n, i_p = best
            N = np.asarray(natp[nch]["rep"], float)[i_n]
            P = np.asarray(prd[ch]["rep"], float)[i_p]
            m = np.isfinite(N).all(1) & np.isfinite(P).all(1)
            if m.sum() < 20:
                continue
            _, Pr, Qc = kabsch_rmsd(P[m], N[m])
            vals.append(float((np.linalg.norm(Pr - Qc, axis=1) < 5.0).mean()))
        worst = min(vals) if vals else None
    except Exception:                                            # noqa: BLE001
        worst = None

    return dict(sat=float(np.mean(d_ord)), sat8=float(np.mean(d_rel)),
                dist=float(np.median(dd)), clash=n_clash, fold=worst,
                n=len(dd), forced=any(f for *_, f in prs))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path,
                    default=Path("data/boltz_cache_input/cache_list.jsonl"))
    ap.add_argument("--ids", type=Path, default=Path("data/_unrescued.txt"))
    ap.add_argument("--seed", default="17")
    ap.add_argument("--arms", default="b1,b2,b4")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rows = {r["complex_id"]: r for r in
            (json.loads(l) for l in args.rows.open(encoding="utf-8"))}
    ids = [l.strip() for l in args.ids.read_text().split() if l.strip()]

    sources = [("contact_true(기존)", Path("data/oracle/contact_true"),
                Path("data/orc_flat/contact_true"),
                Path("data/orc_score_contact_true.jsonl"))]
    for a in args.arms.split(","):
        sources.append((a, Path("data/frc/%s" % a),
                        Path("data/frc_flat/s%s/%s" % (args.seed, a)),
                        Path("data/frc_score_s%s_%s.jsonl" % (args.seed, a))))

    print("E-B 판정 · 시드 %s · 대상 %d개" % (args.seed, len(ids)))
    print("%-18s %6s %6s %7s %7s %6s %7s %5s"
          % ("팔", "충족", "충족8A", "쌍거리", "충돌수", "접힘", "DockQ", "PPI"))
    summary = {}
    for name, ydir, pdir, sfile in sources:
        recs = [measure(c, ydir, pdir, rows) for c in ids]
        recs = [r for r in recs if r]
        if not recs:
            print("%-18s 자료 없음" % name)
            continue
        sc = {}
        if sfile.exists():
            sc = {r["complex_id"]: r for r in
                  (json.loads(l) for l in sfile.open(encoding="utf-8"))}
        dq = [sc[c]["dockq"] for c in ids if c in sc]
        folds = [r["fold"] for r in recs if r["fold"] is not None]
        row = dict(sat=st.median(r["sat"] for r in recs),
                   sat8=st.median(r["sat8"] for r in recs),
                   dist=st.median(r["dist"] for r in recs),
                   clash=st.median(r["clash"] for r in recs),
                   fold=st.median(folds) if folds else float("nan"),
                   dockq=st.median(dq) if dq else float("nan"),
                   ppi=sum(1 for v in dq if v >= 0.49), n=len(recs))
        summary[name] = row
        print("%-18s %6.2f %6.2f %7.1f %7.0f %6.2f %7.3f %5d"
              % (name, row["sat"], row["sat8"], row["dist"], row["clash"],
                 row["fold"], row["dockq"], row["ppi"]))

    base = summary.get("contact_true(기존)")
    b1 = summary.get("b1")
    if base and b1:
        print()
        print("판정 (b1 대 기존):")
        print("  충족 %.2f -> %.2f · 쌍거리 %.1f -> %.1f A · 충돌 %.0f -> %.0f · "
              "접힘 %.2f -> %.2f · DockQ %.3f -> %.3f"
              % (base["sat"], b1["sat"], base["dist"], b1["dist"],
                 base["clash"], b1["clash"], base["fold"], b1["fold"],
                 base["dockq"], b1["dockq"]))
        harmed = (b1["clash"] > base["clash"] * 2 + 5) or (b1["fold"] < base["fold"] - 0.1)
        if b1["sat"] < 0.3:
            verdict = "NOREACH"
        elif b1["dockq"] > 0.15 or b1["ppi"] > 0:
            verdict = "WORKS"
        elif harmed:
            verdict = "CLASH"
        else:
            verdict = "INSUFFICIENT"
        print("  VERDICT=%s" % verdict)
        if args.out:
            args.out.write_text(json.dumps(
                dict(verdict=verdict, summary=summary), ensure_ascii=False, indent=1),
                encoding="utf-8")


if __name__ == "__main__":
    main()

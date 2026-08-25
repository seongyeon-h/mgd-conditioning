#!/usr/bin/env python3
"""E-M2 판독 — 리간드 원자 앵커가 배치를 고치는가.

사전등록(docs/mg_axis_log.md 2절):
  MG 가 기저 대비 +8 이상  -> 통로 확립
  +3 이하                -> 앵커로도 안 된다
  **앵커 충족률을 반드시 함께 본다** -- 안 올랐는데 MG 만 올랐으면 우연이다
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts_cache")
from random_null import build_chains, load_atoms  # noqa: E402

CON = re.compile(r"-\s*contact:\s*\n\s*token1:\s*\[(\w+),\s*([^\]]+)\]\s*\n"
                 r"\s*token2:\s*\[(\w+),\s*(\d+)\]\s*\n\s*max_distance:\s*([\d.]+)")

pdb_of = lambda c: re.sub(r"^(MGBENCH|NEWPDB|MGD)_", "", c).split("_")[0].upper()


def load(f):
    p = "data/%s.jsonl" % f
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return None
    d = {}
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        d[pdb_of(r["complex_id"])] = r
    return d


def anchor_sat(yaml_path, cif_path):
    """YAML 의 (리간드 원자, 사슬, 잔기) 를 예측에서 그대로 잰다. 정답 불필요."""
    cons = CON.findall(Path(yaml_path).read_text(encoding="utf-8"))
    if not cons:
        return None
    at = load_atoms(Path(cif_path))
    ch = build_chains(at, min_res=5)
    res = {}
    for cid, c in ch.items():
        k = sorted(c.keys(), key=lambda s: int(s))
        res[c[k[0]]["auth_asym"]] = {i + 1: np.asarray(c[x]["atoms"], float)
                                     for i, x in enumerate(k)}
    lig = {}
    for a in at:
        if a["seq"] != ".":
            continue
        lig.setdefault(a["auth_asym"], {})[a["atom"]] = np.asarray(a["xyz"], float)
    d = []
    for c1, a1, c2, i2, md in cons:
        a1 = a1.strip()
        L = None
        for v in lig.values():
            if a1 in v:
                L = v[a1]; break
        R = res.get(c2, {}).get(int(i2))
        if L is None or R is None:
            continue
        d.append((float(np.sqrt(((R - L[None, :]) ** 2).sum(1)).min()), float(md)))
    if not d:
        return None
    return sum(1 for x, m in d if x <= m) / len(d), float(np.median([x for x, _ in d]))


def main():
    base = load("m88_score_s17_m88c")
    arm = load("m88a_score_s17")
    if base is None or arm is None:
        print("채점 파일이 아직 없다"); return
    ids = sorted(set(base) & set(arm))
    ydir = Path("data/m88_arms/m88a")
    pdir = Path("data/m88a_flat/s17/m88a")

    rows = []
    for p in ids:
        a, b = base[p], arm[p]
        if a.get("lig_rmsd") is None or b.get("lig_rmsd") is None:
            continue
        sat = None
        y = ydir / ("MGBENCH_%s.yaml" % p)
        d = pdir / ("MGBENCH_%s" % p)
        if y.exists() and d.is_dir():
            cifs = sorted(d.glob("*.cif"))
            if cifs:
                s = anchor_sat(y, cifs[0])
                if s:
                    sat = s
        rows.append(dict(pdb=p, la=float(a["lig_rmsd"]), lb=float(b["lig_rmsd"]),
                         qa=float(a.get("dockq") or 0), qb=float(b.get("dockq") or 0),
                         sat=sat[0] if sat else None, med=sat[1] if sat else None))

    la = np.array([r["la"] for r in rows]); lb = np.array([r["lb"] for r in rows])
    qa = np.array([r["qa"] for r in rows]); qb = np.array([r["qb"] for r in rows])
    print("짝지은 n=%d" % len(rows))
    print("  MG   m88c %2d  ->  m88a %2d   (%+d)"
          % ((la < 2).sum(), (lb < 2).sum(), (lb < 2).sum() - (la < 2).sum()))
    print("  PPI  m88c %2d  ->  m88a %2d   (%+d)"
          % ((qa >= .49).sum(), (qb >= .49).sum(), (qb >= .49).sum() - (qa >= .49).sum()))
    print("  lig_rmsd 중앙 %.2f -> %.2f A" % (np.median(la), np.median(lb)))

    rng = np.random.default_rng(0)
    d = (lb < 2).astype(int) - (la < 2).astype(int)
    bs = [d[rng.integers(0, len(d), len(d))].sum() for _ in range(10000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print("  MG 차이 부트스트랩 %+d  95%% CI [%+.0f, %+.0f]  %s"
          % (d.sum(), lo, hi, "유의" if (lo > 0) == (hi > 0) else "유의하지 않음"))
    print("  새로 통과 %d, 잃음 %d" % ((d > 0).sum(), (d < 0).sum()))

    S = [r["sat"] for r in rows if r["sat"] is not None]
    M = [r["med"] for r in rows if r["med"] is not None]
    if S:
        print("\n  앵커 충족률 중앙 %.2f  (n=%d)   실측 거리 중앙 %.1f A"
              % (np.median(S), len(S), np.median(M)))
        hi_s = [r for r in rows if r["sat"] is not None and r["sat"] >= 0.6]
        lo_s = [r for r in rows if r["sat"] is not None and r["sat"] < 0.6]
        for nm, g in (("충족 >=0.6", hi_s), ("충족 <0.6", lo_s)):
            if not g:
                continue
            print("    %-12s n=%2d  MG %2d/%2d  lig 중앙 %.2f A"
                  % (nm, len(g), sum(1 for r in g if r["lb"] < 2), len(g),
                     np.median([r["lb"] for r in g])))
    print("\n  사전등록:", "통로 확립 (+8 이상)" if d.sum() >= 8 else
          ("앵커로도 안 된다 (+3 이하)" if d.sum() <= 3 else "중간 (4~7) — 씨드 복제 필요"))
    json.dump(rows, open("data/_m88a_read.json", "w"), indent=1)


if __name__ == "__main__":
    main()

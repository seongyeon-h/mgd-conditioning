#!/usr/bin/env python3
"""E-M3 판독 — 리간드 앵커 채널의 공급자 요건.

기저 m88c(앵커 없음) -> m88a(오라클 6쌍/사슬 @5 A) 가 +13 이었다.
세 열화가 그 이득을 얼마나 유지하는가.

  k1   사슬당 1쌍            개수 요건
  far  잔기를 8~15 A 옮김    위치 정확도 요건  <- 이것이 관건
  w10  같은 6쌍, 10 A        거리 요건

사전등록(docs/mg_axis_log.md 3절): 이득의 절반(+7) 이상 유지면 그 축은 느슨해도 된다.
far 가 무너지면(+3 이하) 앵커는 정밀한 위치를 요구하고, 값싼 공급자는 없다.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts_cache")
from read_m88a import anchor_sat  # noqa: E402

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


def boot_diff(a, b, n=10000):
    """b - a 의 MG 통과 수 차이와 95% CI."""
    rng = np.random.default_rng(0)
    d = (np.asarray(b) < 2).astype(int) - (np.asarray(a) < 2).astype(int)
    s = [d[rng.integers(0, len(d), len(d))].sum() for _ in range(n)]
    return int(d.sum()), np.percentile(s, [2.5, 97.5]), int((d > 0).sum()), int((d < 0).sum())


def main():
    base = load("m88_score_s17_m88c")
    orc = load("m88a_score_s17")
    if base is None:
        print("기저 없음"); return
    arms = [("m88a (오라클)", orc, "data/m88_arms/m88a", "data/m88a_flat/s17/m88a")]
    for a in ("k1", "far", "w10"):
        arms.append((a, load("m88d_score_s17_%s" % a),
                     "data/m88_arms/%s" % a, "data/m88d_flat/s17/%s" % a))

    print("%-16s %-6s %-22s %-10s %s"
          % ("팔", "n", "MG (기저 대비)", "lig 중앙", "앵커 충족"))
    for name, sc, ydir, pdir in arms:
        if sc is None:
            print("  %-14s (아직 없음)" % name); continue
        ids = [p for p in sorted(set(base) & set(sc))
               if base[p].get("lig_rmsd") is not None and sc[p].get("lig_rmsd") is not None]
        la = [float(base[p]["lig_rmsd"]) for p in ids]
        lb = [float(sc[p]["lig_rmsd"]) for p in ids]
        d, ci, up, dn = boot_diff(la, lb)
        sats = []
        for p in ids:
            y = Path(ydir) / ("MGBENCH_%s.yaml" % p)
            dd = Path(pdir) / ("MGBENCH_%s" % p)
            if not y.exists() or not dd.is_dir():
                continue
            cifs = sorted(dd.glob("*.cif"))
            if not cifs:
                continue
            s = anchor_sat(y, cifs[0])
            if s:
                sats.append(s[0])
        print("%-16s %-6d %2d -> %2d  %+3d [%+.0f,%+.0f]  %-10.2f %s"
              % (name, len(ids), sum(1 for x in la if x < 2), sum(1 for x in lb if x < 2),
                 d, ci[0], ci[1], np.median(lb),
                 "%.2f (n=%d)" % (np.median(sats), len(sats)) if sats else "-"))
        if name != "m88a (오라클)":
            keep = "유지" if d >= 7 else ("무너짐" if d <= 3 else "중간")
            print("      -> 이득 %+d / 오라클 %+d 대비 %s" % (d, 13, keep))


if __name__ == "__main__":
    main()

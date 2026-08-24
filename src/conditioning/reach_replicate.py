#!/usr/bin/env python
"""E-S1 seed replication - does the headline hold on a second seed?

Claims to replicate:
  (a) conditioning beats oracle best-of-10 unconstrained
  (b) unconstrained satisfaction U separates sound from defective targets
  (c) U stays at 0.00-0.10 on the defective cohort while conditioning reaches 1.00
"""
from __future__ import annotations

import io
import json
import os
import re

import numpy as np

R22 = ["7EG1", "8EWV", "8JYC", "8JYE", "8OV6", "8PPZ", "8TBF", "8TBG", "8TBH", "8TBI",
       "8TBK", "8TBM", "8TBN", "8TNQ", "8TNR", "8VOJ", "9BGH", "9BHO", "9BHP", "9BHQ",
       "9BI1", "9BI2"]
BAD = set("8JYC 8JYE 8TBF 8TBG 8TBH 8TBI 8TBK 8TBM 8TBN 9BGH 9BHO 9BHP 9BHQ 9BI1 9BI2".split())
OK = [p for p in R22 if p not in BAD]

pdb = lambda c: re.sub(r"^(MGBENCH|NEWPDB|MGD)_", "", c).split("_")[0].upper()


def load(f):
    p = "data/%s.jsonl" % f
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return None
    d = {}
    for l in io.open(p, encoding="utf-8"):
        r = json.loads(l)
        d[pdb(r["complex_id"])] = r
    return d


def auc(pos, neg):
    if not pos or not neg:
        return None
    s = sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in pos for b in neg)
    return s / (len(pos) * len(neg))


def main():
    print("== (a) conditioning vs oracle best-of-10 unconstrained ==")
    print("  %-6s %-26s %s" % ("seed", "unconstrained best-of-10", "c10 conditioning"))
    for sd, satf in (("17", "_reach_sat_all"), ("7", "_reach_sat_all_s7")):
        un = load("reach_score_s%s_un0_oracle" % sd)
        c = load("ec_score_s%s_c10" % sd)
        if not un or not c:
            print("  %-6s (missing)" % sd); continue
        uv = [un[p] for p in R22 if p in un and un[p].get("dockq") is not None]
        cv = [c[p] for p in R22 if p in c and c[p].get("dockq") is not None]
        print("  %-6s PPI %2d/%2d  DockQ %.3f     PPI %2d/%2d  DockQ %.3f"
              % (sd,
                 sum(1 for r in uv if float(r["dockq"]) >= 0.49), len(uv),
                 np.median([float(r["dockq"]) for r in uv]),
                 sum(1 for r in cv if float(r["dockq"]) >= 0.49), len(cv),
                 np.median([float(r["dockq"]) for r in cv])))

    print("\n== (b),(c) unconstrained satisfaction U ==")
    for sd, satf in (("17", "_reach_sat_all"), ("7", "_reach_sat_all_s7")):
        p = "data/%s.json" % satf
        if not os.path.exists(p):
            print("  seed %-3s (missing)" % sd); continue
        raw = json.load(io.open(p, encoding="utf-8"))
        U = {k: max(r["sat"] for r in v) for k, v in raw.items()}
        so = [U[x] for x in OK if x in U]
        ba = [U[x] for x in BAD if x in U]
        print("  seed %-3s  sound U median %.2f (n=%d)   defective U median %.2f "
              "range %.2f-%.2f (n=%d)   AUC %.3f"
              % (sd, np.median(so), len(so), np.median(ba), min(ba), max(ba), len(ba),
                 auc(so, ba)))


if __name__ == "__main__":
    main()

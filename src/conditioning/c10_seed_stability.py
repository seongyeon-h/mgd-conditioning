#!/usr/bin/env python
"""Seed stability of the headline claim on cohort R (22 complexes).

The headline is c10 conditioning PPI 11/22 against an oracle best-of-10
unconstrained baseline at 3/22. The conditioned side has three seeds already,
so check it costs nothing; the unconstrained side is being replicated separately.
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


def main():
    print("== c10 conditioning across seeds, cohort R (n<=22) ==")
    for sd in ("7", "8", "17"):
        d = load("ec_score_s%s_c10" % sd)
        if not d:
            print("  seed %-3s (missing)" % sd); continue
        v = [d[p] for p in R22 if p in d and d[p].get("dockq") is not None]
        ppi = sum(1 for r in v if float(r["dockq"]) >= 0.49)
        mg = sum(1 for r in v if r.get("lig_rmsd") is not None
                 and float(r["lig_rmsd"]) < 2.0)
        print("  seed %-3s  n=%d  PPI %2d  MG %2d  DockQ median %.3f"
              % (sd, len(v), ppi, mg, np.median([float(r["dockq"]) for r in v])))

    un = load("reach_score_s17_un0_oracle")
    if un:
        v = [un[p] for p in R22 if p in un and un[p].get("dockq") is not None]
        ppi = sum(1 for r in v if float(r["dockq"]) >= 0.49)
        print("\n  unconstrained best-of-10 (seed 17, ORACLE pick)  n=%d  PPI %2d  "
              "DockQ median %.3f" % (len(v), ppi, np.median([float(r["dockq"]) for r in v])))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""E-S5b - the three regimes of conditioning.

Findings to quantify (labels in ASCII to survive the console codepage):
  1. conditioning (11/22 PPI) beats oracle best-of-10 unconstrained (3/22)
  2. where the model already succeeds unconstrained, conditioning adds ~0
  3. where it fails, conditioning is bimodal: transforms (+0.65) or nothing (+0.01)
  4. E-S2 feasibility == 1.00 implies no gain (one-directional rule)
"""
from __future__ import annotations

import io
import json
import re

import numpy as np

R22 = ["7EG1", "8EWV", "8JYC", "8JYE", "8OV6", "8PPZ", "8TBF", "8TBG", "8TBH", "8TBI",
       "8TBK", "8TBM", "8TBN", "8TNQ", "8TNR", "8VOJ", "9BGH", "9BHO", "9BHP", "9BHQ",
       "9BI1", "9BI2"]
# E-S2: max contact feasibility over deposit copy pairs
FEAS = {"8JYC": 0.89, "8JYE": 0.88, "8TBF": 0.80, "8TBG": 0.90, "8TBH": 0.90,
        "8TBI": 0.70, "8TBK": 0.80, "8TBM": 1.00, "8TBN": 0.70, "9BGH": 1.00,
        "9BHO": 1.00, "9BHP": 0.80, "9BHQ": 1.00, "9BI1": 1.00, "9BI2": 1.00}

pdb = lambda c: re.sub(r"^(MGBENCH|NEWPDB|MGD)_", "", c).split("_")[0].upper()


def load(f):
    d = {}
    for l in io.open("data/%s.jsonl" % f, encoding="utf-8"):
        r = json.loads(l)
        d[pdb(r["complex_id"])] = r
    return d


def boot(a, b, n=10000):
    rng = np.random.default_rng(0)
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = [np.median(a[rng.integers(0, len(a), len(a))])
         - np.median(b[rng.integers(0, len(b), len(b))]) for _ in range(n)]
    return np.percentile(s, [2.5, 97.5])


def main():
    raw = json.load(io.open("data/_reach_sat_all.json", encoding="utf-8"))
    U = {k: max(r["sat"] for r in v) for k, v in raw.items()}
    un = load("reach_score_s17_un0_oracle")
    c10 = load("ec_score_s17_c10")

    rows = []
    for p in R22:
        a, b = un.get(p), c10.get(p)
        if not a or not b or a.get("dockq") is None or b.get("dockq") is None:
            continue
        rows.append(dict(pdb=p, U=U.get(p), un=float(a["dockq"]), c=float(b["dockq"]),
                         gain=float(b["dockq"]) - float(a["dockq"]), feas=FEAS.get(p)))

    print("== headline ==")
    print("  unconstrained best-of-10 (ORACLE pick)  PPI %d/%d  DockQ med %.3f"
          % (sum(1 for r in rows if r["un"] >= 0.49), len(rows),
             np.median([r["un"] for r in rows])))
    print("  c10 conditioning                        PPI %d/%d  DockQ med %.3f"
          % (sum(1 for r in rows if r["c"] >= 0.49), len(rows),
             np.median([r["c"] for r in rows])))
    g = [r["gain"] for r in rows]
    lo, hi = boot(g, [0.0] * len(g))
    print("  paired gain median %+.3f  95%% CI [%+.3f, %+.3f]" % (np.median(g), lo, hi))

    print("\n== regime A: model already succeeds unconstrained (un DockQ >= 0.30) ==")
    A = [r for r in rows if r["un"] >= 0.30]
    for r in A:
        print("  %-6s un %.3f -> c %.3f  %+.3f   U=%.2f" % (r["pdb"], r["un"], r["c"],
                                                            r["gain"], r["U"]))
    print("  n=%d  gain median %+.3f" % (len(A), np.median([r["gain"] for r in A])))

    print("\n== regime B/C: model fails unconstrained (un DockQ < 0.30) ==")
    B = [r for r in rows if r["un"] < 0.30]
    B.sort(key=lambda r: -r["gain"])
    for r in B:
        print("  %-6s un %.3f -> c %.3f  %+.3f   feas=%s"
              % (r["pdb"], r["un"], r["c"], r["gain"],
                 "%.2f" % r["feas"] if r["feas"] is not None else "-"))
    big = [r for r in B if r["gain"] >= 0.40]
    nil = [r for r in B if r["gain"] < 0.40]
    print("  transformed (gain>=0.40) n=%d  median %+.3f" % (len(big),
          np.median([r["gain"] for r in big])))
    print("  untouched   (gain< 0.40) n=%d  median %+.3f" % (len(nil),
          np.median([r["gain"] for r in nil])))

    print("\n== E-S2 rule: feasibility == 1.00 implies no gain ==")
    f1 = [r for r in rows if r["feas"] == 1.00]
    f0 = [r for r in rows if r["feas"] is not None and r["feas"] < 1.00]
    print("  feas == 1.00  n=%d  gain median %+.3f  max %+.3f"
          % (len(f1), np.median([r["gain"] for r in f1]), max(r["gain"] for r in f1)))
    print("  feas <  1.00  n=%d  gain median %+.3f  max %+.3f"
          % (len(f0), np.median([r["gain"] for r in f0]), max(r["gain"] for r in f0)))
    print("  transformed complexes with feas == 1.00 : %d / %d"
          % (sum(1 for r in f1 if r["gain"] >= 0.40), len(f1)))
    print("  transformed complexes with feas <  1.00 : %d / %d"
          % (sum(1 for r in f0 if r["gain"] >= 0.40), len(f0)))


if __name__ == "__main__":
    main()

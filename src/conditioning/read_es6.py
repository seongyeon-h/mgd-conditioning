#!/usr/bin/env python
"""E-S6 readout - can weakening the constraint rescue the six that fail?

Pre-registration (log section 9):
  any arm lifting contact satisfaction from 0.20 to >= 0.60  -> rule becomes a prescription
  all three arms <= 0.20                                     -> target-intrinsic, rule stays
                                                                a correlation without a cause
Also report DockQ: a looser constraint can raise satisfaction trivially without
improving the structure, and that distinction is the whole point.
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_contact_satisfaction import CON, resmap  # noqa: E402

T6 = ["8TBM", "9BGH", "9BHO", "9BHQ", "9BI1", "9BI2"]
C10_SAT = {"8TBM": 0.00, "9BGH": 0.00, "9BHO": 0.00, "9BHQ": 0.00,
           "9BI1": 0.20, "9BI2": 0.20}
C10_DQ = {"8TBM": 0.052, "9BGH": 0.053, "9BHO": 0.052, "9BHQ": 0.051,
          "9BI1": 0.053, "9BI2": 0.051}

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


def sat(ydir, pdir, name):
    y = Path(ydir) / ("MGBENCH_%s.yaml" % name)
    p = Path(pdir) / ("MGBENCH_%s" % name)
    if not y.exists() or not p.is_dir():
        return None
    cifs = sorted(p.glob("*.cif"))
    if not cifs:
        return None
    cons = CON.findall(y.read_text(encoding="utf-8"))
    if not cons:
        return None
    R = resmap(cifs[0])
    d = []
    for c1, i1, c2, i2, md in cons:
        A = R.get(c1, {}).get(int(i1))
        B = R.get(c2, {}).get(int(i2))
        if A is None or B is None:
            continue
        d.append((float(np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)).min()),
                  float(md)))
    if not d:
        return None
    return sum(1 for x, m in d if x <= m) / len(d), float(np.median([x for x, _ in d]))


def main():
    print("%-6s | %-16s | %-18s | %-18s | %s"
          % ("PDB", "c10 (sat/DockQ)", "w8 10@8", "k3 3@6", "k3w8 3@8"))
    agg = {a: [] for a in ("w8", "k3", "k3w8")}
    dqs = {a: [] for a in ("w8", "k3", "k3w8")}
    for t in T6:
        cells = []
        for arm in ("w8", "k3", "k3w8"):
            sc = load("es6_score_s17_%s" % arm)
            s = sat("data/es6_arms/%s" % arm, "data/pred_es6_%s" % arm, t)
            q = None
            if sc and t in sc and sc[t].get("dockq") is not None:
                q = float(sc[t]["dockq"])
            if s is None and q is None:
                cells.append("      -           "); continue
            if s is not None:
                agg[arm].append(s[0])
            if q is not None:
                dqs[arm].append(q)
            cells.append("%s / %s        "
                         % ("%.2f" % s[0] if s else " - ", "%.3f" % q if q is not None else "  -  "))
        print("%-6s | %.2f / %.3f     | %s| %s| %s"
              % (t, C10_SAT[t], C10_DQ[t], cells[0], cells[1], cells[2]))

    print("\n== verdict ==")
    print("  c10 baseline : sat median %.2f   DockQ median %.3f"
          % (np.median(list(C10_SAT.values())), np.median(list(C10_DQ.values()))))
    fired = False
    for arm in ("w8", "k3", "k3w8"):
        if not agg[arm]:
            print("  %-5s : (no data)" % arm); continue
        m = np.median(agg[arm])
        dq = np.median(dqs[arm]) if dqs[arm] else float("nan")
        print("  %-5s : sat median %.2f   DockQ median %.3f   n=%d"
              % (arm, m, dq, len(agg[arm])))
        if m >= 0.60:
            fired = True
    print("\n  pre-registered:", "PRESCRIPTION - weakening rescues them"
          if fired else "target-intrinsic - rule stays an unexplained correlation")


if __name__ == "__main__":
    main()

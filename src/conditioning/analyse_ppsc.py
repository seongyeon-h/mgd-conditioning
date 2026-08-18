#!/usr/bin/env python
"""Read out Predicted-Pocket Self-Conditioning against the frozen baseline.

The comparison that matters is PAIRED and STRATIFIED:

  * paired, because MGBench-88 complexes differ enormously among themselves and
    an unpaired difference of means is dominated by that spread;
  * stratified, because the method applies a genuine bridging constraint only
    where the frozen head clears its own threshold on BOTH chains. Where it
    clears on one chain, the starved side is topped up by rank, which is a
    weaker and possibly wrong constraint. Pooling the two would hide whichever
    effect is real.

It also checks the direction nobody asks about: **regressions on complexes the
frozen model already got right**. A method that fixes five failures and breaks
five successes is worth nothing, and the aggregate rate hides that.

Finally it asks whether `protein_iptm` — measured at AUC 0.996 as a success/
failure detector — can be used to ACCEPT OR REJECT the constrained prediction
per complex, which would make the method safe by construction.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

PPI, MG = 0.49, 2.0


def load(p: Path):
    if not p.exists():
        return {}
    return {r["complex_id"]: r for r in
            (json.loads(l) for l in p.open(encoding="utf-8"))}


def sign_test(pairs):
    up = sum(1 for a, b in pairs if b > a)
    dn = sum(1 for a, b in pairs if b < a)
    n = up + dn
    if n == 0:
        return up, dn, 1.0
    k = min(up, dn)
    return up, dn, min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def mcnemar(pairs):
    b = sum(1 for x, y in pairs if not x and y)
    c = sum(1 for x, y in pairs if x and not y)
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    return b, c, min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def block(tag, ids, base, arm):
    dq = [(base[i]["dockq"], arm[i]["dockq"]) for i in ids]
    u, d, p = sign_test(dq)
    pp = [(a >= PPI, b >= PPI) for a, b in dq]
    nb, nc, pm = mcnemar(pp)
    lg = [(base[i]["lig_rmsd"], arm[i]["lig_rmsd"]) for i in ids
          if base[i].get("lig_rmsd") is not None and arm[i].get("lig_rmsd") is not None]
    lu, ld, lp = sign_test([(-a, -b) for a, b in lg])
    mgp = [(a < MG, b < MG) for a, b in lg]
    mb, mc, mp = mcnemar(mgp)
    print("  %-28s n=%-3d  PPI %d->%d (+%d/-%d p=%.4f)   MG %d->%d (+%d/-%d p=%.4f)"
          % (tag, len(ids),
             sum(a >= PPI for a, _ in dq), sum(b >= PPI for _, b in dq), nb, nc, pm,
             sum(a < MG for a, _ in lg), sum(b < MG for _, b in lg), mb, mc, mp))
    print("  %-28s          DockQ up %d dn %d p=%.4f   ligand better %d worse %d p=%.4f"
          % ("", u, d, p, lu, ld, lp))
    print("  %-28s          median DockQ %.3f -> %.3f    median ligand %.1f -> %.1f A"
          % ("", st.median(a for a, _ in dq), st.median(b for _, b in dq),
             st.median(a for a, _ in lg) if lg else float("nan"),
             st.median(b for _, b in lg) if lg else float("nan")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True,
                    help="frozen baseline scorecard for the same condition")
    ap.add_argument("--arm", type=Path, required=True, help="PPSC scorecard")
    ap.add_argument("--meta", type=Path, required=True,
                    help="ppsc_<v>.jsonl from predicted_pocket_constraints.py")
    ap.add_argument("--conf", type=Path, default=None,
                    help="confidence jsonl for the PPSC arm, if collected")
    ap.add_argument("--base-conf", type=Path, default=None)
    args = ap.parse_args()

    base, arm = load(args.base), load(args.arm)
    meta = load(args.meta)
    ids = sorted(set(base) & set(arm) & set(meta))
    print("complexes compared: %d  (base %d, arm %d, meta %d)"
          % (len(ids), len(base), len(arm), len(meta)))
    if not ids:
        return

    print("\n=== overall ===")
    block("all", ids, base, arm)

    print("\n=== by stratum (the constraint is only a true bridge in 'threshold') ===")
    for s in ("threshold", "fallback", "bare"):
        g = [i for i in ids if meta[i].get("stratum") == s]
        if g:
            block(s, g, base, arm)

    print("\n=== by starting point ===")
    for tag, g in (("frozen FAILED (DockQ<0.49)", [i for i in ids if base[i]["dockq"] < PPI]),
                   ("frozen PASSED", [i for i in ids if base[i]["dockq"] >= PPI])):
        if g:
            block(tag, g, base, arm)

    print("\n=== regressions on complexes the frozen model already solved ===")
    reg = [i for i in ids if base[i]["dockq"] >= PPI and arm[i]["dockq"] < PPI]
    print("  broken: %d" % len(reg))
    for i in reg[:12]:
        print("    %-18s %.3f -> %.3f   stratum %s  pocket %d/%d"
              % (i, base[i]["dockq"], arm[i]["dockq"], meta[i].get("stratum"),
                 meta[i].get("n_a", 0), meta[i].get("n_b", 0)))

    if args.conf and args.conf.exists():
        c_arm = load(args.conf)
        c_base = load(args.base_conf) if args.base_conf and args.base_conf.exists() else {}
        print("\n=== confidence gating: keep the constrained prediction only when "
              "its protein_iptm beats the unconstrained one ===")
        both = [i for i in ids if i in c_arm and i in c_base]
        if both:
            picked = [(base[i]["dockq"], arm[i]["dockq"])
                      if c_arm[i]["protein_iptm"] > c_base[i]["protein_iptm"]
                      else (base[i]["dockq"], base[i]["dockq"]) for i in both]
            print("  n=%d   PPI baseline %d -> gated %d   (ungated %d)"
                  % (len(both), sum(a >= PPI for a, _ in picked),
                     sum(b >= PPI for _, b in picked),
                     sum(arm[i]["dockq"] >= PPI for i in both)))
            sw = sum(1 for i in both
                     if c_arm[i]["protein_iptm"] > c_base[i]["protein_iptm"])
            print("  constrained prediction accepted on %d of %d" % (sw, len(both)))

    print("\n=== oracle ceiling for reference (49 template-OFF failures) ===")
    print("  no constraint  PPI  2/49   MG  4/47   ligand 23.1 A")
    print("  GT both chains PPI 23/49   MG 19/47   ligand  2.5 A")
    print("  GT one chain   PPI 12/49   MG 12/47   ligand  9.3 A")


if __name__ == "__main__":
    main()

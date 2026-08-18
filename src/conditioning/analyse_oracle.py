#!/usr/bin/env python
"""Read out the oracle test: does GT pocket information substitute for the
missing interface in z?

Four conditions, all templates OFF, all through `boltz predict` so the code path
is held constant (see build_oracle_yaml.py for why `ctl` is mandatory):

  ctl           no constraints
  pocket_both   pocket: binder = ligand, contacts = GT pocket on BOTH chains
  pocket_A      same, chain A only          -> isolates the BRIDGING claim
  contact_true  3 true inter-chain pairs     -> ceiling of the mechanism

Decision table, read against `ctl`:

  contact_true flat            -> boltz does not act on constraints. The idea is
                                  UNTESTED, not refuted. Stop here.
  contact_true up, both flat   -> the mechanism works but pocket information is
                                  not enough. Module is refuted on information.
  both up, A also up           -> the gain is not about bridging; a single
                                  pocket suffices, so the composition story is
                                  wrong even though the constraint helps.
  both up, A flat              -> BRIDGING confirmed. Build the module, and
                                  `pocket_both` is its performance ceiling.

Also reports the radius of gyration, because I2 showed that pushing on the
conditioning can collapse the structure (Rg 14.7 A at bias x4) — a "gain" that
comes with collapse is an artefact.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

CONDS = ["ctl", "pocket_both", "pocket_A", "contact_true"]
PPI, MG = 0.49, 2.0


def load(p: Path) -> dict:
    if not p.exists():
        return {}
    return {r["complex_id"]: r for r in
            (json.loads(l) for l in p.open(encoding="utf-8"))}


def sign_test(pairs) -> tuple[int, int, float]:
    """Two-sided exact sign test on (before, after); ties dropped."""
    up = sum(1 for a, b in pairs if b > a)
    dn = sum(1 for a, b in pairs if b < a)
    n = up + dn
    if n == 0:
        return up, dn, 1.0
    k = min(up, dn)
    c = sum(math.comb(n, i) for i in range(k + 1))
    return up, dn, min(1.0, 2 * c / (2 ** n))


def mcnemar(pairs) -> tuple[int, int, float]:
    """pairs of (bool before, bool after). Exact binomial on discordants."""
    b = sum(1 for x, y in pairs if not x and y)
    c = sum(1 for x, y in pairs if x and not y)
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    s = sum(math.comb(n, i) for i in range(k + 1))
    return b, c, min(1.0, 2 * s / (2 ** n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True,
                    help="dir holding oracle_<cond>.jsonl")
    ap.add_argument("--rg", type=Path, default=None,
                    help="optional jsonl of {complex_id, cond, rg}")
    ap.add_argument("--stats", type=Path, default=None,
                    help="oracle_stats.jsonl from the builder")
    args = ap.parse_args()

    S = {c: load(args.dir / f"oracle_{c}.jsonl") for c in CONDS}
    common = set.intersection(*(set(S[c]) for c in CONDS if S[c])) if any(S.values()) else set()
    ids = sorted(common)
    print("conditions scored: " + ", ".join(f"{c}={len(S[c])}" for c in CONDS))
    print("complexes present in ALL conditions: %d" % len(ids))
    if not ids:
        return

    rg = {}
    if args.rg and args.rg.exists():
        for l in args.rg.open(encoding="utf-8"):
            o = json.loads(l)
            rg[(o["cond"], o["complex_id"])] = o["rg"]

    print("\n%-13s %5s %9s %8s %8s %11s %9s"
          % ("condition", "n", "DockQ med", "PPI", "MG", "ligRMSD med", "Rg med"))
    for c in CONDS:
        d = [S[c][i]["dockq"] for i in ids]
        lg = [S[c][i].get("lig_rmsd") for i in ids
              if S[c][i].get("lig_rmsd") is not None]
        r = [rg[(c, i)] for i in ids if (c, i) in rg]
        print("%-13s %5d %9.3f %5d/%-3d %4d/%-3d %11.1f %9s"
              % (c, len(d), st.median(d), sum(x >= PPI for x in d), len(d),
                 sum(x < MG for x in lg), len(lg),
                 st.median(lg) if lg else float("nan"),
                 "%.1f" % st.median(r) if r else "-"))

    print("\n=== paired against ctl ===")
    print("%-13s %-28s %-26s %s" % ("condition", "DockQ (sign test)",
                                    "PPI (McNemar)", "ligand RMSD (sign test)"))
    for c in CONDS[1:]:
        dq = [(S["ctl"][i]["dockq"], S[c][i]["dockq"]) for i in ids]
        u, d_, p = sign_test(dq)
        pp = [(S["ctl"][i]["dockq"] >= PPI, S[c][i]["dockq"] >= PPI) for i in ids]
        b, cc, pm = mcnemar(pp)
        lgp = [(S["ctl"][i]["lig_rmsd"], S[c][i]["lig_rmsd"]) for i in ids
               if S["ctl"][i].get("lig_rmsd") is not None
               and S[c][i].get("lig_rmsd") is not None]
        # for RMSD lower is better, so flip
        lu, ld, lp = sign_test([(-a, -b_) for a, b_ in lgp])
        print("%-13s up %2d dn %2d p=%-8.4f  +%d -%d p=%-8.4f  better %2d worse %2d p=%.4f"
              % (c, u, d_, p, b, cc, pm, lu, ld, lp))

    print("\n=== verdict ===")
    def med(c, k="dockq"):
        return st.median(S[c][i][k] for i in ids)
    ct, both, only_a, tru = (med(c) for c in CONDS)
    ppi = {c: sum(S[c][i]["dockq"] >= PPI for i in ids) for c in CONDS}
    d_true = ppi["contact_true"] - ppi["ctl"]
    d_both = ppi["pocket_both"] - ppi["ctl"]
    d_a = ppi["pocket_A"] - ppi["ctl"]
    print("  PPI change vs ctl:  contact_true %+d   pocket_both %+d   pocket_A %+d"
          % (d_true, d_both, d_a))
    if d_true <= 0:
        print("  -> contact_true did NOT move. boltz does not act on these "
              "constraints at this strength, so the pocket->interface idea is "
              "UNTESTED rather than refuted. Do not build the module on this.")
    elif d_both <= 0:
        print("  -> the mechanism works (contact_true moved) but GT pocket "
              "information is NOT enough. The module is refuted on INFORMATION, "
              "which is a real answer.")
    elif d_a >= d_both:
        print("  -> pocket information helps, but ONE chain is as good as both, "
              "so the bridging/composition story is wrong. Rethink the "
              "derivation before building.")
    else:
        print("  -> BRIDGING CONFIRMED: both chains beat one chain beats none. "
              "Build the module; pocket_both is its measured performance ceiling.")
    if rg:
        bad = [c for c in CONDS if [rg[(c, i)] for i in ids if (c, i) in rg]
               and st.median([rg[(c, i)] for i in ids if (c, i) in rg]) < 20]
        if bad:
            print("  ⚠️ Rg median below 20 A in: %s — treat any 'gain' there as "
                  "collapse, not structure (see I2)." % ", ".join(bad))

    if args.stats and args.stats.exists():
        s = {o["complex_id"]: o for o in
             (json.loads(l) for l in args.stats.open(encoding="utf-8"))}
        print("\n=== does the gain track pocket size or asymmetry? ===")
        for c in CONDS[1:]:
            xs = [(s[i]["n_pocket_a"] + s[i]["n_pocket_b"],
                   S[c][i]["dockq"] - S["ctl"][i]["dockq"]) for i in ids if i in s]
            if len(xs) > 5:
                mx = st.median(x for x, _ in xs)
                lo = [d for x, d in xs if x <= mx]
                hi = [d for x, d in xs if x > mx]
                print("  %-13s small pocket ΔDockQ med %+0.3f (n=%d)   "
                      "large pocket %+0.3f (n=%d)"
                      % (c, st.median(lo), len(lo), st.median(hi), len(hi)))


if __name__ == "__main__":
    main()

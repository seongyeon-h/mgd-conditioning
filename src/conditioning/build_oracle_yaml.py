#!/usr/bin/env python
"""Oracle test: can GT pocket information substitute for the missing interface in z?

Bounds the ceiling of the proposed pocket->interface module BEFORE building it.
The module's claim is that the two surviving pocket blocks of z can be composed,
through the shared ligand axis, into the dead inter-chain block -- because the
glue is ONE molecule, so residues lining it on chain A and on chain B must be
mutually close. This script hands the model that same information as ground
truth and asks whether the structure gets fixed.

Four conditions, all templates OFF for comparability with the frozen
template-OFF scorecard (`m0_off.jsonl`).

  ctl          no constraints. MANDATORY -- the frozen baseline came from our
               cached-z pipeline (`denoise_with_adapter.py`) while constraints
               can only enter through `boltz predict`, so without this control a
               difference could be the code path rather than the constraint.
  pocket_both  pocket: binder = ligand chain, contacts = GT pocket residues on
               BOTH chains. This is exactly what zB supplies, and it is the
               condition the module is meant to approximate.
  pocket_A     same but chain A only. Isolates the BRIDGING claim: if the gain
               survives here, it was never about spanning two chains.
  contact_true 3 genuinely closest inter-chain residue pairs, max_distance 6.
               Upper bound of the constraint MECHANISM -- if this fails, boltz
               simply does not act on constraints and the whole idea is untested
               rather than refuted.

Why `pocket` and not a dense block of `contact` pairs: at training time
`contact_conditioned_prop` draws contacts from `while random.random() < p`, i.e.
one or two pairs per example, so a dense CONTACT block is out of distribution.
`binder_pocket_conditioned_prop` on the other hand takes a binder plus a SUBSET
of its pocket residues, and `binder_pocket_cutoff` is sampled over 4-20 A --
so many pocket contacts at 6 A is in distribution (featurizerv2.py:766-858).

Pocket residues come from `train_targets/<id>.npz`, which prep_targets.py already
aligned to the CACHED tokenisation -- so no sequence alignment happens here and
the residue indices cannot drift. Token layout is
`[chain A residues][chain B residues][ligand atoms]`, and boltz's YAML residue
index is 1-based into the given sequence (`schema.py:936` subtracts 1).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

POCKET_CUT = 5.0        # A, reference atom (CB; CA for GLY) to nearest ligand atom
MAX_DIST = 6.0          # A, boltz default and inside the trained 4-20 A range
N_TRUE_CONTACTS = 3     # for contact_true; training draws 1-2, so stay sparse


def pocket_residues(tg, na: int, nb: int, cut: float):
    """-> ([1-based indices in chain A], [1-based indices in chain B])."""
    near = tg["lig_nearest"]
    ok = tg["token_mask"] & tg["is_protein"] & np.isfinite(near) & (near < cut)
    idx = np.where(ok)[0]
    a = [int(i) + 1 for i in idx if i < na]
    b = [int(i) - na + 1 for i in idx if na <= i < na + nb]
    return a, b


def true_contacts(tg, na: int, nb: int, k: int):
    """The k closest chain A / chain B residue pairs, 1-based per chain."""
    xyz, m = tg["token_xyz"], tg["token_mask"]
    ia = np.array([i for i in range(na) if m[i]])
    ib = np.array([i for i in range(na, na + nb) if m[i]])
    if len(ia) == 0 or len(ib) == 0:
        return []
    d = np.linalg.norm(xyz[ia][:, None, :] - xyz[ib][None, :, :], axis=-1)
    flat = np.argsort(d.ravel())[:k]
    out = []
    for f in flat:
        p, q = np.unravel_index(f, d.shape)
        out.append((int(ia[p]) + 1, int(ib[q]) - na + 1, float(d[p, q])))
    return out


def write_yaml(path: Path, row, msa_dir: Path, constraints: list[str]):
    lines = ["version: 1", "sequences:"]
    for e in row.get("sequences") or []:
        if "protein" in e:
            p = e["protein"]
            a3m = (msa_dir / Path(p["msa"]).name).resolve().as_posix()
            lines += ["  - protein:", "      id: %s" % p["id"],
                      "      sequence: %s" % p["sequence"],
                      "      msa: %s" % a3m]
        elif "ligand" in e:
            g = e["ligand"]
            lines += ["  - ligand:", "      id: %s" % g["id"]]
            lines.append("      ccd: %s" % g["ccd"] if g.get("ccd")
                         else "      smiles: '%s'" % g["smiles"])
    if constraints:
        lines.append("constraints:")
        lines += constraints
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True,
                    help="jsonl of the target rows (needs sequences + msa)")
    ap.add_argument("--ids", type=Path, required=True,
                    help="one complex_id per line: the failure set")
    ap.add_argument("--target-dir", type=Path, required=True)
    ap.add_argument("--msa-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--pocket-cut", type=float, default=POCKET_CUT)
    args = ap.parse_args()

    rows = {r["complex_id"]: r for r in
            (json.loads(l) for l in args.rows.open(encoding="utf-8"))}
    ids = [l.strip() for l in args.ids.read_text(encoding="utf-8").split() if l.strip()]

    dirs = {k: args.out_dir / k for k in
            ("ctl", "pocket_both", "pocket_A", "contact_true")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    stat, skipped = [], []
    for cid in ids:
        r = rows.get(cid)
        if r is None:
            skipped.append((cid, "row missing"))
            continue
        tf = args.target_dir / (cid + ".npz")
        if not tf.exists():
            skipped.append((cid, "no target npz"))
            continue
        prot = [e["protein"] for e in r["sequences"] if "protein" in e]
        lig = [e["ligand"] for e in r["sequences"] if "ligand" in e]
        if len(prot) != 2 or len(lig) != 1:
            skipped.append((cid, "chains %d prot %d lig" % (len(prot), len(lig))))
            continue
        na, nb = len(prot[0]["sequence"]), len(prot[1]["sequence"])
        ca, cb, cl = prot[0]["id"], prot[1]["id"], lig[0]["id"]

        tg = np.load(tf)
        if tg["token_xyz"].shape[0] != na + nb + int(tg["lig_slice"][1] - tg["lig_slice"][0]):
            skipped.append((cid, "token count mismatch"))
            continue
        pa, pb = pocket_residues(tg, na, nb, args.pocket_cut)
        tc = true_contacts(tg, na, nb, N_TRUE_CONTACTS)
        if not pa or not pb:
            skipped.append((cid, "pocket A %d B %d" % (len(pa), len(pb))))
            continue

        def pk(pairs):
            c = ", ".join("[%s, %d]" % (ch, i) for ch, i in pairs)
            return ["  - pocket:", "      binder: %s" % cl,
                    "      contacts: [%s]" % c,
                    "      max_distance: %g" % MAX_DIST]

        write_yaml(dirs["ctl"] / (cid + ".yaml"), r, args.msa_dir, [])
        write_yaml(dirs["pocket_both"] / (cid + ".yaml"), r, args.msa_dir,
                   pk([(ca, i) for i in pa] + [(cb, j) for j in pb]))
        write_yaml(dirs["pocket_A"] / (cid + ".yaml"), r, args.msa_dir,
                   pk([(ca, i) for i in pa]))
        cc = []
        for i, j, _d in tc:
            cc += ["  - contact:", "      token1: [%s, %d]" % (ca, i),
                   "      token2: [%s, %d]" % (cb, j),
                   "      max_distance: %g" % MAX_DIST]
        write_yaml(dirs["contact_true"] / (cid + ".yaml"), r, args.msa_dir, cc)
        stat.append(dict(complex_id=cid, n_pocket_a=len(pa), n_pocket_b=len(pb),
                         n_true_contacts=len(tc),
                         closest_inter=round(tc[0][2], 2) if tc else None,
                         n_tokens=int(tg["token_xyz"].shape[0])))

    (args.out_dir / "oracle_stats.jsonl").open("w", encoding="utf-8").write(
        "".join(json.dumps(s) + "\n" for s in stat))
    print("built %d complexes x 4 conditions" % len(stat))
    for k, d in dirs.items():
        print("  %-13s %d yaml" % (k, len(list(d.glob("*.yaml")))))
    if stat:
        pa = sorted(s["n_pocket_a"] for s in stat)
        pb = sorted(s["n_pocket_b"] for s in stat)
        ci = sorted(s["closest_inter"] for s in stat if s["closest_inter"])
        print("\npocket size  chain A  min %d med %d max %d" % (pa[0], pa[len(pa)//2], pa[-1]))
        print("pocket size  chain B  min %d med %d max %d" % (pb[0], pb[len(pb)//2], pb[-1]))
        print("closest true inter-chain pair: min %.1f med %.1f max %.1f A"
              % (ci[0], ci[len(ci)//2], ci[-1]))
    if skipped:
        print("\nskipped %d:" % len(skipped))
        for c, why in skipped:
            print("  %-20s %s" % (c, why))


if __name__ == "__main__":
    main()

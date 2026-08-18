#!/usr/bin/env python
"""Is the pocket's SHAPE wrong, or only the interface's POSITION?

"The interface is wrong" hides three failures that need different fixes:

  (a) position     which patch of A faces which patch of B
  (b) orientation  right patches, wrong rotation
  (c) induced fit  the pocket only exists when the glue is bound; the model
                   defaults to an apo-like local conformation

Only (a) has been measured (EXP-09: inter-chain recall 0.5577). (c) has never
been separated, and it decides where an intervention can live at all:

    protein  ->  one token per RESIDUE   (distogram reference atom CB)
    ligand   ->  one token per ATOM

A residue-level pair representation cannot express a rotamer change, so if the
pocket's shape is what is broken, no Pairformer of any depth can fix it and the
work belongs on the denoiser side (LoRA). If the shape is fine wherever the
position is right, the failure is purely (a) and z remains the right axis.

Design
------
Restrict to complexes where the position is ALREADY RIGHT (fnat >= --fnat-min).
Asking about shape where the placement is wrong is meaningless — the pocket is
not even in the same region.

Then, for those complexes, compare two groups of residues:

  pocket      GT heavy atoms within --pocket-r of any GT ligand heavy atom
  control     other SURFACE residues, matched on relative solvent exposure
              (approximated by heavy-atom neighbour count, which needs no
              external SASA tool)

and score both with the SAME metric: side-chain RMSD after superposing that
residue's own backbone (N, CA, C). Local superposition is the point — it removes
any global or interface placement error, so what remains is the residue's own
conformation. A backbone-only deviation is reported separately.

The control group is what makes this a measurement rather than a number. Boltz
side chains are imperfect everywhere; only a pocket-SPECIFIC deficit is evidence
for (c).

Correspondence
--------------
Chains are matched between prediction and deposit by sequence, not by chain
label, because the predicted file relabels chains. Residues are then matched by
position within the aligned stretch, and side-chain atoms by NAME within a
residue — which is safe here, unlike the ligand case (see ligand_rmsd.py), since
standard amino acids share the CCD naming in both files.
"""
from __future__ import annotations

import argparse
import difflib
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

# the local frame used for superposition
BACKBONE = ("N", "CA", "C")
# atoms that must NOT count as side chain. The carbonyl O and OXT are backbone;
# leaving O in inflated the apparent accuracy badly, because after superposing on
# N/CA/C the carbonyl O is right by construction, so it dragged every median down
# (pocket read 0.374 A, control 0.258 A, both implausibly good for side chains).
NOT_SIDECHAIN = ("N", "CA", "C", "O", "OXT")
_THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O",
}
# residues whose side chain is absent or has no orientable degree of freedom
NO_SIDECHAIN = {"GLY", "ALA"}


def _open(p: Path):
    return gzip.open(p, "rt", errors="ignore") if p.suffix == ".gz" \
        else p.open(errors="ignore")


def read_cif(path: Path):
    """Minimal mmCIF atom_site reader.

    Returns a dict keyed by (chain, seq_id, comp_id) -> {atom_name: xyz}, using
    label_* identifiers when auth_* are absent. Only the first model is read;
    altloc keeps the first occurrence.
    """
    cols, rows, in_loop, header = [], [], False, False
    with _open(path) as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("_atom_site."):
                cols.append(s.split(".", 1)[1].split()[0])
                in_loop, header = True, True
                continue
            if header and not s.startswith("_atom_site."):
                if s.startswith(("#", "loop_", "_")) or not s:
                    if rows:
                        break
                    header = False if s.startswith("_") else header
                    if s.startswith("#") and rows:
                        break
                    continue
                if s.startswith("ATOM") or s.startswith("HETATM"):
                    rows.append(s.split())
                elif rows:
                    break
    if not cols or not rows:
        return {}
    idx = {c: i for i, c in enumerate(cols)}

    def col(*names):
        for n in names:
            if n in idx:
                return idx[n]
        return None

    ci = col("auth_asym_id", "label_asym_id")
    si = col("auth_seq_id", "label_seq_id")
    ri = col("auth_comp_id", "label_comp_id")
    ai = col("auth_atom_id", "label_atom_id")
    xi, yi, zi = col("Cartn_x"), col("Cartn_y"), col("Cartn_z")
    mi = col("pdbx_PDB_model_num")
    ei = col("type_symbol")
    if None in (ci, si, ri, ai, xi, yi, zi):
        return {}

    out: dict = {}
    model0 = None
    for r in rows:
        if len(r) <= max(x for x in (ci, si, ri, ai, xi, yi, zi) if x is not None):
            continue
        if mi is not None and mi < len(r):
            if model0 is None:
                model0 = r[mi]
            elif r[mi] != model0:
                continue
        if ei is not None and ei < len(r) and r[ei].strip('"') == "H":
            continue
        try:
            xyz = np.array([float(r[xi]), float(r[yi]), float(r[zi])], np.float64)
        except ValueError:
            continue
        key = (r[ci], r[si], r[ri].strip('"'))
        name = r[ai].strip('"')
        out.setdefault(key, {}).setdefault(name, xyz)
    return out


def chain_seq(atoms):
    """Per-chain (sequence string, ordered residue keys), polymer residues only."""
    per = defaultdict(list)
    for (ch, sid, comp) in atoms:
        if comp in _THREE_TO_ONE:
            per[ch].append((sid, comp))
    out = {}
    for ch, lst in per.items():
        def num(t):
            m = re.match(r"-?\d+", t[0])
            return int(m.group()) if m else 0
        lst = sorted(set(lst), key=num)
        out[ch] = ("".join(_THREE_TO_ONE[c] for _, c in lst),
                   [(ch, s, c) for s, c in lst])
    return out


def align_by_seq(seq_a, seq_b):
    """Monotone block alignment of the deposited sequence against the predicted one.

    A pure shift is NOT enough and silently loses most complexes: deposited
    structures have unresolved internal loops, so 8BU4's 840-residue predicted
    chain aligned to its 826-residue deposit at only 0.56 identity under a single
    offset and fell below any sane floor. `difflib` gives monotone matching
    blocks, which is exactly the right model here — the deposit is the predicted
    construct with pieces missing, so it is a subsequence, not a shifted copy.

    Identity is measured against the SHORTER sequence (normally the deposit), so
    a fully-resolved subsequence scores 1.0 regardless of how much of the
    construct went unmodelled.
    """
    if not seq_a or not seq_b:
        return 0.0, []
    sm = difflib.SequenceMatcher(None, seq_a, seq_b, autojunk=False)
    blocks = [(i, j, n) for i, j, n in sm.get_matching_blocks() if n > 0]
    matched = sum(n for _, _, n in blocks)
    denom = max(1, min(len(seq_a), len(seq_b)))
    return matched / denom, blocks


def kabsch(P, Q):
    """Rotation+translation taking P onto Q (both (n,3))."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


# solvent, cryoprotectants and buffer components that are never the glue
_JUNK = {"HOH", "DOD", "WAT", "GOL", "EDO", "PEG", "SO4", "PO4", "ACT", "DMS",
         "MPD", "TRS", "IMD", "CL", "NA", "MG", "ZN", "CA", "K", "MN", "FMT",
         "NO3", "BME", "IPA", "EOH", "PGE", "1PE", "P6G", "TLA", "CIT"}


def ligand_copies(atoms, min_atoms=8):
    """Heavy atoms of every plausible glue copy, largest first.

    A deposited MGD entry commonly holds several copies of the whole ternary
    assembly, so there is no single ligand — the right copy is the one sitting
    between the chain pair that is finally chosen.
    """
    out = []
    for key, d in atoms.items():
        comp = key[2]
        if comp in _THREE_TO_ONE or comp in _JUNK or len(d) < min_atoms:
            continue
        out.append((len(d), np.stack(list(d.values()))))
    out.sort(key=lambda t: -t[0])
    return [xyz for _, xyz in out]


def neighbour_count(all_xyz, pt, radius=10.0):
    """Heavy-atom neighbours within `radius` — a burial proxy standing in for
    SASA so no external tool is needed. Higher = more buried."""
    d = np.linalg.norm(all_xyz - pt, axis=1)
    return int((d < radius).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", type=Path, required=True,
                    help="directory of <ID>/<ID>_model_0.cif")
    ap.add_argument("--gt-dir", type=Path, required=True)
    ap.add_argument("--fnat-min", type=float, default=0.5)
    ap.add_argument("--pocket-r", type=float, default=5.0)
    ap.add_argument("--contact-r", type=float, default=8.0)
    ap.add_argument("--min-ident", type=float, default=0.80)
    ap.add_argument("--max-copies", type=int, default=6,
                    help="deposited chains considered per predicted chain; the "
                         "COMBINATION that actually forms a glue-bridged "
                         "interface is then chosen, because matching each chain "
                         "independently picks chains from different copies")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--label", default="frozen")
    args = ap.parse_args()

    preds = sorted(args.pred_dir.glob("*/*_model_0.cif"))
    print(f"{args.label}: {len(preds)} predictions")

    rows = []
    skipped = defaultdict(int)
    for pi, pp in enumerate(preds):
        cid = pp.parent.name
        pdb = cid.split("_")[-1] if "_" in cid else cid
        gt_p = None
        for cand in (f"{pdb}.cif", f"{pdb}.cif.gz", f"{pdb.lower()}.cif",
                     f"{pdb.upper()}.cif"):
            q = args.gt_dir / cand
            if q.exists():
                gt_p = q
                break
        if gt_p is None:
            skipped["no GT file"] += 1
            continue

        P = read_cif(pp)
        G = read_cif(gt_p)
        if not P or not G:
            skipped["unparsable"] += 1
            continue

        sp, sg = chain_seq(P), chain_seq(G)
        pred_chains = sorted(sp, key=lambda c: -len(sp[c][0]))[:2]
        if len(pred_chains) < 2:
            skipped["pred has < 2 chains"] += 1
            continue

        # ---- candidate deposited chains per predicted chain ------------------
        cand = {}
        for pc in pred_chains:
            psq = sp[pc][0]
            lst = []
            for gc, (gsq, _) in sg.items():
                ident, blocks = align_by_seq(psq, gsq)
                if ident >= args.min_ident and blocks:
                    lst.append((ident, gc, blocks))
            lst.sort(key=lambda t: -t[0])
            cand[pc] = lst[:args.max_copies]
        if any(not cand[pc] for pc in pred_chains):
            skipped["no chain candidate"] += 1
            continue

        def correspond(pc, gc, blocks):
            """(pred_key, gt_key) pairs from the monotone blocks."""
            pk, gk = sp[pc][1], sg[gc][1]
            out = []
            for i, j, n in blocks:
                for k in range(n):
                    if i + k < len(pk) and j + k < len(gk):
                        out.append((pk[i + k], gk[j + k]))
            return out

        def cb(atoms, key):
            d = atoms.get(key, {})
            return d.get("CB", d.get("CA"))

        # ---- pick the COPY, not just the sequence match ----------------------
        # A deposited MGD entry often holds 2-3 copies of the whole assembly
        # (8BU4: A,B,C / D,E,F / G,H,I). Matching each predicted chain to its
        # best-identity deposited chain independently picked chains from
        # DIFFERENT copies, which made every inter-chain contact meaningless and
        # drove fnat to 0.000 on 22 of 25 complexes in the first pass.
        pcA, pcB = pred_chains
        ligs = ligand_copies(G)
        best_combo = None
        for iA, gA, bA in cand[pcA]:
            for iB, gB, bB in cand[pcB]:
                if gA == gB:
                    continue
                cA = correspond(pcA, gA, bA)
                cB = correspond(pcB, gB, bB)
                if len(cA) < 20 or len(cB) < 20:
                    continue
                xa = np.array([cb(G, g) for _, g in cA
                               if cb(G, g) is not None])
                xb = np.array([cb(G, g) for _, g in cB
                               if cb(G, g) is not None])
                if len(xa) < 20 or len(xb) < 20:
                    continue
                dmat = np.linalg.norm(xa[:, None, :] - xb[None, :, :], axis=-1)
                n_ct = int((dmat < args.contact_r).sum())
                if n_ct == 0:
                    continue
                # the glue must sit BETWEEN the two chains of this copy
                lig_ok, lig_xyz = False, None
                for L in ligs:
                    da = np.linalg.norm(xa[:, None, :] - L[None, :, :],
                                        axis=-1).min()
                    db = np.linalg.norm(xb[:, None, :] - L[None, :, :],
                                        axis=-1).min()
                    if da < 12.0 and db < 12.0:
                        lig_ok, lig_xyz = True, L
                        break
                score = n_ct + (100000 if lig_ok else 0)
                if best_combo is None or score > best_combo[0]:
                    best_combo = (score, gA, gB, cA, cB, lig_xyz, lig_ok,
                                  min(iA, iB))
        if best_combo is None:
            skipped["no copy forms an interface"] += 1
            continue
        _, gA, gB, cA, cB, lig, lig_ok, ident = best_combo
        if not lig_ok:
            skipped["no glue between the pair"] += 1
            continue

        # ---- (a) is the POSITION right?  fnat over inter-chain CB contacts ----
        A, B = cA, cB
        pa_p = [cb(P, p) for p, _ in A]
        pb_p = [cb(P, p) for p, _ in B]
        pa_g = [cb(G, g) for _, g in A]
        pb_g = [cb(G, g) for _, g in B]
        keep_a = [i for i in range(len(A))
                  if pa_p[i] is not None and pa_g[i] is not None]
        keep_b = [i for i in range(len(B))
                  if pb_p[i] is not None and pb_g[i] is not None]
        if len(keep_a) < 20 or len(keep_b) < 20:
            skipped["few correspondences"] += 1
            continue
        Xp = np.stack([pa_p[i] for i in keep_a])
        Yp = np.stack([pb_p[i] for i in keep_b])
        Xg = np.stack([pa_g[i] for i in keep_a])
        Yg = np.stack([pb_g[i] for i in keep_b])
        dg = np.linalg.norm(Xg[:, None, :] - Yg[None, :, :], axis=-1)
        dp = np.linalg.norm(Xp[:, None, :] - Yp[None, :, :], axis=-1)
        gt_mask = dg < args.contact_r
        if not gt_mask.any():
            skipped["no GT interface"] += 1
            continue
        fnat = float((gt_mask & (dp < args.contact_r)).sum() / gt_mask.sum())

        corr = [(p, g) for p, g in A] + [(p, g) for p, g in B]

        # ---- backbone-level induced fit --------------------------------------
        # The side-chain metric below superposes each residue on its OWN N/CA/C,
        # so backbone deviation is ~0 by construction and only rotamers are
        # tested. But induced fit in this family is often a LOOP rearrangement,
        # not a rotamer flip. Superposing each chain globally on its CAs and then
        # reading the per-residue CA deviation catches that: it asks whether the
        # pocket-lining stretch sits where it should RELATIVE TO ITS OWN FOLD.
        ca_dev = {}
        for grp in (A, B):
            pts_p, pts_g, keys = [], [], []
            for pk, gk in grp:
                a = P.get(pk, {}).get("CA")
                b = G.get(gk, {}).get("CA")
                if a is not None and b is not None:
                    pts_p.append(a); pts_g.append(b); keys.append(gk)
            if len(keys) < 20:
                continue
            R2, t2 = kabsch(np.stack(pts_p), np.stack(pts_g))
            for k, a, b in zip(keys, pts_p, pts_g):
                ca_dev[k] = float(np.linalg.norm(R2 @ a + t2 - b))

        # ---- pocket definition, from the DEPOSITED structure -----------------
        gt_all = np.concatenate([np.stack(list(d.values()))
                                 for d in G.values() if d])

        recs = []
        for pk, gk in corr:
            comp = gk[2]
            if comp in NO_SIDECHAIN:
                continue
            gd, pd = G.get(gk, {}), P.get(pk, {})
            if not all(b in gd and b in pd for b in BACKBONE):
                continue
            side = [n for n in gd if n in pd and n not in NOT_SIDECHAIN]
            # CB is rigid with respect to N/CA/C, so it is right whenever the
            # backbone is; the rotatable part is CG outward. Report both, and
            # judge on the chi atoms.
            chi = [n for n in side if n != "CB"]
            if len(side) < 2:
                continue
            gca = gd["CA"]
            dmin = float(np.linalg.norm(lig - gca, axis=1).min())
            # local superposition on this residue's own backbone: removes global
            # and interface placement error, leaving the residue's conformation
            R, t = kabsch(np.stack([pd[b] for b in BACKBONE]),
                          np.stack([gd[b] for b in BACKBONE]))
            bb_rms = float(np.sqrt(((np.stack([R @ pd[b] + t for b in BACKBONE])
                                    - np.stack([gd[b] for b in BACKBONE])) ** 2
                                   ).sum(1).mean()))
            def rms(names):
                if not names:
                    return None
                a = np.stack([R @ pd[n] + t for n in names])
                b = np.stack([gd[n] for n in names])
                return float(np.sqrt(((a - b) ** 2).sum(1).mean()))

            recs.append(dict(comp=comp, dmin=dmin,
                             sc_rms=rms(side), chi_rms=rms(chi),
                             bb_rms=bb_rms,
                             burial=neighbour_count(gt_all, gca),
                             ca_dev=ca_dev.get(gk),
                             n_side=len(side), n_chi=len(chi)))
        if len(recs) < 30:
            skipped["few scorable residues"] += 1
            continue

        rows.append(dict(complex_id=cid, pdb=pdb, fnat=fnat,
                         gt_chains=[gA, gB], ident=ident,
                         n_res=len(recs), residues=recs))
        if (pi + 1) % 20 == 0:
            print(f"  [{pi+1}/{len(preds)}] {cid} fnat {fnat:.3f} "
                  f"{len(recs)} residues", flush=True)

    print(f"\nscored {len(rows)} complexes; skipped: {dict(skipped)}")
    if not rows:
        raise SystemExit("nothing scored")

    # ---- stratify: position-correct complexes only -------------------------
    ok = [r for r in rows if r["fnat"] >= args.fnat_min]
    bad = [r for r in rows if r["fnat"] < args.fnat_min]
    print(f"position correct (fnat >= {args.fnat_min}): {len(ok)}   "
          f"position wrong: {len(bad)}")

    def report(group, name, key="chi_rms"):
        """Judge on the chi atoms (CG outward), the genuinely rotatable part."""
        if not group:
            print(f"\n{name}: empty")
            return
        pk, ct, pk2, ct2, comp_p, comp_c = [], [], [], [], [], []
        for r in group:
            p = [x for x in r["residues"] if x["dmin"] <= args.pocket_r]
            if not p:
                continue
            lo = min(x["burial"] for x in p)
            hi = max(x["burial"] for x in p)
            c = [x for x in r["residues"]
                 if x["dmin"] > 10.0 and lo <= x["burial"] <= hi]
            if len(c) < 5:
                continue

            # ---- match the control on RESIDUE TYPE as well as burial ---------
            # Without this the comparison is confounded by composition: SER has a
            # single chi atom (OG) that can only move a little, ARG has five that
            # can move a lot, and glue pockets are aromatic-rich. Differences are
            # therefore taken WITHIN a residue type and then averaged, so type
            # composition cannot create or mask an effect.
            byp, byc = defaultdict(list), defaultdict(list)
            for x in p:
                if x.get(key) is not None:
                    byp[x["comp"]].append(x[key])
            for x in c:
                if x.get(key) is not None:
                    byc[x["comp"]].append(x[key])
            shared = [t for t in byp if t in byc]
            if len(shared) < 3:
                continue
            diffs = [np.median(byp[t]) - np.median(byc[t]) for t in shared]
            pk.append(float(np.median([v for t in shared for v in byp[t]])))
            ct.append(float(np.median([v for t in shared for v in byc[t]])))
            pk2.append(float(np.median(diffs)))
            ct2.append(len(shared))
            comp_p.append(sorted(byp, key=lambda t: -len(byp[t]))[:3])
            comp_c.append(len(p))
        if not pk:
            print(f"\n{name}: no complex had both groups populated")
            return
        pk, ct, d = np.array(pk), np.array(ct), np.array(pk2)
        win = int((d < 0).sum()); lose = int((d > 0).sum())
        from math import comb
        n = win + lose
        # two-sided sign test; the doubling double-counts the centre when
        # win == lose, which printed p=1.226, so clamp
        pv = min(1.0, 2 * sum(comb(n, k) for k in range(0, min(win, lose) + 1))
                 / 2 ** n) if n else float("nan")
        print(f"\n{name}  (n={len(pk)} complexes, "
              f"{np.median(ct2):.0f} shared residue types each)")
        print(f"  chi-atom RMSD (CG outward), TYPE-MATCHED")
        print(f"    pocket  median {np.median(pk):.3f} A")
        print(f"    control median {np.median(ct):.3f} A   "
              f"(burial- and type-matched, >10 A from ligand)")
        print(f"    within-type paired difference  median {np.median(d):+.3f} A"
              f"   pocket better {win} / worse {lose}"
              f"   sign test p={pv:.3f}")
        print(f"    pocket residues per complex: median {np.median(comp_c):.0f}"
              f"   commonest types {comp_p[0] if comp_p else '-'}")
        return float(np.median(d)), len(pk), float(pv)

    print("\n" + "=" * 68)
    print("ROTAMER LEVEL — chi atoms after LOCAL per-residue backbone superposition")
    r_ok = report(ok, f"POSITION CORRECT (fnat >= {args.fnat_min})")
    report(bad, f"position wrong (fnat < {args.fnat_min})")

    # The rotamer metric superposes each residue on its own N/CA/C, so backbone
    # deviation is ~0 by construction. Induced fit in this family is often a LOOP
    # rearrangement rather than a rotamer flip, and that only shows up against
    # the chain's own fold — hence a second pass on CA deviation after global
    # per-chain superposition. Without it, "(c) is not the failure" would be a
    # statement about side chains only.
    print("\n" + "-" * 68)
    print("BACKBONE LEVEL — CA deviation after GLOBAL per-chain superposition")
    b_ok = report(ok, f"POSITION CORRECT (fnat >= {args.fnat_min})", key="ca_dev")
    report(bad, f"position wrong (fnat < {args.fnat_min})", key="ca_dev")

    if r_ok:
        med, n, pv = r_ok
        if b_ok:
            print(f"\n  backbone-level pocket deficit: {b_ok[0]:+.3f} A "
                  f"(p={b_ok[2]:.3f}, n={b_ok[1]})")
        print("\n  reading (rotamer level):")
        if med > 0.30:
            print(f"    -> (c) IS REAL. Where the interface position is already "
                  f"right, pocket-lining side chains are {med:+.2f} A worse than "
                  f"matched controls (p={pv:.3f}). A residue-level pair representation "
                  f"cannot express that, so this belongs on the denoiser side.")
        elif med < 0.10:
            print(f"    -> (c) IS NOT the failure. Pocket side chains are no "
                  f"worse than matched controls ({med:+.2f} A, p={pv:.3f}) once the position "
                  f"is right, so the deficit is (a) placement and z stays the "
                  f"right axis.")
        else:
            print(f"    -> INTERMEDIATE ({med:+.2f} A, p={pv:.3f}). Report the "
                  f"number, do not pick a side; n={n} is small.")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Symmetry-corrected ligand RMSD between a predicted and a deposited complex.

This closes the L-RMSD blocker that has been open since the first scoring pass.
The cause was never a bug in the arithmetic: the predicted CIF names its ligand
`LIG1` with atom names derived from the input SMILES, while the deposit uses the
CCD entry (`0AN`) with CCD atom names. There is no name correspondence to match
on, and matching by file order silently pairs unrelated atoms.

MGBench solves this with OpenStructure's `--substructure-match`, i.e. graph
matching rather than name matching. Neither OpenStructure nor the `DockQ` CLI
installs here (`DockQ` needs `Python.h`), but RDKit is already present because
boltz depends on it, so the same idea is implemented directly:

  1. perceive a bond graph for each ligand from its 3-D coordinates
  2. find the graph isomorphism between them, over ALL automorphisms
  3. report the lowest RMSD over those mappings

Step 3 is what "symmetry-corrected" means: a phenyl ring flipped 180 degrees is
the same pose, and a naive atom-order RMSD would score it as badly wrong.

The ligand is NOT re-superposed. The caller aligns the two structures on the
protein first, so this measures where the glue actually sits relative to the
proteins — which is the quantity of interest, and what MGBench's MG metric
reports.
"""
from __future__ import annotations

import numpy as np

_WARNED = False


def _mol_from_xyz(xyz, elems):
    """Build an RDKit mol from coordinates alone, perceiving connectivity by
    distance. Bond ORDERS are deliberately not perceived — they need formal
    charges to come out right, they fail on metals and unusual groups, and for
    graph matching the connectivity plus element identity is enough."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    m = Chem.RWMol()
    conf = Chem.Conformer(len(xyz))
    for i, (e, p) in enumerate(zip(elems, xyz)):
        sym = e.capitalize() if len(e) > 1 else e.upper()
        try:
            atom = Chem.Atom(sym)
        except Exception:                                      # noqa: BLE001
            atom = Chem.Atom(6)
        m.AddAtom(atom)
        conf.SetAtomPosition(i, [float(c) for c in p])
    mol = m.GetMol()
    mol.AddConformer(conf)
    try:
        rdDetermineBonds.DetermineConnectivity(mol)
    except Exception:                                          # noqa: BLE001
        return None
    return mol


def _hungarian(pred, nat, pe, ne):
    """Element-wise optimal assignment — the fallback when graph matching fails.

    This is a LOWER BOUND on the symmetry-corrected RMSD: it is free to pair any
    two atoms of the same element regardless of connectivity, so it can only be
    optimistic. Reported separately so a fallback value is never silently mixed
    with a graph-matched one.
    """
    from scipy.optimize import linear_sum_assignment

    tot, n = 0.0, 0
    for el in set(pe):
        pi = [i for i, e in enumerate(pe) if e == el]
        ni = [i for i, e in enumerate(ne) if e == el]
        if not pi or not ni or len(pi) != len(ni):
            return None
        d = np.linalg.norm(pred[pi][:, None] - nat[ni][None], axis=-1)
        r, c = linear_sum_assignment(d)
        tot += float((d[r, c] ** 2).sum())
        n += len(r)
    return float(np.sqrt(tot / n)) if n else None


def ligand_rmsd(pred_xyz, pred_elems, nat_xyz, nat_elems, max_matches=50000):
    """Return (rmsd, method). `pred_xyz` must already be in the native frame.

    method is "graph" when the isomorphism was found, "assignment" for the
    element-wise fallback (optimistic), or None when neither applies.
    """
    global _WARNED
    pred_xyz = np.asarray(pred_xyz, float)
    nat_xyz = np.asarray(nat_xyz, float)
    pe = [e.upper() for e in pred_elems]
    ne = [e.upper() for e in nat_elems]
    if len(pe) != len(ne) or sorted(pe) != sorted(ne):
        return None, None                     # different molecule, not scoreable

    pm = _mol_from_xyz(pred_xyz, pe)
    nm = _mol_from_xyz(nat_xyz, ne)
    if pm is not None and nm is not None:
        try:
            matches = pm.GetSubstructMatches(nm, uniquify=False,
                                             useChirality=False,
                                             maxMatches=max_matches)
        except Exception:                                      # noqa: BLE001
            matches = ()
        if matches:
            best = min(
                float(np.sqrt(((pred_xyz[list(mp)] - nat_xyz) ** 2)
                              .sum(-1).mean()))
                for mp in matches)
            return best, "graph"

    if not _WARNED:
        print("  (ligand graph match failed somewhere — falling back to "
              "element-wise assignment, which is a lower bound)")
        _WARNED = True
    return _hungarian(pred_xyz, nat_xyz, pe, ne), "assignment"

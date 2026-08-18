#!/usr/bin/env python
"""Score the vanilla-backbone pilot predictions against the deposited structures.

Metrics, chosen so none of them depends on small-molecule atom correspondence
(that is what broke L-RMSD in the earlier zero-shot pass: Boltz names ligand
atoms from the SMILES-derived reference conformer, the deposited entry names
them from the CCD, and the two namings simply do not line up):

  fnat    fraction of native CB-CB interface contacts (<8 A) recovered
  irmsd   RMSD over interface residues after interface-only superposition
  lrms    DockQ's L_rms - superpose on the RECEPTOR (larger chain), then RMSD
          of the LIGAND CHAIN (smaller protein). Protein residues only, so it
          needs no small-molecule mapping.
  dockq   (fnat + 1/(1+(lrms/8.5)^2) + 1/(1+(irmsd/1.5)^2)) / 3

  bridge  does the small molecule touch BOTH protein chains (<4.5 A)? This is
          the definition of a glue, and it is a set property of the ligand's
          atoms, so again no correspondence is needed.
  pocket  Jaccard overlap between the native and predicted sets of protein
          residues within 4.5 A of any ligand atom - "is the glue in the right
          pocket", measured without matching a single ligand atom.

Chain assignment enumerates every admissible native/predicted chain pair and
keeps the best, because asymmetric units hold several copies and greedy
matching silently fabricates failures (this cost us a bogus 55.7% "unusable"
rate on MGBench once already).
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

from ligand_rmsd import ligand_rmsd
from difflib import SequenceMatcher
from itertools import permutations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
       "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
       "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
       "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O"}
# Modified residues are deposited as HETATM but are POLYMER, not ligands.
# Missing them shortened 14-3-3 phosphopeptides from 11 residues to 7 and, worse,
# made them candidate "ligands" competing with the actual glue.
MODRES = {"SEP": "S", "TPO": "T", "PTR": "Y", "CSO": "C", "CSD": "C",
          "CME": "C", "OCS": "C", "KCX": "K", "MLY": "K", "MLZ": "K",
          "M3L": "K", "ALY": "K", "LLP": "K", "HIC": "H", "MHS": "H",
          "TYS": "Y", "NEP": "H", "SAC": "S", "AAR": "R", "CIR": "R",
          "DAL": "A", "DLE": "L", "DVA": "V", "DPR": "P", "DSN": "S",
          "HYP": "P", "PCA": "E", "FME": "M", "NLE": "L", "ABA": "A",
          "AIB": "A", "SAR": "G", "ORN": "K", "DAB": "K", "MVA": "V"}
AA3 = {**AA3, **MODRES}
CAPS = {"NH2", "ACE", "FOR", "NME"}   # terminal caps: neither residue nor ligand
JUNK = {"HOH", "WAT", "ZN", "MG", "NA", "CL", "CA", "K", "MN", "FE", "CU", "NI",
        "CD", "SO4", "PO4", "GOL", "EDO", "PEG", "PGE", "1PE", "P6G", "TRS",
        "MES", "EPE", "ACT", "IPA", "BME", "NO3", "FMT", "CO", "SR"}
JUNK |= CAPS
CONTACT = 8.0
LIG_CUT = 4.5
MIN_CHAIN = 4      # 14-3-3 partners are 7-30mer peptides; 10 dropped 30 MGBench rows


def _open_text(path: Path):
    """Text handle for a structure file, transparently gunzipping `.cif.gz`.

    RCSB serves gzipped mmCIF and the new-PDB collection kept it that way; read
    as plain text the gzip magic bytes silently parse as zero ATOM records,
    which would look like an empty structure rather than an error.
    """
    if path.suffix.lower() == ".gz":
        import gzip
        return gzip.open(path, "rt", errors="ignore")
    return path.open(errors="ignore")


def _stem_suffix(path: Path) -> str:
    p = path.with_suffix("") if path.suffix.lower() == ".gz" else path
    return p.suffix.lower()


def _rows_cif(path):
    cols, rows, inloop = [], [], False
    for ln in _open_text(path):
        s = ln.strip()
        if s.startswith("_atom_site."):
            cols.append(s.split(".", 1)[1]); inloop = True; continue
        if inloop:
            if s.startswith(("#", "loop_", "_")):
                if cols and rows:
                    break
                continue
            if s:
                f = s.split()
                if len(f) >= len(cols):
                    rows.append(f)
    i = {c: k for k, c in enumerate(cols)}

    def col(*names):
        for n in names:
            if n in i:
                return i[n]
        raise KeyError(names)
    return rows, (col("group_PDB"), col("auth_asym_id", "label_asym_id"),
                  col("auth_comp_id", "label_comp_id"),
                  col("auth_seq_id", "label_seq_id"),
                  col("label_atom_id", "auth_atom_id"),
                  col("Cartn_x"), col("Cartn_y"), col("Cartn_z"),
                  col("type_symbol"))


def iter_atoms(path: Path):
    if _stem_suffix(path) in (".cif", ".mmcif"):
        rows, (g, c, rn, si, an, x, y, z, el) = _rows_cif(path)
        for r in rows:
            yield (r[g], r[c], r[rn], r[si], r[an],
                   (float(r[x]), float(r[y]), float(r[z])), r[el].upper())
    else:
        for ln in _open_text(path):
            rec = ln[:6].strip()
            if rec not in ("ATOM", "HETATM"):
                continue
            yield (rec, ln[21], ln[17:20].strip(), ln[22:27].strip(),
                   ln[12:16].strip(),
                   (float(ln[30:38]), float(ln[38:46]), float(ln[46:54])),
                   (ln[76:78].strip() or ln[12:16].strip()[:1]).upper())


def load(path: Path):
    """chains: id -> {seq, rep(CB), all(atoms)}   ligands: (chain,res,idx) -> xyz[]"""
    ch, het, seen = {}, defaultdict(list), set()
    het_el = defaultdict(Counter)
    het_ea = defaultdict(list)      # per-ATOM element, parallel to het[k]
    allat = defaultdict(list)
    res_at = defaultdict(lambda: defaultdict(list))   # chain -> resid -> atoms
    for rec, c, rn, si, an, xyz, el in iter_atoms(path):
        # `rn in AA3` rather than `rec == "ATOM"`: modified residues carry the
        # HETATM record but belong to the chain.
        if rn in AA3:
            if el != "H":
                allat[c].append(xyz)
                res_at[c][si].append(xyz)
            if an == "CB" or (rn == "GLY" and an == "CA"):
                key = (c, si)
                if key in seen:
                    continue
                seen.add(key)
                d = ch.setdefault(c, {"seq": [], "rep": [], "rid": []})
                d["seq"].append(AA3[rn]); d["rep"].append(xyz); d["rid"].append(si)
        elif rec == "HETATM" and rn not in JUNK and el != "H":
            het[(c, rn, si)].append(xyz)
            het_el[(c, rn, si)][el] += 1
            het_ea[(c, rn, si)].append(el)
    for c, d in ch.items():
        d["seq"] = "".join(d["seq"])
        d["rep"] = np.array(d["rep"], float)
        d["all"] = np.array(allat.get(c, []), float)
        d["res_atoms"] = [np.array(res_at[c][r], float) for r in d["rid"]]
    return ch, {k: {"xyz": np.array(v, float), "name": k[1],
                    "elems": het_el[k], "elem_list": het_ea[k]}
                for k, v in het.items()}


def map_to_query(native_seq: str, query: str):
    m = {}
    for a, b, n in SequenceMatcher(None, native_seq, query,
                                   autojunk=False).get_matching_blocks():
        for k in range(n):
            m[a + k] = b + k
    return m


def coverage(native_seq, query):
    return len(map_to_query(native_seq, query)) / max(len(native_seq), 1)


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T, pc, qc


MIN_LIG_ATOMS = 8


def expected_ligand(row):
    """What the glue should look like, from our own annotation."""
    smi = [e["ligand"]["smiles"] for e in row["sequences"] if "ligand" in e]
    want = {"ccd": row.get("ligand_ccd"),
            "heavy": row.get("qc", {}).get("smiles_heavy"), "elems": None}
    if smi:
        try:
            from rdkit import Chem, RDLogger
            RDLogger.DisableLog("rdApp.*")
            m = Chem.MolFromSmiles(smi[0])
            if m:
                want["heavy"] = m.GetNumHeavyAtoms()
                want["elems"] = Counter(a.GetSymbol().upper()
                                        for a in m.GetAtoms())
        except Exception:                                       # noqa: BLE001
            pass
    return want


def _identity(g, want):
    """How well a HETATM group matches the glue we expect. Higher is better."""
    if want.get("ccd") and g["name"] == want["ccd"]:
        return 1000                                   # CCD code is decisive
    sc = 0.0
    if want.get("heavy"):
        sc -= abs(len(g["xyz"]) - want["heavy"]) * 3   # size
    if want.get("elems"):
        seen, exp = g["elems"], want["elems"]
        sc -= sum(abs(seen.get(e, 0) - exp.get(e, 0))
                  for e in set(seen) | set(exp))       # composition
    return sc


def _elem_list(g):
    """Element per atom, in the same order as `xyz`.

    Must come from the per-atom list, not from the `elems` Counter: expanding a
    Counter loses the file order, so element labels would be paired with the
    wrong coordinates and the graph matcher would build a nonsense molecule.
    """
    e = g.get("elem_list")
    if e and len(e) == len(g["xyz"]):
        return list(e)
    return [""] * len(g["xyz"])


def pick_ligand(het, ca, cb, want=None):
    """Choose the right MOLECULE, then the right COPY of it.

    Two separate failure modes, and using proximity alone only fixes the second:

      wrong molecule - 8VOJ holds both UM171 (the glue) and IP6 (a cofactor),
        and 8BU5 holds the glue plus citrate. "Biggest" or "closest" can pick
        either. We know what the glue should be, so match its CCD code, and
        failing that its heavy-atom count and element composition.
      wrong copy - asymmetric units hold several copies of the assembly, each
        with its own ligand (8BU4 has 3), so the chosen copy must be the one
        beside the chain pair we are scoring, 45 A away otherwise.

    So: rank by identity first, break ties by distance to both chains.
    """
    cands = [g for g in het.values() if len(g["xyz"]) >= MIN_LIG_ATOMS]         or list(het.values())
    if not cands:
        return None
    if want:
        best_id = max(_identity(g, want) for g in cands)
        cands = [g for g in cands if _identity(g, want) >= best_id - 1e-9]

    def spread(g):
        v = g["xyz"]
        return max(np.linalg.norm(ca[:, None] - v[None], axis=-1).min(),
                   np.linalg.norm(cb[:, None] - v[None], axis=-1).min())
    return min(cands, key=spread)


def read_sdf(path: Path):
    """MGTBind ships the protein as .pdb and the ligand as a separate .sdf."""
    try:
        lines = path.read_text(errors="ignore").splitlines()
        n = int(lines[3][:3])
        xyz = []
        for ln in lines[4:4 + n]:
            f = ln.split()
            if f[3].upper() != "H":
                xyz.append((float(f[0]), float(f[1]), float(f[2])))
        return np.array(xyz, float) if xyz else None
    except Exception:                                          # noqa: BLE001
        return None


def load_native(base: Path):
    """Resolve a structure_path that may be a file or an MGTBind directory."""
    if not base.is_dir():
        return load(base)
    prot = (sorted(base.glob("*_protein.pdb")) or sorted(base.glob("*.pdb"))
            or sorted(base.glob("*.cif")))
    if not prot:
        return {}, {}
    nat, het = load(prot[0])
    for sdf in sorted(base.glob("*ligand*.sdf")):
        xyz = read_sdf(sdf)
        if xyz is not None:
            het[("L", "LIG", sdf.stem)] = {"xyz": xyz, "name": "LIG",
                                           "elems": Counter(),
                                           "elem_list": []}
    return nat, het


def score(nat, nhet, prd, phet, natc, prdc, queries, want=None):
    arrays = []
    for qi in range(2):
        nq = map_to_query(nat[natc[qi]]["seq"], queries[qi])
        pq = map_to_query(prd[prdc[qi]]["seq"], queries[qi])
        inv = {v: k for k, v in pq.items()}
        pairs = sorted((ni, inv[qp]) for ni, qp in nq.items() if qp in inv)
        if len(pairs) < MIN_CHAIN:
            return None
        ni = np.array([p[0] for p in pairs]); pi = np.array([p[1] for p in pairs])
        arrays.append((nat[natc[qi]]["rep"][ni], prd[prdc[qi]]["rep"][pi],
                       [nat[natc[qi]]["res_atoms"][j] for j in ni],
                       [prd[prdc[qi]]["res_atoms"][j] for j in pi]))
    (an, ap, ana, apa), (bn, bp, bna, bpa) = arrays

    dn = np.linalg.norm(an[:, None] - bn[None], axis=-1)
    dp = np.linalg.norm(ap[:, None] - bp[None], axis=-1)
    native = dn < CONTACT
    n_nat = int(native.sum())
    if n_nat == 0:
        return None
    fnat = float((dp[native] < CONTACT).mean())

    ia, ib = np.where(native.any(1))[0], np.where(native.any(0))[0]
    irmsd = np.nan
    if len(ia) >= 3 and len(ib) >= 3:
        Pi = np.vstack([ap[ia], bp[ib]]); Qi = np.vstack([an[ia], bn[ib]])
        R, pc, qc = kabsch(Pi, Qi)
        irmsd = float(np.sqrt((((Pi - pc) @ R.T + qc - Qi) ** 2).sum(1).mean()))

    # DockQ L_rms: superpose on the receptor (larger chain), RMSD of the other
    if len(an) >= len(bn):
        rec_n, rec_p, lig_n, lig_p = an, ap, bn, bp
    else:
        rec_n, rec_p, lig_n, lig_p = bn, bp, an, ap
    R, pc, qc = kabsch(rec_p, rec_n)
    lrms = float(np.sqrt((((lig_p - pc) @ R.T + qc - lig_n) ** 2).sum(1).mean()))
    dockq = (fnat + 1 / (1 + (lrms / 8.5) ** 2)
             + 1 / (1 + ((irmsd if irmsd == irmsd else 99) / 1.5) ** 2)) / 3

    # ligand placement, correspondence-free
    out = {"fnat": fnat, "irmsd": irmsd, "lrms": lrms, "dockq": float(dockq),
           "n_native": n_nat, "aligned": [len(an), len(bn)]}
    ng = pick_ligand(nhet, nat[natc[0]]["all"], nat[natc[1]]["all"], want)
    nl = ng["xyz"] if ng is not None else None
    # The prediction names its ligand LIG/LIG1, never the CCD code, so identity
    # here rests on size and composition only.
    pw = dict(want or {}); pw["ccd"] = None
    pg = pick_ligand(phet, prd[prdc[0]]["all"], prd[prdc[1]]["all"], pw)
    pl = pg["xyz"] if pg is not None else None
    if nl is not None and pl is not None:
        # whole-complex frame so both chains' pockets are comparable
        Rw, pcw, qcw = kabsch(np.vstack([ap, bp]), np.vstack([an, bn]))
        plw = (pl - pcw) @ Rw.T + qcw

        def pocket(lig, ra, rb):
            """Residue is in the pocket if ANY of its heavy atoms is within
            LIG_CUT of any ligand atom. CB-only undercounts badly: the contact
            is made by the side chain, not by CB."""
            def hit(res):
                return {i for i, at in enumerate(res) if len(at)
                        and np.linalg.norm(at[:, None] - lig[None],
                                           axis=-1).min() < LIG_CUT}
            return hit(ra), hit(rb)
        npa, npb = pocket(nl, ana, bna)
        # The PREDICTED pocket must be computed in the PREDICTED frame. Using the
        # Kabsch-transformed ligand against untransformed predicted chains made
        # every pocket empty while lig_centroid_shift said 0.45 A.
        ppa, ppb = pocket(pl, apa, bpa)
        u = len(npa | ppa) + len(npb | ppb)
        out["pocket_jaccard"] = float((len(npa & ppa) + len(npb & ppb)) / u) if u else 0.0
        out["bridge_native"] = bool(npa and npb)
        out["bridge_pred"] = bool(ppa and ppb)
        out["lig_centroid_shift"] = float(np.linalg.norm(plw.mean(0) - nl.mean(0)))
        out["n_lig_atoms"] = [len(nl), len(pl)]

        # Symmetry-corrected ligand RMSD in the receptor frame — the analogue of
        # MGBench's MG metric, and the quantity our name-based L-RMSD could
        # never produce. `plr` is the prediction superposed on the RECEPTOR
        # (the larger chain), matching how ligand RMSD is defined in docking
        # evaluation; `plw` above uses the whole-complex frame and is kept for
        # the pocket comparison, which needs both chains treated alike.
        plr = (pl - pc) @ R.T + qc
        rms, how = ligand_rmsd(plr, _elem_list(pg), nl, _elem_list(ng))
        if rms is not None:
            out["lig_rmsd"] = rms
            out["lig_rmsd_method"] = how
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", type=Path, default=DATA / "pilot" / "preds")
    ap.add_argument("--jsonl", type=Path,
                    default=DATA / "pilot" / "pilot_cache_input.jsonl")
    ap.add_argument("--out", type=Path, default=DATA / "pilot" / "scores.jsonl")
    ap.add_argument("--model-index", type=int, default=None,
                    help="score ONLY sample N instead of taking the best over "
                         "all samples. MGBench scores the single top-ranked "
                         "model, so best-of-5 is not comparable to it; "
                         "averaging the per-sample runs gives an unbiased "
                         "estimate of a top-1 with no ranking signal.")
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.jsonl.open(encoding="utf-8")]
    res, miss_pred, miss_nat, unscored = [], 0, 0, 0
    for r in rows:
        cid = r["complex_id"]
        # BoltzWriter nests each record: <out>/<id>/<id>_model_N.cif
        pat = ("_model_*.cif" if args.model_index is None
               else f"_model_{args.model_index}.cif")
        cands_p = sorted(args.preds.glob(f"{cid}/{cid}{pat}")) \
            or sorted(args.preds.glob(f"{cid}{pat}"))
        if not cands_p:
            miss_pred += 1
            continue
        native = DATA / r["structure_path"]
        if not native.exists():
            miss_nat += 1
            continue
        nat, nhet = load_native(native)
        want = expected_ligand(r)
        queries = [e["protein"]["sequence"] for e in r["sequences"]
                   if "protein" in e]
        if len(queries) < 2:
            unscored += 1
            continue
        ncand = []
        for q in queries:
            c = [(coverage(d["seq"], q), n) for n, d in nat.items()
                 if len(d["seq"]) >= MIN_CHAIN]
            ncand.append([n for cov, n in sorted(c, reverse=True) if cov > 0.6])
        if not all(ncand):
            unscored += 1
            continue

        best = None
        for pth in cands_p:                       # every diffusion sample
            prd, phet = load(pth)
            pcand = []
            for q in queries:
                c = [(coverage(d["seq"], q), n) for n, d in prd.items()
                     if len(d["seq"]) >= MIN_CHAIN]
                pcand.append([n for cov, n in sorted(c, reverse=True) if cov > 0.6])
            if not all(pcand):
                continue
            for na in ncand[0][:4]:
                for nb in ncand[1][:4]:
                    if na == nb:
                        continue
                    for pa in pcand[0][:2]:
                        for pb in pcand[1][:2]:
                            if pa == pb:
                                continue
                            s = score(nat, nhet, prd, phet, (na, nb), (pa, pb),
                                      queries, want)
                            if s and (best is None or s["dockq"] > best["dockq"]):
                                best = {**s, "model": pth.name,
                                        "chains": [na, nb, pa, pb]}
        if best is None:
            unscored += 1
            continue
        best.update(complex_id=cid, role=r["role"],
                    stratum=r.get("pilot_stratum"), n_tokens=r["n_tokens"],
                    ligand_ccd=r.get("ligand_ccd"),
                    grade=r.get("qc", {}).get("interface", {}).get("grade"))
        res.append(best)

    with args.out.open("w", encoding="utf-8") as f:
        for x in res:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"scored {len(res)}  |  no prediction {miss_pred}  "
          f"no native {miss_nat}  unscorable {unscored}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()

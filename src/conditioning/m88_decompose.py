#!/usr/bin/env python3
"""E-M1 판독 (서버 실행) — MG 실패를 **컨포머**와 **배치**로 분해한다.

복합체마다 세 값을 나란히 놓는다.
  floor   Boltz 캐시가 그 분자에 대해 낼 수 있는 최선 (data/_floor_all88.json, 추론 없음)
  shape   모델이 **실제로 낸** 리간드의 모양 오차 (예측 리간드를 등재에 강체 정렬한 RMSD)
  actual  채점된 lig_rmsd (전체 프레임 — 모양 + 배치)

읽는 법
  shape ≈ floor  → 컨포머는 낼 수 있는 만큼 냈다. 남은 것은 배치다
  shape ≫ floor  → 더 나은 컨포머가 캐시에 있는데 못 골랐다. 컨포머 선택이 지렛대다
  actual ≫ shape → 배치가 병목. 리간드 원자 앵커가 곧바로 다음 팔이다
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts_cache")
from random_null import build_ligands, load_atoms  # noqa: E402

from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import rdDetermineBonds  # noqa: E402

RDLogger.DisableLog("rdApp.*")

CIF = Path("data/MG-PDB & MGBench/cif_files/MGD")


def kabsch_rmsd(P, Q):
    P = P - P.mean(0)
    Q = Q - Q.mean(0)
    V, S, W = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(V @ W))
    R = V @ np.diag([1.0, 1.0, d]) @ W
    return float(np.sqrt((((P @ R) - Q) ** 2).sum(1).mean()))


def mol_from(xyz, el):
    m = Chem.RWMol()
    conf = Chem.Conformer(len(xyz))
    for i, (e, c) in enumerate(zip(el, xyz)):
        try:
            a = Chem.Atom(e.capitalize())
        except Exception:                                      # noqa: BLE001
            a = Chem.Atom(6)
        m.AddAtom(a)
        conf.SetAtomPosition(i, [float(v) for v in c])
    mm = m.GetMol()
    mm.AddConformer(conf)
    try:
        rdDetermineBonds.DetermineConnectivity(mm)
    except Exception:                                          # noqa: BLE001
        return None
    return mm


def shape_error(pxyz, pel, nxyz, nel):
    """예측 리간드를 등재 리간드에 강체 정렬한 최소 RMSD (그래프 자기동형 전부 최소화)."""
    if sorted(pel) != sorted(nel):
        return None, "조성 불일치 %d/%d" % (len(pel), len(nel))
    pm, nm = mol_from(pxyz, pel), mol_from(nxyz, nel)
    if pm is None or nm is None:
        return None, "연결성 실패"
    mt = pm.GetSubstructMatches(nm, uniquify=False, useChirality=False, maxMatches=200000)
    if not mt:
        return None, "그래프 정합 없음"
    P, Q = np.asarray(pxyz, float), np.asarray(nxyz, float)
    return min(kabsch_rmsd(P[list(m)], Q) for m in mt), "정합 %d" % len(mt)


def lig_of(cifpath, want=None):
    atoms = load_atoms(cifpath)
    ligs = build_ligands(atoms, min_heavy=10)
    if not ligs:
        return None
    byk = {}
    for a in atoms:
        if a["seq"] != ".":
            continue
        byk.setdefault(a["asym"] + "|" + a["auth_seq"], []).append(a)
    cand = []
    for k, L in ligs.items():
        if want and L["comp"] != want:
            continue
        rows = byk.get(k, [])
        el = ["".join(c for c in r["atom"] if c.isalpha())[:1] for r in rows]
        cand.append((L["comp"], np.asarray([r["xyz"] for r in rows], float), el, len(rows)))
    if not cand:
        return None
    cand.sort(key=lambda t: -t[3])
    return cand[0]


def main():
    arm = sys.argv[1] if len(sys.argv) > 1 else "m88"
    sd = sys.argv[2] if len(sys.argv) > 2 else "17"
    floors = {d["pdb"]: d for d in json.load(open("data/_floor_all88.json", encoding="utf-8"))}
    sc = {}
    p = "data/m88_score_s%s_%s.jsonl" % (sd, arm)
    if os.path.exists(p):
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            sc[re.sub(r"^(MGBENCH|NEWPDB|MGD)_", "", r["complex_id"]).split("_")[0].upper()] = r

    base = Path("data/m88_flat/s%s/%s" % (sd, arm))
    rows = []
    for d in sorted(os.listdir(base)) if base.is_dir() else []:
        pdb = re.sub(r"^MGBENCH_", "", d).upper()
        fl = floors.get(pdb)
        if not fl:
            continue
        cifs = sorted((base / d).glob("*.cif"))
        nat = CIF / (pdb + ".cif")
        if not cifs or not nat.exists():
            continue
        pr = lig_of(cifs[0], fl["ccd"]) or lig_of(cifs[0])
        na = lig_of(nat, fl["ccd"])
        if pr is None or na is None:
            continue
        sh, note = shape_error(pr[1], pr[2], na[1], na[2])
        r = sc.get(pdb, {})
        act = r.get("lig_rmsd")
        rows.append(dict(pdb=pdb, ccd=fl["ccd"], floor=fl["floor"],
                         shape=sh, actual=float(act) if act is not None else None,
                         note=note))
        print("%-6s %-6s floor %5.2f  shape %s  actual %s   (%s)"
              % (pdb, fl["ccd"], fl["floor"],
                 "%5.2f" % sh if sh is not None else "  -  ",
                 "%6.2f" % float(act) if act is not None else "   -  ", note), flush=True)

    ok = [r for r in rows if r["shape"] is not None and r["actual"] is not None]
    if not ok:
        print("\n측정 가능한 행 없음"); return
    F = np.array([r["floor"] for r in ok])
    S = np.array([r["shape"] for r in ok])
    A = np.array([r["actual"] for r in ok])
    print("\n=== %s · 분해 (n=%d) ===" % (arm, len(ok)))
    print("  floor  중앙 %.2f A   (<2.0: %d)" % (np.median(F), (F < 2).sum()))
    print("  shape  중앙 %.2f A   (<2.0: %d)" % (np.median(S), (S < 2).sum()))
    print("  actual 중앙 %.2f A   (<2.0: %d = MG 통과)" % (np.median(A), (A < 2).sum()))
    print("\n  shape - floor  중앙 %+.2f A   <- 컨포머 선택으로 남은 여유"
          % np.median(S - F))
    print("  actual - shape 중앙 %+.2f A   <- 배치 오차" % np.median(A - S))
    lost_shape = int(((F < 2) & (S >= 2)).sum())
    lost_place = int(((S < 2) & (A >= 2)).sum())
    print("\n  도달 가능(floor<2)인데 컨포머에서 잃은 것 : %d" % lost_shape)
    print("  컨포머는 맞았는데(shape<2) 배치에서 잃은 것: %d" % lost_place)
    json.dump(rows, open("data/_m88_decomp_%s.json" % arm, "w"), indent=1)


if __name__ == "__main__":
    main()

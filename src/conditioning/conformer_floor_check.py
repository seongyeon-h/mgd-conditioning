#!/usr/bin/env python
"""E-R3 · 컨포머 하한 직접 재현.

에이전트 주장: 예측된 글루를 **강체 자유도를 없앤 채**(최적 회전·평행이동 허용) 등재 글루에
겹쳐도 중앙 2.04 A 어긋나 있고, 배치 오차 이전에 11/22 가 이미 2 A 문턱을 넘는다.
사실이면 MG 의 도달 가능 분모는 22 가 아니라 약 11 이고, 배치를 아무리 고쳐도 MG 는 못 넘는다.
논문 수치의 해석을 바꾸는 주장이므로 직접 재현한다.

방법
  1. 예측 CIF 와 등재 CIF 에서 같은 리간드의 중원자 좌표를 뽑는다.
  2. 원소 조성이 같은지 확인한다(다르면 건너뛴다 --- 비교 자체가 성립 안 함).
  3. 좌표에서 연결성을 인지해 두 분자 그래프를 만들고, **모든 자동동형**에 대해
     Kabsch 정렬 후 RMSD 를 최소화한다. 이것이 '내부 구조만의' 오차, 곧 하한이다.
  4. 이 하한이 2 A 를 넘으면 그 복합체는 배치를 완벽히 맞춰도 MG 를 통과할 수 없다.

ligand_rmsd.py 의 그래프 정합을 재사용하되, 그쪽은 **정렬 없이** RMSD 를 재므로
여기서는 Kabsch 를 직접 넣는다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from random_null import build_ligands, load_atoms  # noqa: E402

try:
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds
except Exception as e:                                        # noqa: BLE001
    print("rdkit 필요:", e); raise SystemExit(1)

CIF_NAT = Path(r"C:/Users/Hwang/Desktop/황성연/aigen/data/MG-PDB & MGBench/cif_files/MGD")
PRED = Path(r"C:/Users/Hwang/Desktop/황성연/aigen/data/ec_pred")   # 서버에서 받아 둘 곳

R = ["7EG1", "8EWV", "8JYC", "8JYE", "8OV6", "8PPZ", "8TBF", "8TBG", "8TBH", "8TBI",
     "8TBK", "8TBM", "8TBN", "8TNQ", "8TNR", "8VOJ", "9BGH", "9BHO", "9BHP", "9BHQ",
     "9BI1", "9BI2"]


def kabsch_rmsd(P, Q):
    """P 를 Q 에 최적 정렬한 뒤의 RMSD."""
    P = P - P.mean(0); Q = Q - Q.mean(0)
    V, S, W = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(V @ W))
    D = np.diag([1.0, 1.0, d])
    R_ = V @ D @ W
    return float(np.sqrt((((P @ R_) - Q) ** 2).sum(1).mean()))


def mol_from(xyz, elems):
    m = Chem.RWMol()
    conf = Chem.Conformer(len(xyz))
    for i, (e, c) in enumerate(zip(elems, xyz)):
        try:
            a = Chem.Atom(e.capitalize())
        except Exception:                                     # noqa: BLE001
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


def floor_rmsd(pxyz, pel, nxyz, nel, max_matches=200000):
    if sorted(pel) != sorted(nel):
        return None, "조성 불일치 (%d vs %d)" % (len(pel), len(nel))
    pm, nm = mol_from(pxyz, pel), mol_from(nxyz, nel)
    if pm is None or nm is None:
        return None, "연결성 인지 실패"
    matches = pm.GetSubstructMatches(nm, uniquify=False, useChirality=False,
                                     maxMatches=max_matches)
    if not matches:
        return None, "그래프 정합 없음"
    P = np.asarray(pxyz, float); Q = np.asarray(nxyz, float)
    best = min(kabsch_rmsd(P[list(mt)], Q) for mt in matches)
    return best, "정합 %d개" % len(matches)


def lig_of(cifpath, want_comp=None):
    """가교 리간드(또는 지정 CCD)의 중원자 좌표·원소."""
    atoms = load_atoms(cifpath)
    ligs = build_ligands(atoms, min_heavy=10)
    if not ligs:
        return None
    # 원소는 원자 이름에서 뽑는다 (파서가 type_symbol 로 필터링만 함)
    byk = {}
    for a in atoms:
        if a["seq"] != ".":
            continue
        k = a["asym"] + "|" + a["auth_seq"]
        byk.setdefault(k, []).append(a)
    cand = []
    for k, L in ligs.items():
        if want_comp and L["comp"] != want_comp:
            continue
        rows = byk.get(k, [])
        el = ["".join(ch for ch in r["atom"] if ch.isalpha())[:1] for r in rows]
        cand.append((L["comp"], np.asarray([r["xyz"] for r in rows], float), el, len(rows)))
    if not cand:
        return None
    cand.sort(key=lambda t: -t[3])
    return cand[0]


if __name__ == "__main__":
    rows = []
    for p in R:
        nat = CIF_NAT / (p + ".cif")
        pdir = PRED / ("MGBENCH_" + p)
        pred = None
        if pdir.exists():
            cifs = sorted(pdir.glob("*.cif"))
            pred = cifs[0] if cifs else None
        if pred is None or not nat.exists():
            rows.append(dict(pdb=p, skip="예측 또는 등재 없음")); continue
        n = lig_of(nat)
        if n is None:
            rows.append(dict(pdb=p, skip="등재 리간드 없음")); continue
        q = lig_of(pred, want_comp=n[0]) or lig_of(pred)
        if q is None:
            rows.append(dict(pdb=p, skip="예측 리간드 없음")); continue
        fl, note = floor_rmsd(q[1], q[2], n[1], n[2])
        rows.append(dict(pdb=p, comp=n[0], n_nat=n[3], n_pred=q[3],
                         floor=fl, note=note))

    ok = [r for r in rows if r.get("floor") is not None]
    print("복합체 %d / 실패 %d" % (len(ok), len(rows) - len(ok)))
    for r in rows:
        if r.get("floor") is not None:
            print("  %-6s %-7s 하한 %6.2f A   (%s)" % (r["pdb"], r["comp"], r["floor"], r["note"]))
        else:
            print("  %-6s SKIP %s" % (r["pdb"], r.get("skip") or r.get("note")))
    if ok:
        v = np.array([r["floor"] for r in ok])
        print("\n  중앙 하한 %.2f A | 2 A 초과 %d / %d" % (np.median(v), (v >= 2.0).sum(), len(v)))
    Path(r"C:/Users/Hwang/Desktop/황성연/aigen/data/conformer_floor_check.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

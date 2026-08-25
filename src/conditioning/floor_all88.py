#!/usr/bin/env python3
"""MG 도달 가능 천장을 MGBench-88 **전체**에 대해 잰다 — 추론 없이, 서버에서.

왜. 잔여 축에서 컨포머 하한을 **코호트 R 22개에만** 돌리고 "MG 천장 9/22"라고 적었다.
그건 가장 어려운 집합이다. 대표 수치 MG 36.2% 는 88개 위의 값인데, **88개의 천장을
확인한 적이 없다.** 이 스크립트가 그 구멍을 메운다.

방법. Boltz 캐시(`boltz_cache/mols/<CCD>.pkl`)는 각 리간드의 **생성 가능한 컨포머**를 담는다.
등재 글루의 중원자 좌표와 그 컨포머들을 강체 정렬(Kabsch)해 최소 RMSD 를 구한다.
이것이 **모델이 그 분자에 대해 낼 수 있는 최선의 모양**이고, 배치를 완벽히 맞춰도
이 값 아래로는 못 내려간다. ⇒ MG(<2 Å) 가 **원리적으로 가능한 복합체**를 센다.

정답 구조를 쓰지만 진단용이다 — 실행에는 쓰이지 않는다.
"""
from __future__ import annotations

import json
import os
import pickle
import re
import sys

import numpy as np

sys.path.insert(0, "scripts_cache")
from random_null import build_chains, build_ligands, load_atoms, min_dists  # noqa: E402

from rdkit import Chem, RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")

MOLS = "/data/aiffel/mgd/boltz_cache/mols"
CIF = "data/MG-PDB & MGBench/cif_files/MGD"
ROWS = "data/_mg88_rows.jsonl"


def kabsch(P, Q):
    P = P - P.mean(0)
    Q = Q - Q.mean(0)
    V, S, W = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(V @ W))
    R = V @ np.diag([1.0, 1.0, d]) @ W
    return float(np.sqrt((((P @ R) - Q) ** 2).sum(1).mean()))


def deposited_glue(pdb):
    """정본 가교 규칙: 두 단백질 사슬을 가장 강하게 잇는 비폴리머."""
    p = os.path.join(CIF, pdb + ".cif")
    if not os.path.exists(p):
        return None
    from pathlib import Path
    atoms = load_atoms(Path(p))
    chains = build_chains(atoms, min_res=5)
    ligs = build_ligands(atoms, min_heavy=10)
    if not ligs or len(chains) < 2:
        return None
    byk = {}
    for a in atoms:
        if a["seq"] != ".":
            continue
        byk.setdefault(a["asym"] + "|" + a["auth_seq"], []).append(a)
    best = None
    for k, L in ligs.items():
        lx = np.asarray(L["xyz"], float)
        cnt = [sum(1 for r in ch.values() if min_dists(r["atoms"], lx) < 8.0)
               for ch in chains.values()]
        cnt = [c for c in cnt if c]
        if len(cnt) < 2:
            continue
        bridge = min(sorted(cnt, reverse=True)[:2])
        if best is None or bridge > best[0]:
            best = (bridge, L["comp"], byk.get(k, []))
    if best is None or best[0] == 0:
        return None
    _, comp, rows = best
    names = [r["atom"] for r in rows]
    xyz = np.asarray([r["xyz"] for r in rows], float)
    keep = [i for i, n in enumerate(names) if not n.startswith("H")]
    return comp, [names[i] for i in keep], xyz[keep]


def cached_floor(ccd, names, xyz):
    """캐시 컨포머 중 등재에 가장 가까운 것의 RMSD. 원자 이름으로 대응시킨다."""
    p = os.path.join(MOLS, ccd + ".pkl")
    if not os.path.exists(p):
        return None, "캐시 없음"
    try:
        mol = pickle.load(open(p, "rb"))
    except Exception as e:                                    # noqa: BLE001
        return None, "로드 실패 %s" % type(e).__name__
    idx = {}
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 1:
            continue
        nm = None
        for k in ("name", "atom_name", "_Name"):
            if a.HasProp(k):
                nm = a.GetProp(k); break
        if nm:
            idx[nm.strip()] = a.GetIdx()
    if not idx:
        return None, "원자 이름 없음"
    pairs = [(idx[n], i) for i, n in enumerate(names) if n in idx]
    if len(pairs) < 6:
        return None, "대응 %d개뿐" % len(pairs)
    mi = [p[0] for p in pairs]
    di = [p[1] for p in pairs]
    Q = xyz[di]
    best = None
    n = mol.GetNumConformers()
    if n == 0:
        return None, "컨포머 0"
    for c in mol.GetConformers():
        P = np.asarray([list(c.GetAtomPosition(i)) for i in mi], float)
        r = kabsch(P, Q)
        if best is None or r < best:
            best = r
    return best, "%d 컨포머 · %d/%d 원자" % (n, len(pairs), len(names))


def main():
    ids = []
    seen = set()
    for l in open(ROWS, encoding="utf-8"):
        r = json.loads(l)
        p = re.sub(r"^(MGBENCH|NEWPDB|MGD)_", "", r["complex_id"]).split("_")[0].upper()
        if p not in seen:
            seen.add(p); ids.append(p)

    out, skipped = [], []
    for pdb in ids:
        g = deposited_glue(pdb)
        if g is None:
            skipped.append((pdb, "가교 글루 없음")); continue
        ccd, names, xyz = g
        f, note = cached_floor(ccd, names, xyz)
        if f is None:
            skipped.append((pdb, "%s %s" % (ccd, note))); continue
        out.append((pdb, ccd, f, len(names), note))
        print("%-6s %-6s floor %5.2f A  (%s)" % (pdb, ccd, f, note), flush=True)

    print("\n=== MGBench-88 · MG 도달 가능 천장 ===")
    print("측정 %d / 건너뜀 %d" % (len(out), len(skipped)))
    if out:
        v = np.array([o[2] for o in out])
        print("하한 중앙 %.2f A" % np.median(v))
        for t in (1.0, 1.5, 2.0, 2.5, 3.0):
            print("  < %.1f A : %2d / %d  (%.0f%%)"
                  % (t, (v < t).sum(), len(v), 100 * (v < t).mean()))
    for p, why in skipped[:12]:
        print("  SKIP %-6s %s" % (p, why))
    json.dump([dict(pdb=o[0], ccd=o[1], floor=o[2], n_atoms=o[3]) for o in out],
              open("data/_floor_all88.json", "w"), indent=1)
    print("saved data/_floor_all88.json")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""E-M4 준비 · 리간드를 **화학만으로** 두 쪽으로 가를 수 있는가.

왜. E-M2 가 확립한 앵커 채널은 오라클이다(등재 좌표에서 뽑는다). 배포하려면
"어느 리간드 원자가 어느 단백질 쪽인가"를 **좌표 없이** 알아야 한다.
분자 글루/PROTAC 에서는 그것이 원리적으로 화학 지식이다 —
한쪽이 E3 결합부(CRBN 이면 글루타르이미드), 다른 쪽이 표적 결합부다.

이 스크립트는 **그 전제가 이 벤치마크에서 성립하는지**만 본다. 아직 실험이 아니다.
  1. 알려진 E3 리간드 부분구조로 정합
  2. 정합된 원자 집합과, **등재에서 실제로 E3 쪽에 닿는 원자 집합**을 비교
     -> 화학 규칙이 실제 분할을 얼마나 맞히는가 (이것이 공급자 품질의 상한)

정답을 쓰지만 **규칙의 품질을 재기 위해서**다. 규칙 자체는 정답을 쓰지 않는다.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts_cache")
from random_null import build_chains, load_atoms  # noqa: E402

from rdkit import Chem, RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")

CIF = Path("data/MG-PDB & MGBench/cif_files/MGD")

# 알려진 E3 리간드 코어. SMARTS 는 보수적으로 — 못 맞히는 것은 못 맞힌다고 적는다.
E3_CORES = [
    ("glutarimide (CRBN)", "O=C1CCC(N2C(=O)c3ccccc3C2=O)C(=O)N1"),
    ("glutarimide-loose",  "O=C1CCC(N)C(=O)N1"),
    ("phthalimide",        "O=C1c2ccccc2C(=O)N1"),
    ("VHL hydroxyproline", "O[C@@H]1C[C@H](N(C1)C(=O)C)C(=O)N"),
    ("VHL-loose",          "OC1CC(NC1)C(=O)N"),
]


def yaml_smiles(base="data/yaml88_on"):
    out = {}
    for f in sorted(os.listdir(base)):
        if not f.endswith(".yaml"):
            continue
        pdb = re.sub(r"^MGBENCH_", "", f).replace(".yaml", "").upper()
        m = re.search(r"smiles:\s*'([^']+)'", open(os.path.join(base, f), encoding="utf-8").read())
        if m:
            out[pdb] = m.group(1)
    return out


def true_split(pdb, ccd):
    """등재에서 각 글루 원자가 어느 사슬에 더 가까운가 -> 참 분할."""
    p = CIF / (pdb + ".cif")
    if not p.exists():
        return None
    atoms = load_atoms(p)
    rows = [a for a in atoms if a["seq"] == "." and a["comp"] == ccd
            and not a["atom"].startswith("H")]
    if len(rows) < 6:
        return None
    byk = {}
    for a in rows:
        byk.setdefault(a["asym"] + "|" + a["auth_seq"], []).append(a)
    lrows = byk[max(byk, key=lambda k: len(byk[k]))]
    lxyz = np.asarray([r["xyz"] for r in lrows], float)
    names = [r["atom"] for r in lrows]

    chains = build_chains(atoms, min_res=5)
    scored = []
    for cid, ch in chains.items():
        A = np.vstack([np.asarray(r["atoms"], float) for r in ch.values()])
        d = np.sqrt(((lxyz[:, None, :] - A[None, :, :]) ** 2).sum(-1)).min(1)
        keys = sorted(ch.keys(), key=lambda s: int(s))
        scored.append((int((d < 5.0).sum()), ch[keys[0]]["auth_asym"], d))
    scored.sort(reverse=True)
    if len(scored) < 2 or scored[1][0] == 0:
        return None
    (_, a1, d1), (_, a2, d2) = scored[0], scored[1]
    side = {}
    for i, n in enumerate(names):
        if min(d1[i], d2[i]) > 6.0:
            continue
        side[n] = a1 if d1[i] <= d2[i] else a2
    return a1, a2, side


def main():
    smis = yaml_smiles()
    floors = {d["pdb"]: d["ccd"] for d in
              json.load(open("data/_floor_all88.json", encoding="utf-8"))}
    pats = [(n, Chem.MolFromSmarts(s) or Chem.MolFromSmiles(s)) for n, s in E3_CORES]
    pats = [(n, p) for n, p in pats if p is not None]

    hit, miss = [], []
    for pdb, smi in sorted(smis.items()):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            miss.append((pdb, "SMILES 파싱 실패")); continue
        found = None
        for nm, pat in pats:
            mt = m.GetSubstructMatch(pat)
            if mt:
                found = (nm, len(mt), m.GetNumHeavyAtoms()); break
        if found:
            hit.append((pdb, found[0], found[1], found[2]))
        else:
            miss.append((pdb, "E3 코어 미정합 (중원자 %d)" % m.GetNumHeavyAtoms()))

    print("=== 알려진 E3 리간드 코어 정합 (n=%d) ===" % len(smis))
    from collections import Counter
    print("정합 %d / 미정합 %d" % (len(hit), len(miss)))
    for k, v in Counter(h[1] for h in hit).most_common():
        print("  %-24s %d" % (k, v))
    frac = [h[2] / h[3] for h in hit]
    if frac:
        print("  코어가 분자에서 차지하는 비율 중앙 %.2f" % np.median(frac))
    print("\n미정합 표본:")
    for p, why in miss[:8]:
        print("  %-6s %s" % (p, why))

    print("\n=== 참 분할이 실제로 두 쪽으로 갈리는가 (정합된 것 중 표본) ===")
    n_ok = n_bad = 0
    for pdb, nm, ncore, ntot in hit[:20]:
        ccd = floors.get(pdb)
        if not ccd:
            continue
        ts = true_split(pdb, ccd)
        if ts is None:
            continue
        a1, a2, side = ts
        c = Counter(side.values())
        bal = min(c.values()) / max(1, sum(c.values()))
        (n_ok if bal >= 0.2 else n_bad).__int__()
        if bal >= 0.2:
            n_ok += 1
        else:
            n_bad += 1
        print("  %-6s %-6s  %s:%d  %s:%d   소수쪽 비율 %.2f"
              % (pdb, ccd, a1, c.get(a1, 0), a2, c.get(a2, 0), bal))
    print("\n  두 쪽이 실제로 갈리는 것(소수쪽 >=20%%): %d / %d" % (n_ok, n_ok + n_bad))


if __name__ == "__main__":
    main()

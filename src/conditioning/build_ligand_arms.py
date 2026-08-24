#!/usr/bin/env python
"""E-R7/E-R8 · MG 공략 — 검증된 장벽은 배치가 아니라 리간드의 내부 구조다.

측정된 사실 [직접, E-R3]: 예측 글루를 강체 자유도 없이 등재 글루에 겹쳐도 중앙 2.11 A
어긋나 있고 12/21 이 배치 오차 이전에 이미 2 A 를 넘는다. MG 를 통과한 4개는 하한이 전부
0.7 A 미만. ⇒ 배치를 아무리 고쳐도 MG 는 못 넘는다. 고쳐야 할 것은 컨포머다.
그리고 장벽은 한 분자에 몰려 있다 — ZNI(RMC-7977 마크로사이클), 22개 중 13개, 하한 1.30~3.80.

두 팔을 쌓는다. 기저는 c10 (리간드 기준 최적 팔: 중앙 lig_rmsd 7.25 대 c20 의 7.99 [직접]).

  lgc  SMILES -> ccd: 로 교체.
       Boltz 캐시에 ZNI 컨포머가 10개 있고 그중 최선이 등재 대비 1.67 A [에이전트] 인데
       모델 출력은 3.0~3.8 이다. **가진 것을 못 쓰고 있는가**를 가른다.
       부수 효과로 원자 이름이 CCD 규약으로 확정된다 --- lga 의 전제.

  lga  lgc + **분자 내 접촉 제약**.
       Boltz 파서에 같은 사슬 금지 가드가 없다 [직접] --- 리간드 원자 둘을 서로 제약할 수 있다.
       접촉 제약은 상한(max_distance)이므로 '가까워야 하는 쌍'만 걸 수 있다. 그래서
       **등재 구조에서 가깝지만(<=5 A) 결합 경로로는 먼(>=5 결합)** 쌍을 고른다 ---
       그것이 마크로사이클의 접힘을 정의하는 통과공간 접촉이다.
       오라클 팔이다(등재 내부 기하를 쓴다). 목적은 천장 확정: 내부 구조를 못박아도 MG 가
       안 움직이면 MG 는 조건화로 도달 가능한 양이 아니다.

🔴 사전등록 판정
  lgc 가 하한을 못 내리면(중앙 하한 개선 < 0.3 A) 컨포머 출처는 원인이 아니다.
  lga 에서 하한이 1 A 아래로 내려가는데도 MG 통과가 5/22 를 못 넘으면,
    남은 것은 배치이고 리간드 원자 앵커(단백질과의 접촉)로 넘어간다.
  lga 에서 MG 가 9/22 근처에 닿으면 도달 가능 천장을 사실상 채운 것이다.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from random_null import (build_chains, build_ligands, load_atoms,  # noqa: E402
                         min_dists)

from rdkit import Chem  # noqa: E402
from rdkit.Chem import rdDetermineBonds  # noqa: E402

CIF = Path(r"C:/Users/Hwang/Desktop/황성연/aigen/data/MG-PDB & MGBench/cif_files/MGD")

R = ["7EG1", "8EWV", "8JYC", "8JYE", "8OV6", "8PPZ", "8TBF", "8TBG", "8TBH", "8TBI",
     "8TBK", "8TBM", "8TBN", "8TNQ", "8TNR", "8VOJ", "9BGH", "9BHO", "9BHP", "9BHQ",
     "9BI1", "9BI2"]


def deposited_ligand(pdb):
    """가교 글루의 (CCD코드, 원자이름들, 좌표).

    🔴 '가장 큰 리간드'로 고르면 안 된다. 8VOJ 에서 그 규칙이 글루(A1ACV) 대신
    IHP(이노시톨 육인산, 보조인자)를 집었다 --- 이 프로젝트가 이미 두 번 낸 오류다.
    정본 규칙은 **두 단백질 사슬을 가장 강하게 가교하는 비폴리머**다(random_null 과 동일).
    """
    p = CIF / (pdb + ".cif")
    atoms = load_atoms(p)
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
        cnt = {}
        for cid, ch in chains.items():
            c = sum(1 for r in ch.values() if min_dists(r["atoms"], lx) < 8.0)
            if c:
                cnt[cid] = c
        if len(cnt) < 2:
            continue
        top = sorted(cnt.values(), reverse=True)[:2]
        bridge = min(top)
        if best is None or bridge > best[0]:
            best = (bridge, L["comp"], byk.get(k, []))
    if best is None or best[0] == 0:
        return None
    _, comp, rows = best
    names = [r["atom"] for r in rows]
    xyz = np.asarray([r["xyz"] for r in rows], float)
    return comp, names, xyz


def fold_pairs(names, xyz, near=5.0, min_bonds=5, k=12):
    """등재에서 가깝지만 결합 경로로 먼 쌍 --- 접힘을 정의하는 통과공간 접촉."""
    m = Chem.RWMol()
    conf = Chem.Conformer(len(xyz))
    for i, (n, c) in enumerate(zip(names, xyz)):
        sym = "".join(ch for ch in n if ch.isalpha())[:1].capitalize() or "C"
        try:
            m.AddAtom(Chem.Atom(sym))
        except Exception:                                      # noqa: BLE001
            m.AddAtom(Chem.Atom(6))
        conf.SetAtomPosition(i, [float(v) for v in c])
    mm = m.GetMol(); mm.AddConformer(conf)
    try:
        rdDetermineBonds.DetermineConnectivity(mm)
    except Exception:                                          # noqa: BLE001
        return []
    dm = Chem.GetDistanceMatrix(mm)                # 결합 경로 길이
    d = np.sqrt(((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(-1))
    cand = [(i, j) for i in range(len(xyz)) for j in range(i + 1, len(xyz))
            if d[i, j] <= near and dm[i, j] >= min_bonds]
    if not cand:
        return []
    mids = np.array([(xyz[i] + xyz[j]) / 2 for i, j in cand])
    sel = [0]
    while len(sel) < min(k, len(cand)):
        dd = np.min(np.linalg.norm(mids[:, None, :] - mids[sel][None, :, :], axis=-1), 1)
        sel.append(int(np.argmax(dd)))
    return [(names[cand[s][0]], names[cand[s][1]], float(d[cand[s][0], cand[s][1]]))
            for s in sel]


LIG_RE = re.compile(r"(\n\s*-\s*ligand:\s*\n\s*id:\s*(\S+)\s*\n\s*)smiles:\s*'[^']*'",
                    re.S)


def swap_to_ccd(text, ccd):
    m = LIG_RE.search(text)
    if not m:
        return None, None
    lig_chain = m.group(2).strip()
    return LIG_RE.sub(lambda mm: mm.group(1) + "ccd: " + ccd, text, count=1), lig_chain


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True, help="기저 팔 yaml 디렉터리 (c10)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=12)
    a = ap.parse_args()

    (a.out / "lgc").mkdir(parents=True, exist_ok=True)
    (a.out / "lga").mkdir(parents=True, exist_ok=True)
    stats = []
    for pdb in R:
        src = a.base / ("MGBENCH_%s.yaml" % pdb)
        if not src.exists():
            stats.append(dict(pdb=pdb, skip="기저 yaml 없음")); continue
        dep = deposited_ligand(pdb)
        if dep is None:
            stats.append(dict(pdb=pdb, skip="등재 리간드 없음")); continue
        comp, names, xyz = dep
        text = src.read_text(encoding="utf-8")
        swapped, ligchain = swap_to_ccd(text, comp)
        if swapped is None:
            stats.append(dict(pdb=pdb, skip="smiles 블록 못 찾음")); continue
        (a.out / "lgc" / src.name).write_text(swapped, encoding="utf-8")

        pairs = fold_pairs(names, xyz, k=a.k)
        if pairs:
            blk = []
            for n1, n2, dist in pairs:
                blk += ["  - contact:",
                        "      token1: [%s, %s]" % (ligchain, n1),
                        "      token2: [%s, %s]" % (ligchain, n2),
                        "      max_distance: %.1f" % max(4.0, min(6.0, dist + 0.5)),
                        "      force: true"]
            txt = swapped.rstrip("\n")
            if "constraints:" in txt:
                txt = txt + "\n" + "\n".join(blk) + "\n"
            else:
                txt = txt + "\nconstraints:\n" + "\n".join(blk) + "\n"
            (a.out / "lga" / src.name).write_text(txt, encoding="utf-8")
        stats.append(dict(pdb=pdb, ccd=comp, n_atoms=len(names),
                          lig_chain=ligchain, n_fold_pairs=len(pairs),
                          pair_dists=[round(p[2], 2) for p in pairs[:6]]))

    ok = [s for s in stats if "skip" not in s]
    print("생성 %d / 건너뜀 %d" % (len(ok), len(stats) - len(ok)))
    for s in stats:
        if "skip" in s:
            print("  %-6s SKIP %s" % (s["pdb"], s["skip"]))
        else:
            print("  %-6s ccd=%-6s 원자 %3d  사슬 %s  접힘쌍 %2d"
                  % (s["pdb"], s["ccd"], s["n_atoms"], s["lig_chain"], s["n_fold_pairs"]))
    (a.out / "build_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

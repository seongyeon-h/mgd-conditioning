#!/usr/bin/env python
"""EXP-27 · 성공군 해부 — 왜 39개는 제약 없이 한 번에 되는가.

이 프로젝트는 전부 실패에서 출발했다. 모든 주장이 *"실패군에 X가 없다"* 형태이고,
**성공군에도 X가 없는지 확인한 적은 프로브 하나뿐**이다(132 successes 0.889 대 56 failures 0.000).
성공군을 정면으로 보면 (a) 빠진 대조군이 채워지고 (b) 도달가능성 논제를 쉬운 쪽에서 묻게 되고
(c) 사전 예측자가 나올 수 있다 --- 지금 가진 충족률 필터는 사후다.

여기까지 로컬에서 확인된 것 [직접]
  · 기준선은 `m0_off` --- PPI 39/88 (44.3%)
  · 8AFN 계열(n=23, 271 토큰) 23/23 성공 · 8BU1 계열(n=20, 1215 토큰) 0/20 성공
  · 전체 88 에서 크기가 강하지만(272 대 696, p<1e-4) **두 거대 계열을 빼면 사라진다**(p=0.77)
  · 대신 나머지 45 에서 **사전학습 노출이 유의**해진다(64% 대 23%, Fisher p=0.016)
  ⇒ 체제가 둘이다. 700 토큰 절벽 위는 크기, 아래는 노출.

이 스크립트는 **등재 구조에서 읽는 축**을 더한다. 전부 로컬 파일만 쓴다(서버 불필요).
"""
from __future__ import annotations

import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from random_null import build_chains, build_ligands, load_atoms, min_dists  # noqa: E402

from scipy import stats  # noqa: E402

CIF = Path(r"C:/Users/Hwang/Desktop/황성연/aigen/data/MG-PDB & MGBench/cif_files/MGD")
pdb_of = lambda c: re.sub(r"^(MGBENCH|NEWPDB|MGD)_", "", str(c)).split("_")[0].upper()


def geom(pdb):
    """등재에서 읽는 계면 기하. 정본 가교 규칙으로 글루를 잡는다."""
    p = CIF / (pdb + ".cif")
    if not p.exists():
        return None
    atoms = load_atoms(p)
    chains = build_chains(atoms, min_res=5)
    ligs = build_ligands(atoms, min_heavy=10)
    if not ligs or len(chains) < 2:
        return None
    # 두 단백질을 가장 강하게 가교하는 비폴리머 = 글루
    best = None
    for k, L in ligs.items():
        lx = np.asarray(L["xyz"], float)
        cnt = {cid: sum(1 for r in ch.values() if min_dists(r["atoms"], lx) < 8.0)
               for cid, ch in chains.items()}
        cnt = {c: n for c, n in cnt.items() if n}
        if len(cnt) < 2:
            continue
        top = sorted(cnt.items(), key=lambda kv: -kv[1])[:2]
        if best is None or min(v for _, v in top) > best[0]:
            best = (min(v for _, v in top), L, top)
    if best is None:
        return None
    _, L, top = best
    lx = np.asarray(L["xyz"], float)
    (c1, n1), (c2, n2) = top

    A = np.vstack([np.asarray(r["atoms"], float) for r in chains[c1].values()])
    B = np.vstack([np.asarray(r["atoms"], float) for r in chains[c2].values()])
    d = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))

    # 단백질-단백질 직접 접촉 (글루를 빼고도 계면이 있는가)
    n_pp = int((d < 5.0).sum())
    # 글루가 각 사슬에 대는 원자 수 -> 비대칭
    da = np.sqrt(((lx[:, None, :] - A[None, :, :]) ** 2).sum(-1)).min(1)
    db = np.sqrt(((lx[:, None, :] - B[None, :, :]) ** 2).sum(-1)).min(1)
    ta, tb = int((da < 5).sum()), int((db < 5).sum())
    asym = min(ta, tb) / max(ta, tb) if max(ta, tb) else 0.0
    return dict(glue=L["comp"], n_lig=len(lx), n_iface=n1 + n2,
                weak=min(n1, n2), strong=max(n1, n2),
                iface_asym=min(n1, n2) / max(n1, n2) if max(n1, n2) else 0.0,
                n_pp_contact=n_pp, lig_asym=asym,
                chain_a=len(chains[c1]), chain_b=len(chains[c2]))


def main():
    meta = {}
    for l in io.open("data/_mg88_rows.jsonl", encoding="utf-8"):
        r = json.loads(l)
        meta[pdb_of(r["complex_id"])] = r
    sc = {}
    for l in io.open("data/m0_off.jsonl", encoding="utf-8"):
        r = json.loads(l)
        sc[pdb_of(r["complex_id"])] = r
    ids = [p for p in sc if sc[p].get("dockq") is not None]
    OK = set(p for p in ids if float(sc[p]["dockq"]) >= 0.49)

    fam = defaultdict(list)
    for p in ids:
        ss = meta[p].get("sequences") or []
        fam[tuple(sorted(e["protein"]["sequence"][:40]
                         for e in ss if "protein" in e))].append(p)
    big = set(p for g in sorted(fam.values(), key=len, reverse=True)[:2] for p in g)

    G = {}
    for p in ids:
        g = geom(p)
        if g:
            g["n_tokens"] = meta[p]["n_tokens"]
            g["pre"] = bool(meta[p].get("release_date") and
                            meta[p]["release_date"] < "2023-06-01")
            G[p] = g
    print("기하 측정 %d / %d" % (len(G), len(ids)))

    def report(name, pool):
        pool = [p for p in pool if p in G]
        a = [p for p in pool if p in OK]
        b = [p for p in pool if p not in OK]
        if len(a) < 3 or len(b) < 3:
            print("\n=== %s === (n=%d, 성공 %d — 검정력 부족, 생략)" % (name, len(pool), len(a)))
            return
        print("\n=== %s ===  n=%d (성공 %d / 실패 %d)" % (name, len(pool), len(a), len(b)))
        print("%-16s %-12s %-12s %s" % ("축", "성공 중앙", "실패 중앙", "Mann-Whitney p"))
        for k in ("n_tokens", "n_iface", "weak", "iface_asym", "n_pp_contact",
                  "n_lig", "lig_asym"):
            x = [G[p][k] for p in a]
            y = [G[p][k] for p in b]
            try:
                pv = stats.mannwhitneyu(x, y)[1]
            except Exception:                                  # noqa: BLE001
                continue
            mark = " ***" if pv < 0.01 else (" *" if pv < 0.05 else "")
            print("%-16s %-12.1f %-12.1f %.4f%s" % (k, np.median(x), np.median(y), pv, mark))

    report("전체 88", ids)
    report("두 거대 계열 제외 (45)", [p for p in ids if p not in big])
    report("700 토큰 미만 (절벽 아래)", [p for p in ids if G.get(p, {}).get("n_tokens", 9e9) < 700])
    report("절벽 아래 + 컷오프 이후 (진짜 질문)",
           [p for p in ids if G.get(p, {}).get("n_tokens", 9e9) < 700 and not G.get(p, {}).get("pre")])

    json.dump({p: G[p] for p in G}, io.open("data/_success_anatomy.json", "w",
                                            encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nsaved data/_success_anatomy.json")


if __name__ == "__main__":
    main()

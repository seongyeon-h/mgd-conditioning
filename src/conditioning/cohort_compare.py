#!/usr/bin/env python
"""코호트 F 대 R — 등재 구조에서 무엇이 다른가.

F = 정답 포켓이 구제하는 계열 22개 (8BU* 20 + 8VL9/8VLB 2)
R = 같은 오라클이 구제하지 못하는 잔여 실패 22개

두 집단이 같은 크기라 직접 비교가 성립한다. 물어야 할 것:
  🔴 왜 R 에서는 계면을 억지로 만들어도 **리간드가 자리를 못 잡는가**(MG 4/22 고정)?

가설 A · 가교 비대칭
  '분자 글루는 새 표면을 제시한다' 모형이면 리간드가 한쪽에 깊이 박히고 다른 쪽은 그 노출면을
  읽는다 -> 접촉이 크게 비대칭. 반대로 진짜 샌드위치면 균형. R 이 더 비대칭이면
  '한쪽에 앵커가 없어서' 리간드가 떠 있는 것으로 읽을 수 있다.

가설 B · 매몰도
  리간드가 덜 묻혀 있으면 자리가 얕고, 얕으면 확산 디코더가 놓칠 여지가 크다.

가설 C · 계면 크기
  단순히 R 의 계면이 작아서 신호가 약한 것일 수 있다. 반드시 대조해야 하는 교락.

가설 D · 추가 헤테로 성분
  논문이 이미 16/26 대 3/23 을 보고했다. 독립 재현하고, **그것들이 계면에 있는지**까지 본다.
  계면에 있으면 입력에서 빠진 성분이 자리를 비워 둔 것이고, 멀리 있으면 무관하다.

거리·사슬·글루 판정 규약은 random_null.py 를 그대로 쓴다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from random_null import (JUNK, build_chains, build_ligands, load_atoms,  # noqa: E402
                         min_dists)

CIF = Path(r"C:/Users/Hwang/Desktop/황성연/aigen/data/MG-PDB & MGBench/cif_files/MGD")

F = ["8BU1", "8BU2", "8BU3", "8BU4", "8BU5", "8BU6", "8BU7", "8BUA", "8BUB", "8BUD",
     "8BUE", "8BUF", "8BUK", "8BUL", "8BUM", "8BUN", "8BUP", "8BUQ", "8BUS", "8BUT",
     "8VL9", "8VLB"]
R = ["7EG1", "8EWV", "8JYC", "8JYE", "8OV6", "8PPZ", "8TBF", "8TBG", "8TBH", "8TBI",
     "8TBK", "8TBM", "8TBN", "8TNQ", "8TNR", "8VOJ", "9BGH", "9BHO", "9BHP", "9BHQ",
     "9BI1", "9BI2"]

CUT = 8.0          # 잔기-리간드 접촉 문턱 (프로젝트 규약)
IFACE = 5.0        # 사슬 간 접촉 문턱


def sasa_free(xyz, radii, probe=1.4, n=96):
    """Shrake--Rupley. 이웃만 보고 계산한다. numpy 만 쓴다."""
    xyz = np.asarray(xyz, float)
    radii = np.asarray(radii, float) + probe
    # 황금나선 구면 표본
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    theta = np.pi * (1 + 5 ** 0.5) * k
    sph = np.stack([np.cos(theta) * np.sin(phi),
                    np.sin(theta) * np.sin(phi), np.cos(phi)], 1)
    out = np.zeros(len(xyz))
    d = np.sqrt(((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(-1))
    for i in range(len(xyz)):
        nb = np.where((d[i] < radii[i] + radii) & (np.arange(len(xyz)) != i))[0]
        pts = xyz[i] + radii[i] * sph
        if len(nb):
            dd = np.sqrt(((pts[:, None, :] - xyz[nb][None, :, :]) ** 2).sum(-1))
            acc = (dd >= radii[nb][None, :]).all(1)
        else:
            acc = np.ones(n, bool)
        out[i] = 4 * np.pi * radii[i] ** 2 * acc.mean()
    return out


VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "F": 1.47,
       "CL": 1.75, "BR": 1.85, "I": 1.98, "ZN": 1.39, "MG": 1.73, "NA": 2.27}


def radius_of(name):
    e = "".join(ch for ch in name if ch.isalpha())[:2].upper()
    return VDW.get(e, VDW.get(e[:1], 1.70))


def analyse(pdb):
    p = CIF / (pdb + ".cif")
    if not p.exists():
        return dict(pdb=pdb, skip="cif 없음")
    atoms = load_atoms(p)
    chains = build_chains(atoms, min_res=5)
    ligs = build_ligands(atoms)
    if len(chains) < 2 or not ligs:
        return dict(pdb=pdb, skip="사슬/리간드 부족")

    # --- 글루 = 두 사슬을 가장 강하게 가교하는 비폴리머 (정본 규약) --------
    best = None
    for lk, L in ligs.items():
        lx = np.asarray(L["xyz"], float)
        cnt = {}
        for cid, ch in chains.items():
            c = sum(1 for r in ch.values() if min_dists(r["atoms"], lx) < CUT)
            if c:
                cnt[cid] = c
        if len(cnt) < 2:
            continue
        top = sorted(cnt.items(), key=lambda kv: -kv[1])[:2]
        br = min(top[0][1], top[1][1])
        if best is None or br > best[0]:
            best = (br, lk, L["comp"], lx, top[0][0], top[1][0], cnt)
    if best is None or best[0] == 0:
        return dict(pdb=pdb, skip="가교 리간드 없음")
    _, lk, comp, lx, cA, cB, cnt = best

    nA, nB = cnt[cA], cnt[cB]
    weak = cA if nA <= nB else cB
    strong = cB if weak == cA else cA

    # --- 가설 A · 가교 비대칭 --------------------------------------------
    asym = min(nA, nB) / max(nA, nB)

    # 원자 수준으로도 본다 (잔기 수는 사슬 길이에 끌린다)
    def lig_atoms_near(cid):
        ch = chains[cid]
        allat = np.asarray([a for r in ch.values() for a in r["atoms"]], float)
        d = np.sqrt(((lx[:, None, :] - allat[None, :, :]) ** 2).sum(-1)).min(1)
        return int((d < 4.5).sum())
    aA, aB = lig_atoms_near(cA), lig_atoms_near(cB)
    asym_at = min(aA, aB) / max(aA, aB) if max(aA, aB) else 0.0

    # --- 가설 B · 리간드 매몰도 ------------------------------------------
    prot_at, prot_rad = [], []
    for cid in (cA, cB):
        for r in chains[cid].values():
            for a in r["atoms"]:
                prot_at.append(a); prot_rad.append(1.70)
    prot_at = np.asarray(prot_at, float)
    lrad = np.full(len(lx), 1.70)
    free = sasa_free(lx, lrad).sum()
    both = np.vstack([lx, prot_at])
    brad = np.concatenate([lrad, np.asarray(prot_rad)])
    bound = sasa_free(both, brad)[:len(lx)].sum()
    buried = 1.0 - bound / free if free > 0 else float("nan")

    # --- 가설 C · 계면 크기 ----------------------------------------------
    def rep(ch):
        return np.asarray([r["ca"] for r in ch.values() if r["ca"] is not None], float)
    ra, rb = rep(chains[cA]), rep(chains[cB])
    dab = np.sqrt(((ra[:, None, :] - rb[None, :, :]) ** 2).sum(-1))
    n_if = int((dab < 10.0).sum())          # CA-CA 10 A 쌍 수 (대리 지표)

    # --- 가설 D · 추가 헤테로 성분 ---------------------------------------
    others = []
    for k2, L2 in ligs.items():
        if k2 == lk:
            continue
        lx2 = np.asarray(L2["xyz"], float)
        d = np.sqrt(((lx2[:, None, :] - lx[None, :, :]) ** 2).sum(-1)).min()
        others.append((L2["comp"], float(d)))
    near_iface = sum(1 for _, d in others if d < 12.0)

    return dict(pdb=pdb, ligand=comp, n_heavy=int(len(lx)),
                weak=weak, strong=strong,
                res_A=nA, res_B=nB, asym_res=float(asym),
                at_A=aA, at_B=aB, asym_atom=float(asym_at),
                buried=float(buried), n_iface=n_if,
                n_other_het=len(others), n_other_near=near_iface,
                others=[c for c, _ in others][:6])


def summarise(tag, rows):
    ok = [r for r in rows if "skip" not in r]
    print("\n=== %s  (분석 %d / 건너뜀 %d) ===" % (tag, len(ok), len(rows) - len(ok)))
    for f in ("n_heavy", "asym_res", "asym_atom", "buried", "n_iface",
              "n_other_het", "n_other_near"):
        v = np.array([r[f] for r in ok], float)
        v = v[np.isfinite(v)]
        if not len(v):
            print("  %-14s (값 없음)" % f)
            continue
        print("  %-14s 중앙 %8.3f   IQR [%.3f, %.3f]"
              % (f, np.median(v), np.percentile(v, 25), np.percentile(v, 75)))
    return ok


def boot_diff(a, b, n=10000, seed=7):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    obs = np.median(a) - np.median(b)
    reps = np.array([np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b)))
                     for _ in range(n)])
    lo, hi = np.percentile(reps, [2.5, 97.5])
    ws = int((reps <= 0).sum() if obs > 0 else (reps >= 0).sum())
    return obs, lo, hi, ws


if __name__ == "__main__":
    fr = [analyse(p) for p in F]
    rr = [analyse(p) for p in R]
    okf = summarise("코호트 F (오라클이 구제)", fr)
    okr = summarise("코호트 R (구제 안 됨)", rr)

    print("\n=== F − R 차이 (중앙값, 복합체 부트스트랩 10,000회) ===")
    for f in ("n_heavy", "asym_res", "asym_atom", "buried", "n_iface",
              "n_other_het", "n_other_near"):
        o, lo, hi, ws = boot_diff([r[f] for r in okf], [r[f] for r in okr])
        mark = "  <-- 0 배제" if (lo > 0 or hi < 0) else ""
        print("  %-14s %+8.3f  [%+.3f, %+.3f]  반대편 %4d%s" % (f, o, lo, hi, ws, mark))

    out = Path(r"C:/Users/Hwang/Desktop/황성연/aigen/data/cohort_compare.json")
    out.write_text(json.dumps(dict(F=fr, R=rr), ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print("\n->", out)

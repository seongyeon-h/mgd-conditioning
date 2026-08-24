#!/usr/bin/env python
"""E-R6 · 표적 재구축 — 결함 16개에 비로소 정답 포켓을 준다.

E-R0 에서 확정, E-R9 에서 하류 전파까지 확인된 결함:
파이프라인이 동형 사본 중 **글루가 실제로 가교하지 않는 사본**을 골라 포켓을 만들었다.
9BI1 의 포켓은 KRAS 쪽이 [A,1],[A,42] 뿐이다 --- 2잔기짜리 '정답 포켓'은 정답이 아니다.

⚠️ YAML 의 **서열은 옳다**(단백질 정체성은 맞다). 틀린 것은 **좌표를 어느 사본에서 읽었는가**다.
따라서 재구축은 서열 교체가 아니라 **포켓 잔기 집합의 재계산**이다. 추론 비용은 같고
모호함은 없다.

만드는 팔
  fxo  두 사슬 모두에 정답 포켓 (오라클) --- R 이 "정답을 줘도 실패하는 집합"인지 판정
  fxw  약한 쪽에만 정답 포켓          --- F 에서 확립된 '약한 쪽이 전부' 주장의 재현 시험

🔴 사전등록 판정 (결과 보기 전 고정)
  fxo 에서 PPI 성공이 16개 중 8 이상이면 → **R 의 정의가 무효였다.** 잔여 실패군은
    조건화의 한계가 아니라 표적 준비의 산물이었고, 논문 3.4-3.5 는 재작성된다.
  fxo 가 3 이하이면 → R 은 결함을 걷어내고도 진짜 잔여 실패군이다. 그때 비로소
    '정답을 줘도 안 되는 것이 무엇인가'를 묻는 실험이 의미를 갖는다.
  4~7 이면 → 부분 무효. 성공/실패를 갈라 다시 층화한다.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_ligand_arms import deposited_ligand  # noqa: E402
from build_anchor_arms import AA3  # noqa: E402
from random_null import build_chains, load_atoms  # noqa: E402

CIF = Path(r"C:/Users/Hwang/Desktop/황성연/aigen/data/MG-PDB & MGBench/cif_files/MGD")

# 선택 절단값 == 주장 max_distance. 이 둘이 갈라지면 제약이 자기 참조로 불가능해진다.
CUT = 6.0

BAD = ["7EG1", "8JYC", "8JYE", "8TBF", "8TBG", "8TBH", "8TBI", "8TBK", "8TBM",
       "8TBN", "9BGH", "9BHO", "9BHP", "9BHQ", "9BI1", "9BI2"]

PROT = re.compile(r"-\s*protein:\s*\n\s*id:\s*(\S+)\s*\n\s*sequence:\s*(\S+)")
LIG = re.compile(r"-\s*ligand:\s*\n\s*id:\s*(\S+)")


def true_pocket(pdb, cut=6.0):
    """등재에서 글루가 실제로 가교하는 두 사슬과, 각 사슬의 접촉 잔기.

    🔴 cut 은 YAML 에 적는 max_distance 와 **반드시 같아야 한다.** 포켓 제약은 논리곱이라
    결합자가 나열된 모든 잔기로부터 max_distance 이내여야 한다. 8 A 에서 고르고 6 A 로
    주장하면 6~8 A 껍질의 잔기는 **등재 구조에서조차 충족 불가능한 요구**가 되고,
    실제로 그렇게 만든 첫 판은 주장의 47% 가 불가능해서 DockQ 가 0.037 로 붕괴했다.
    아래 verify_satisfiable() 이 이 조건을 강제한다.

    사본 선택이 이 함수의 나머지 전부다. 정본 규칙: **두 단백질을 가장 강하게 가교하는 비폴리머**를
    글루로 잡고, 그 글루에 8 A 이내인 잔기가 가장 많은 두 사슬을 고른다.
    """
    dep = deposited_ligand(pdb)
    if dep is None:
        return None
    comp, names, lxyz = dep
    chains = build_chains(load_atoms(CIF / (pdb + ".cif")), min_res=5)

    scored = []
    for cid, ch in chains.items():
        keys = sorted(ch.keys(), key=lambda s: int(s))
        hits = []
        for idx, sk in enumerate(keys, start=1):
            A = np.asarray(ch[sk]["atoms"], float)
            if np.sqrt(((A[:, None, :] - lxyz[None, :, :]) ** 2).sum(-1)).min() < cut:
                hits.append(idx)
        if hits:
            seq = "".join(AA3.get(ch[k]["comp"], "X") for k in keys)
            scored.append((len(hits), cid, seq, hits))
    if len(scored) < 2:
        return None
    scored.sort(key=lambda t: -t[0])
    return comp, scored[0], scored[1]


def verify_satisfiable(pdb, sel, cut):
    """나열할 잔기가 등재에서 전부 cut 이내인가. 아니면 쓰지 않는다.

    이 함수가 없어서 첫 판이 무효가 됐다. 제약을 만드는 쪽이 스스로 검사한다.
    """
    comp, names, lxyz = deposited_ligand(pdb)
    chains = build_chains(load_atoms(CIF / (pdb + ".cif")), min_res=5)
    bad = 0
    for cid, hits in sel:
        ch = chains[cid]
        keys = sorted(ch.keys(), key=lambda s: int(s))
        for idx in hits:
            A = np.asarray(ch[keys[idx - 1]]["atoms"], float)
            if np.sqrt(((A[:, None, :] - lxyz[None, :, :]) ** 2).sum(-1)).min() > cut + 1e-6:
                bad += 1
    return bad


def map_to_yaml(dep_seq, dep_idx, yprot):
    """등재 사슬 서열 -> YAML 단백질(가장 잘 맞는 것)의 1-based 색인."""
    best = None
    for ycid, yseq in yprot:
        sm = difflib.SequenceMatcher(None, dep_seq, yseq, autojunk=False)
        r = sm.ratio()
        if best is None or r > best[0]:
            best = (r, ycid.strip(), sm)
    if best is None or best[0] < 0.8:
        return None, None, 0.0
    r, ycid, sm = best
    m = {}
    for a, b, n in sm.get_matching_blocks():
        for t in range(n):
            m[a + t + 1] = b + t + 1
    return ycid, [m[i] for i in dep_idx if i in m], r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    (a.out / "fxo").mkdir(parents=True, exist_ok=True)
    (a.out / "fxw").mkdir(parents=True, exist_ok=True)
    stats = []
    for pdb in BAD:
        src = a.base / ("MGBENCH_%s.yaml" % pdb)
        if not src.exists():
            stats.append(dict(pdb=pdb, skip="기저 없음")); continue
        got = true_pocket(pdb, cut=CUT)
        if got is None:
            stats.append(dict(pdb=pdb, skip="가교 리간드 없음")); continue
        comp, (n1, c1, s1, h1), (n2, c2, s2, h2) = got
        nbad = verify_satisfiable(pdb, [(c1, h1), (c2, h2)], CUT)
        if nbad:
            stats.append(dict(pdb=pdb, skip="🔴 등재에서 %d개가 %.1f A 초과 — 쓰지 않는다"
                              % (nbad, CUT)))
            continue
        txt = src.read_text(encoding="utf-8")
        yprot = PROT.findall(txt)
        mlig = LIG.search(txt)
        if not yprot or not mlig:
            stats.append(dict(pdb=pdb, skip="yaml 파싱 실패")); continue
        ligid = mlig.group(1).strip()

        y1, i1, r1 = map_to_yaml(s1, h1, yprot)
        y2, i2, r2 = map_to_yaml(s2, h2, yprot)
        if y1 is None or y2 is None or y1 == y2:
            stats.append(dict(pdb=pdb, skip="서열 매핑 실패/충돌 %s %s" % (y1, y2)))
            continue
        # 기존 포켓(있으면) 대비 얼마나 달라지는가 --- 결함의 크기 그 자체
        old = re.search(r"contacts:\s*\[(.*?)\]\s*\n", txt, re.S)
        oldn = {}
        if old:
            for cc, ii in re.findall(r"\[(\w+),\s*(\d+)\]", old.group(1)):
                oldn[cc] = oldn.get(cc, 0) + 1

        # 약한 쪽 = 접촉 잔기가 적은 쪽 (F 에서 쓴 정의와 동일)
        pair = sorted([(len(i1), y1, i1), (len(i2), y2, i2)])
        weak, strong = pair[0], pair[1]

        def block(items):
            cs = ", ".join("[%s, %d]" % (c, i) for c, ii in items for i in ii)
            return ("constraints:\n  - pocket:\n      binder: %s\n"
                    "      contacts: [%s]\n      max_distance: 6\n" % (ligid, cs))

        body = txt.split("constraints:")[0].rstrip("\n")
        if not a.dry:
            (a.out / "fxo" / src.name).write_text(
                body + "\n" + block([(y1, i1), (y2, i2)]), encoding="utf-8")
            (a.out / "fxw" / src.name).write_text(
                body + "\n" + block([(weak[1], weak[2])]), encoding="utf-8")
        stats.append(dict(pdb=pdb, ccd=comp,
                          new={y1: len(i1), y2: len(i2)}, old=oldn,
                          weak=weak[1], n_weak=len(weak[2]), n_strong=len(strong[2]),
                          ident=[round(r1, 3), round(r2, 3)]))

    ok = [s for s in stats if "skip" not in s]
    print("생성 %d / 건너뜀 %d\n" % (len(ok), len(stats) - len(ok)))
    print("%-6s %-6s %-22s %-22s %s" % ("PDB", "글루", "기존 포켓(결함)", "재구축 포켓", "약한쪽"))
    for s in stats:
        if "skip" in s:
            print("  %-6s SKIP %s" % (s["pdb"], s["skip"])); continue
        f = lambda d: " ".join("%s:%d" % kv for kv in sorted(d.items()))
        print("%-6s %-6s %-22s %-22s %s(%d)"
              % (s["pdb"], s["ccd"], f(s["old"]), f(s["new"]), s["weak"], s["n_weak"]))
    if not a.dry:
        (a.out / "fixed_stats.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""E-R9 · 마지막 팔 — 배치를 리간드 원자로 못박는다.

여기까지 측정된 것 [직접]
  · 컨포머 하한 중앙 2.11 A, 12/21 이 배치 이전에 이미 2 A 초과 → MG 천장은 약 9~10
  · 분자 내 접촉 제약은 **컨포머를 실제로 고친다**(ZNI 계열 하한 중앙 -1.10 A,
    2 A 초과 12/21 -> 7/20). 그런데 **MG 는 4 에서 안 움직인다**
  · 실제 lig_rmsd 중앙은 7.25 A 이고 하한은 2.11 A 다 → **배치 오차가 지배한다**
  · 컨포머 개선과 배치 변화 사이에 교환 관계는 없다(Spearman -0.215, p=0.36)

⇒ 남은 장벽은 배치다. 포켓 채널은 한쪽 위치만 주장하고(그리고 R 에서 '축퇴'),
  단백질-단백질 접촉은 두 단백질의 상대 방향만 주장한다. **리간드 자신의 위치를 두 단백질에
  대해 동시에 못박는 통로는 쓴 적이 없다.** 파서가 NONPOLYMER 를 원자 이름으로 인덱싱하므로
  가능하다 [직접].

두 팔
  lgp  lgc(ccd) + **리간드 원자 -> 두 단백질 잔기** 접촉 앵커. 배치만 못박는다.
  lgb  lga(ccd+분자내) + 같은 앵커. **컨포머와 배치를 동시에** 못박는다 = 천장 시험.

🔴 사전등록 판정 (결과 보기 전 고정)
  lgb 에서도 MG 가 6/22 를 못 넘으면 → **MG 는 조건화로 도달 가능한 양이 아니다.**
    그것이 결과이고, 남은 설명은 지표(프레임·그래프 정합)와 표적 준비다.
  lgb 가 9/22 근처면 → 천장을 채운 것이고, 필요한 공급자 요건은
    '리간드 원자 수준 앵커'라고 적을 수 있다.
  lgp 만으로 lgb 에 근접하면 → 컨포머는 MG 에 대해 부차적이다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_ligand_arms import R, deposited_ligand  # noqa: E402
from random_null import build_chains, load_atoms  # noqa: E402

CIF = Path(r"C:/Users/Hwang/Desktop/황성연/aigen/data/MG-PDB & MGBench/cif_files/MGD")


def anchors(pdb, k_per_chain=6, cut=4.5):
    """등재에서 리간드 원자와 가까운 (원자, 사슬, 잔기번호) 를 두 사슬 각각에서 고른다.

    사슬 내 1-based 잔기 번호를 쓴다 --- 프로젝트 규약(to_res)과 같다.
    두 사슬 모두에서 뽑아야 리간드가 양쪽에 대해 고정된다.
    """
    dep = deposited_ligand(pdb)
    if dep is None:
        return None
    comp, names, lxyz = dep
    atoms = load_atoms(CIF / (pdb + ".cif"))
    chains = build_chains(atoms, min_res=5)

    # 리간드에 가장 많이 닿는 두 사슬
    scored = []
    for cid, ch in chains.items():
        keys = sorted(ch.keys(), key=lambda s: int(s))
        n = 0
        for sk in keys:
            r = ch[sk]
            A = np.asarray(r["atoms"], float)
            if np.sqrt(((A[:, None, :] - lxyz[None, :, :]) ** 2).sum(-1)).min() < 8.0:
                n += 1
        if n:
            scored.append((n, cid, keys))
    if len(scored) < 2:
        return None
    scored.sort(reverse=True)
    out = []
    for _, cid, keys in scored[:2]:
        ch = chains[cid]
        auth = ch[keys[0]]["auth_asym"]
        cands = []
        for idx, sk in enumerate(keys, start=1):
            r = ch[sk]
            A = np.asarray(r["atoms"], float)
            d = np.sqrt(((A[:, None, :] - lxyz[None, :, :]) ** 2).sum(-1))
            m = d.min()
            if m < cut:
                ai = int(np.unravel_index(d.argmin(), d.shape)[1])
                cands.append((float(m), names[ai], auth, idx))
        if not cands:
            continue
        # 리간드 원자를 겹치지 않게 고르면서 가장 가까운 것부터
        cands.sort()
        used, picked = set(), []
        for m, an, ach, ri in cands:
            if an in used:
                continue
            used.add(an); picked.append((an, ach, ri, m))
            if len(picked) >= k_per_chain:
                break
        out.extend(picked)
    return comp, out


AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
       "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
       "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
       "TYR": "Y", "VAL": "V", "SEP": "S", "TPO": "T", "PTR": "Y", "MSE": "M",
       "CSO": "C", "HYP": "P"}


def yaml_chain_map(yaml_text, pdb):
    """등재 사슬 -> (YAML 사슬 문자, {등재 1-based 색인: YAML 1-based 색인}).

    YAML 의 단백질 서열과 등재 사슬의 서열을 정렬해 잔기 번호를 옮긴다.
    파이프라인이 고른 쌍과 등재의 올바른 가교쌍이 다를 수 있으므로 문자로 짝지으면 안 된다.
    """
    import difflib
    import re as _re

    prot = _re.findall(r"-\s*protein:\s*\n\s*id:\s*(\S+)\s*\n\s*sequence:\s*(\S+)",
                       yaml_text)
    if not prot:
        return {}
    atoms = load_atoms(CIF / (pdb + ".cif"))
    chains = build_chains(atoms, min_res=5)
    out = {}
    for cid, ch in chains.items():
        keys = sorted(ch.keys(), key=lambda s: int(s))
        dseq = "".join(AA3.get(ch[k]["comp"], "X") for k in keys)
        if len(dseq) < 20:
            continue
        best = None
        for ycid, yseq in prot:
            sm = difflib.SequenceMatcher(None, dseq, yseq, autojunk=False)
            r = sm.ratio()
            if best is None or r > best[0]:
                best = (r, ycid, yseq, sm)
        if best is None or best[0] < 0.8:
            continue
        _, ycid, yseq, sm = best
        idxmap = {}
        for a, b, n in sm.get_matching_blocks():
            for t in range(n):
                idxmap[a + t + 1] = b + t + 1        # 둘 다 1-based
        out[cid] = (ycid.strip(), idxmap)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", type=Path, required=True, help="lig_arms 디렉터리")
    ap.add_argument("--k", type=int, default=6)
    a = ap.parse_args()

    (a.arms / "lgp").mkdir(parents=True, exist_ok=True)
    (a.arms / "lgb").mkdir(parents=True, exist_ok=True)
    stats = []
    for pdb in R:
        src_c = a.arms / "lgc" / ("MGBENCH_%s.yaml" % pdb)
        src_a = a.arms / "lga" / ("MGBENCH_%s.yaml" % pdb)
        if not src_c.exists():
            stats.append(dict(pdb=pdb, skip="lgc 없음")); continue
        got = anchors(pdb, k_per_chain=a.k)
        if not got or not got[1]:
            stats.append(dict(pdb=pdb, skip="앵커 없음")); continue
        comp, picks = got
        # 리간드 사슬 문자는 lgc yaml 에서 읽는다
        txt_c = src_c.read_text(encoding="utf-8")
        ligchain = None
        for line in txt_c.split("\n"):
            if line.strip().startswith("ccd:"):
                pass
        import re as _re
        m = _re.search(r"-\s*ligand:\s*\n\s*id:\s*(\S+)", txt_c)
        ligchain = m.group(1).strip() if m else "C"

        # 🔴 등재 사슬 문자 != YAML 사슬 문자. 서열로 매핑하지 않으면 엉뚱한 잔기를 건다.
        #    (파이프라인이 고른 쌍과 등재의 올바른 가교쌍이 다를 수 있다 --- E-R0 참조)
        ymap = yaml_chain_map(txt_c, pdb)
        blk, dropped = [], 0
        for an, ach, ri, dist in picks:
            hit = ymap.get(ach)
            if hit is None:
                dropped += 1; continue
            ychain, idxmap = hit
            yi = idxmap.get(ri)
            if yi is None:
                dropped += 1; continue
            blk += ["  - contact:",
                    "      token1: [%s, %s]" % (ligchain, an),
                    "      token2: [%s, %d]" % (ychain, yi),
                    "      max_distance: %.1f" % max(4.0, min(6.0, dist + 1.0)),
                    "      force: true"]
        if not blk:
            stats.append(dict(pdb=pdb, skip="서열 매핑 실패 (앵커 %d 전부 탈락)" % len(picks)))
            continue
        tail = "\n".join(blk) + "\n"
        for src, dst in ((src_c, "lgp"), (src_a, "lgb")):
            if not src.exists():
                continue
            t = src.read_text(encoding="utf-8").rstrip("\n")
            if "constraints:" not in t:
                t += "\nconstraints:"
            (a.arms / dst / src.name).write_text(t + "\n" + tail, encoding="utf-8")
        chains_used = sorted({p[1] for p in picks})
        stats.append(dict(pdb=pdb, ccd=comp, n_anchor=len(picks),
                          chains=chains_used, lig_chain=ligchain))

    ok = [s for s in stats if "skip" not in s]
    print("생성 %d / 건너뜀 %d" % (len(ok), len(stats) - len(ok)))
    for s in stats:
        if "skip" in s:
            print("  %-6s SKIP %s" % (s["pdb"], s["skip"]))
        else:
            print("  %-6s %-6s 앵커 %2d  사슬 %s" % (s["pdb"], s["ccd"], s["n_anchor"],
                                                  ",".join(s["chains"])))
    (a.arms / "anchor_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

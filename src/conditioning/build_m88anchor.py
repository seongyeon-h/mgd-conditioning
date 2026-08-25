#!/usr/bin/env python3
"""E-M2 · 배치가 병목이면 쓰는 팔 — 리간드 원자를 두 단백질에 직접 못박는다.

전제(E-M1 이 확인해 줘야 함): actual >> shape. 즉 모양은 맞는데 위치가 틀렸다.

이 팔이 앞선 실패(E-R9 의 lgp/lgb)와 다른 점 **하나**:
  E-R9 는 **계면이 서지 않는 표적**(코호트 R 결함 15) 위에 앵커를 얹었다. 앵커 충족률이
  25% 였고, 정상 표적에서만 76% 였다. 즉 **앵커 통로는 작동하지만 표적이 나빴다.**
  여기서는 **계면이 서는 벤치마크 전체** 위에 얹는다. 통로가 처음으로 제 조건에서 시험된다.

  m88a  m88(기준선) + 리간드 원자 -> 두 단백질 잔기 앵커
  ccd 로 원자 이름이 확정된 m88c 를 기저로 쓴다 (SMILES 경로는 원자 이름이 임의라
  token_spec_to_ids 로 지목할 수 없다 --- 이것이 ccd 교체의 부수 효과다)

🔴 사전등록 (결과 보기 전 고정)
  MG 가 기저 대비 **+8 이상** 오르면 -> 배치는 앵커로 고칠 수 있다. 통로가 확립된다
  +3 이하이면 -> 앵커로도 안 된다. 배치 병목의 원인을 따로 찾아야 한다
  그리고 **앵커 충족률을 반드시 함께 본다** --- 오르지 않았는데 MG 만 올랐다면 우연이다
  ⚠️ 이 팔은 등재 좌표에서 앵커를 뽑으므로 **오라클**이다. 상한 확정용이지 배포용이 아니다
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, "scripts_cache")
from random_null import build_chains, load_atoms  # noqa: E402

AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
       "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
       "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
       "TYR": "Y", "VAL": "V", "SEP": "S", "TPO": "T", "PTR": "Y", "MSE": "M",
       "CSO": "C", "HYP": "P"}

CIF = "data/MG-PDB & MGBench/cif_files/MGD"
PROT = re.compile(r"-\s*protein:\s*\n\s*id:\s*(\S+)\s*\n\s*sequence:\s*(\S+)")
LIG = re.compile(r"-\s*ligand:\s*\n\s*id:\s*(\S+)")

# 🔴 선택 절단값 == 주장 max_distance. 잔여 축에서 이 둘을 갈라 두 번 무효 실험을 냈다.
CUT = 5.0


def anchors(pdb, ccd, k_per_chain=6):
    """등재에서 글루 원자와 <=CUT 인 (원자이름, 등재사슬, 사슬내 1-based 색인)."""
    from pathlib import Path
    p = Path(CIF) / (pdb + ".cif")
    if not p.exists():
        return None
    atoms = load_atoms(p)
    rows = [a for a in atoms if a["seq"] == "." and a["comp"] == ccd
            and not a["atom"].startswith("H")]
    if len(rows) < 6:
        return None
    # 가장 원자 수가 많은 사본
    byk = {}
    for a in rows:
        byk.setdefault(a["asym"] + "|" + a["auth_seq"], []).append(a)
    key = max(byk, key=lambda k: len(byk[k]))
    lrows = byk[key]
    lxyz = np.asarray([r["xyz"] for r in lrows], float)
    names = [r["atom"] for r in lrows]

    chains = build_chains(atoms, min_res=5)
    scored = []
    for cid, ch in chains.items():
        keys = sorted(ch.keys(), key=lambda s: int(s))
        auth = ch[keys[0]]["auth_asym"]
        seq = "".join(AA3.get(ch[k]["comp"], "X") for k in keys)
        hits = []
        for idx, sk in enumerate(keys, start=1):
            A = np.asarray(ch[sk]["atoms"], float)
            d = np.sqrt(((A[:, None, :] - lxyz[None, :, :]) ** 2).sum(-1))
            m = d.min()
            if m <= CUT:
                ai = int(np.unravel_index(d.argmin(), d.shape)[1])
                hits.append((float(m), names[ai], idx))
        if hits:
            scored.append((len(hits), cid, auth, seq, sorted(hits)))
    if len(scored) < 2:
        return None
    scored.sort(reverse=True)
    out = []
    for _, cid, auth, seq, hits in scored[:2]:
        used, picked = set(), []
        for m, an, ri in hits:
            if an in used:
                continue
            used.add(an); picked.append((an, ri, m))
            if len(picked) >= k_per_chain:
                break
        out.append((auth, seq, picked))
    return out


def main():
    import difflib
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/m88_arms/m88c")
    ap.add_argument("--out", default="data/m88_arms/m88a")
    ap.add_argument("--k", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    floors = {d["pdb"]: d["ccd"] for d in
              json.load(open("data/_floor_all88.json", encoding="utf-8"))}
    made, skipped = 0, []
    for f in sorted(os.listdir(a.base)):
        if not f.endswith(".yaml"):
            continue
        pdb = re.sub(r"^MGBENCH_", "", f).replace(".yaml", "").upper()
        ccd = floors.get(pdb)
        if not ccd:
            skipped.append((pdb, "ccd 미상")); continue
        got = anchors(pdb, ccd, a.k)
        if not got:
            skipped.append((pdb, "앵커 없음")); continue
        txt = open(os.path.join(a.base, f), encoding="utf-8").read()
        yprot = PROT.findall(txt)
        ml = LIG.search(txt)
        if not yprot or not ml:
            skipped.append((pdb, "yaml 파싱 실패")); continue
        ligid = ml.group(1).strip()

        blk = []
        for auth, dseq, picked in got:
            best = None
            for yc, yseq in yprot:
                sm = difflib.SequenceMatcher(None, dseq, yseq, autojunk=False)
                if best is None or sm.ratio() > best[0]:
                    best = (sm.ratio(), yc.strip(), sm)
            if best is None or best[0] < 0.8:
                continue
            _, ycid, sm = best
            idxmap = {}
            for x, y, n in sm.get_matching_blocks():
                for t in range(n):
                    idxmap[x + t + 1] = y + t + 1
            for an, ri, dist in picked:
                yi = idxmap.get(ri)
                if yi is None:
                    continue
                blk += ["  - contact:",
                        "      token1: [%s, %s]" % (ligid, an),
                        "      token2: [%s, %d]" % (ycid, yi),
                        "      max_distance: %g" % CUT,
                        "      force: true"]
        if not blk:
            skipped.append((pdb, "서열 매핑 실패")); continue
        t = txt.rstrip("\n")
        if "constraints:" not in t:
            t += "\nconstraints:"
        open(os.path.join(a.out, f), "w", encoding="utf-8").write(
            t + "\n" + "\n".join(blk) + "\n")
        made += 1

    print("m88a %d 개 생성 / 건너뜀 %d" % (made, len(skipped)))
    for p, why in skipped[:10]:
        print("  SKIP %-6s %s" % (p, why))


if __name__ == "__main__":
    main()

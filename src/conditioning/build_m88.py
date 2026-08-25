#!/usr/bin/env python3
"""E-M1 · MG 실패를 컨포머와 배치로 분해한다 — 이번엔 벤치마크 **전체** 위에서.

왜. 잔여 축의 MG 작업은 전부 코호트 R(가장 어렵고 마크로사이클이 몰린 22개) 위에서 했고,
거기서 나온 한계를 벤치마크 전체의 한계로 말했다. 그것이 틀렸다(31절).
Boltz 캐시 컨포머로 재면 **88개 중 73개(84%)가 MG 도달 가능**한데 대표 수치는 36.2% 다.

두 팔. 기저는 대표 수치를 낸 조리법(`yaml88_on` = 템플릿 ON).

  m88   `yaml88_on` 그대로            — 기준선 재현
  m88c  같은 것에서 SMILES -> `ccd:`  — 컨포머 출처만 바꾼다

🔴 사전등록 판정 (결과 보기 전 고정)
  실제 lig_rmsd 가 달성 가능 하한보다 **크게 크면**(중앙 차이 > 2 Å) → **배치가 병목**.
    그러면 리간드 원자 앵커(E-R9 에서 뚫어둔 통로)가 곧바로 다음 팔이다
  실제가 하한에 **근접하면**(중앙 차이 < 1 Å) → **컨포머가 병목**.
    그러면 추론 시 컨포머 선택이 지렛대다
  `m88c` 가 `m88` 보다 MG 를 **+5 이상** 올리면 → 컨포머 출처 자체가 지렛대다
  차이가 없으면 → SMILES 경로와 ccd 경로가 같은 컨포머에 도달한다는 뜻
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, "scripts_cache")

LIG_RE = re.compile(r"(\n\s*-\s*ligand:\s*\n\s*id:\s*(\S+)\s*\n\s*)smiles:\s*'[^']*'", re.S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/yaml88_on")
    ap.add_argument("--out", default="data/m88_arms")
    ap.add_argument("--floors", default="data/_floor_all88.json")
    a = ap.parse_args()

    ccd = {d["pdb"]: d["ccd"] for d in json.load(open(a.floors, encoding="utf-8"))}
    os.makedirs(os.path.join(a.out, "m88"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "m88c"), exist_ok=True)

    n_plain = n_ccd = 0
    skipped = []
    for f in sorted(os.listdir(a.base)):
        if not f.endswith(".yaml"):
            continue
        pdb = re.sub(r"^MGBENCH_", "", f).replace(".yaml", "").upper()
        txt = open(os.path.join(a.base, f), encoding="utf-8").read()
        open(os.path.join(a.out, "m88", f), "w", encoding="utf-8").write(txt)
        n_plain += 1
        c = ccd.get(pdb)
        if not c:
            skipped.append((pdb, "가교 글루 미상")); continue
        m = LIG_RE.search(txt)
        if not m:
            skipped.append((pdb, "smiles 블록 없음")); continue
        # 🔴 가장 큰 리간드가 아니라 정본 가교 규칙으로 고른 CCD 다 (_floor_all88.json)
        swapped = LIG_RE.sub(lambda mm: mm.group(1) + "ccd: " + c, txt, count=1)
        open(os.path.join(a.out, "m88c", f), "w", encoding="utf-8").write(swapped)
        n_ccd += 1

    print("m88  %d 개 (기준선 그대로)" % n_plain)
    print("m88c %d 개 (ccd 교체)" % n_ccd)
    for p, why in skipped:
        print("  SKIP %-6s %s" % (p, why))


if __name__ == "__main__":
    main()

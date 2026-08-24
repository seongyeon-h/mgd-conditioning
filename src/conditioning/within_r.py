#!/usr/bin/env python
"""R 내부 — 구조 축이 '접촉 채널이 누구를 구제했는가'를 예측하는가.

🔴 왜 F 대 R 이 아니라 R 내부인가.
   F 는 한 스캐폴드 20개 + 신규 2개다. 복합체 단위로 부트스트랩하면 사실상 한 복합체를
   스무 번 센다 --- EXP-2a 를 무너뜨린 바로 그 의사복제다. F 대 R 차이는 기술 통계로만
   적고, 검정은 **8개 계열에 걸친 R 22개 안에서** 한다.

물음: 리간드가 '한쪽에 깊이 박힌 앵커'인가 '양쪽에 얕게 걸친 다리'인가가
      접촉 채널의 성패를 가르는가.

라벨: 서버의 frc_score_*_b9(포켓+20접촉+샘플러, 세 씨드) 에서 복합체별 성공 횟수 0~3.
피처: cohort_compare.json 의 등재 구조 유래 값들.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

D = Path(r"C:/Users/Hwang/Desktop/황성연/aigen/data")
SRC = D / "grid_src"          # 앞서 서버에서 받아 둔 채점 파일들이 있는 곳
CMP = json.loads((D / "cohort_compare.json").read_text(encoding="utf-8"))

FEATS = ["asym_atom", "buried", "n_heavy", "n_iface", "asym_res"]


def pdb_of(cid):
    return re.sub(r"^(MGBENCH|NEWPDB|MGD)_", "", cid).split("_")[0].upper()


def load_outcomes():
    """b9 = 포켓+20접촉+샘플러. 세 씨드에서 성공 횟수."""
    hits = defaultdict(int)
    seen = defaultdict(int)
    n = 0
    for s in ("17", "7", "8"):
        p = D / ("frc_score_s%s_b9.jsonl" % s)
        if not p.exists():
            p = SRC / ("frc_score_s%s_b9.jsonl" % s)
        if not p.exists():
            continue
        n += 1
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            k = pdb_of(r["complex_id"])
            seen[k] += 1
            hits[k] += int(float(r["dockq"]) >= 0.49)
    return hits, seen, n


hits, seen, nseed = load_outcomes()
print("채점 씨드 %d개, 복합체 %d개" % (nseed, len(hits)))
if not hits:
    print("🔴 b9 채점 파일을 찾지 못했다. 서버에서 내려받아야 한다.")
    raise SystemExit(0)

rows = []
for r in CMP["R"]:
    if "skip" in r:
        continue
    k = r["pdb"].upper()
    if k not in hits:
        continue
    q = dict(r)
    q["n_hit"] = hits[k]
    q["rescued"] = hits[k] >= 2          # 세 씨드 중 둘 이상
    rows.append(q)

print("결합된 복합체 %d개 | 구제 %d / 미구제 %d"
      % (len(rows), sum(r["rescued"] for r in rows), sum(not r["rescued"] for r in rows)))
if len(rows) < 8:
    print("표본이 너무 작다. 여기서 멈춘다."); raise SystemExit(0)

print("\n=== 구제 여부별 피처 (R 내부) ===")
print("  %-12s %10s %10s   %s" % ("피처", "구제", "미구제", "Mann-Whitney p"))
for f in FEATS:
    a = np.array([r[f] for r in rows if r["rescued"]], float)
    b = np.array([r[f] for r in rows if not r["rescued"]], float)
    if len(a) < 3 or len(b) < 3:
        print("  %-12s (한쪽 표본 부족)" % f); continue
    u, p = mannwhitneyu(a, b)
    print("  %-12s %10.3f %10.3f   %.4f" % (f, np.median(a), np.median(b), p))

print("\n=== 연속 상관 (성공 횟수 0~3 대 피처) ===")
y = np.array([r["n_hit"] for r in rows], float)
for f in FEATS:
    x = np.array([r[f] for r in rows], float)
    rho, p = spearmanr(x, y)
    print("  %-12s Spearman %+.3f  p=%.4f" % (f, rho, p))

# 계열을 접은 판 --- R 은 8개 계열이므로 이것이 보수적 한계
FAM = {"8TBF": 1, "8TBG": 1, "8TBH": 1, "8TBI": 1, "8TBK": 1, "8TBM": 1, "8TBN": 1,
       "9BGH": 1, "9BHO": 1, "9BHP": 1, "9BHQ": 1, "9BI1": 1, "9BI2": 1,
       "8JYC": 2, "8JYE": 2, "8TNQ": 3, "8TNR": 3,
       "7EG1": 4, "8EWV": 5, "8OV6": 6, "8PPZ": 7, "8VOJ": 8}
byfam = defaultdict(list)
for r in rows:
    byfam[FAM.get(r["pdb"].upper(), 0)].append(r)
print("\n=== 계열로 접으면 (n=%d 계열) ===" % len(byfam))
for fid, rs in sorted(byfam.items()):
    print("  계열 %d (n=%d): 구제율 %.2f  asym_atom 중앙 %.3f  buried 중앙 %.3f"
          % (fid, len(rs), np.mean([r["rescued"] for r in rs]),
             np.median([r["asym_atom"] for r in rs]),
             np.median([r["buried"] for r in rs])))

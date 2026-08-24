#!/usr/bin/env python3
"""E-S1 판독 (서버 실행) — 제약 없이 뽑은 표본에서 걸지 않은 제약이 우연히 충족되는가.

무제약 10 표본 각각에 대해, **적용하지 않은** c10 의 접촉 10쌍이 얼마나 충족되는지 잰다.
전송 비용을 피하려고 서버에서 돈다. 정답 구조는 쓰지 않는다.
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts_cache")
from random_null import build_chains, load_atoms  # noqa: E402

CON = re.compile(r"-\s*contact:\s*\n\s*token1:\s*\[(\w+),\s*(\d+)\]\s*\n"
                 r"\s*token2:\s*\[(\w+),\s*(\d+)\]\s*\n\s*max_distance:\s*([\d.]+)")
Y = os.environ.get("REACH_Y", "data/ec/c10")
UN = "data/reach_flat/s17/un0"


def resmap(cif):
    ch = build_chains(load_atoms(Path(cif)), min_res=5)
    out = {}
    for cid, c in ch.items():
        k = sorted(c.keys(), key=lambda s: int(s))
        out[c[k[0]]["auth_asym"]] = {i + 1: np.asarray(c[x]["atoms"], float)
                                     for i, x in enumerate(k)}
    return out


def sat(cif, cons):
    R = resmap(cif)
    d = []
    for c1, i1, c2, i2, md in cons:
        A = R.get(c1, {}).get(int(i1))
        B = R.get(c2, {}).get(int(i2))
        if A is None or B is None:
            continue
        d.append((float(np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)).min()),
                  float(md)))
    if not d:
        return None
    return sum(1 for x, m in d if x <= m) / len(d), float(np.median([x for x, _ in d]))


out = {}
for cdir in sorted(os.listdir(UN)):
    p = os.path.join(UN, cdir)
    yf = os.path.join(Y, cdir + ".yaml")
    if not os.path.isdir(p) or not os.path.exists(yf):
        continue
    cons = CON.findall(open(yf, encoding="utf-8").read())
    if not cons:
        continue
    rows = []
    for f in sorted(os.listdir(p)):
        if not f.endswith(".cif"):
            continue
        r = sat(os.path.join(p, f), cons)
        if r:
            rows.append(dict(model=f, sat=r[0], med=r[1]))
    if rows:
        out[cdir.replace("MGBENCH_", "")] = rows
        s = [r["sat"] for r in rows]
        print("%-6s n=%2d  U(max)=%.2f  mean=%.2f  min=%.2f"
              % (cdir.replace("MGBENCH_", ""), len(s), max(s), np.mean(s), min(s)),
              flush=True)

OUT = os.environ.get("REACH_OUT", "data/_reach_sat_all.json")
json.dump(out, open(OUT, "w"), indent=1)
print("saved " + OUT)

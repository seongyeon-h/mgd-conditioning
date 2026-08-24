#!/usr/bin/env python
"""왜 교정 접촉이 결함 접촉보다 나쁜가 — 정답 없이 재는 진단.

`fxc` 는 세 씨드에서 PPI 1·2·2, `c10` 은 6·7·7 로 범위가 겹치지 않는다. 두 팔의 차이는
접촉쌍을 **어느 사본에서 뽑았는가** 뿐이다(둘 다 실재하는 KRAS-CypA 계면).

가설: **모델이 자연히 지으려는 배치가 따로 있고**, 그와 맞는 제약은 지켜지고 맞서는 제약은
어정쩡한 타협을 낳는다(그래서 `fxc` 가 중간 띠에 갇힌다).

검정: YAML 의 접촉쌍이 **예측에서 실제로 충족되는가**. 정답이 필요 없다.
  c10 충족률 > fxc 충족률  ⇒ 가설 지지
  둘 다 높음               ⇒ 제약은 지켜졌고 차이는 다른 데 있다
  둘 다 낮음               ⇒ 접촉 채널이 이 코호트에서 전달되지 않는다
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from random_null import build_chains, load_atoms  # noqa: E402

CON = re.compile(
    r"-\s*contact:\s*\n\s*token1:\s*\[(\w+),\s*(\d+)\]\s*\n"
    r"\s*token2:\s*\[(\w+),\s*(\d+)\]\s*\n\s*max_distance:\s*([\d.]+)")

BAD = ["8JYC", "8JYE", "8TBF", "8TBG", "8TBH", "8TBI", "8TBK", "8TBM", "8TBN",
       "9BGH", "9BHO", "9BHP", "9BHQ", "9BI1", "9BI2"]

ARMS = {"c10": (Path("data/ec_arms/c10"), Path("data/pred_c10")),
        "fxc": (Path("data/fix_arms/fxc"), Path("data/pred_fxc"))}


def resmap(cif):
    ch = build_chains(load_atoms(cif), min_res=5)
    out = {}
    for cid, c in ch.items():
        keys = sorted(c.keys(), key=lambda s: int(s))
        out[c[keys[0]]["auth_asym"]] = {i + 1: np.asarray(c[k]["atoms"], float)
                                        for i, k in enumerate(keys)}
    return out


def run(arm, ydir, pdir):
    tot = ok = 0
    meds = []
    per = []
    for pdb in BAD:
        y = ydir / ("MGBENCH_%s.yaml" % pdb)
        p = pdir / ("MGBENCH_%s" % pdb)
        if not y.exists() or not p.is_dir():
            continue
        cifs = sorted(p.glob("*.cif"))
        if not cifs:
            continue
        cons = CON.findall(y.read_text(encoding="utf-8"))
        if not cons:
            continue
        R = resmap(cifs[0])
        d = []
        for c1, i1, c2, i2, md in cons:
            A = R.get(c1, {}).get(int(i1))
            B = R.get(c2, {}).get(int(i2))
            if A is None or B is None:
                continue
            dd = float(np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)).min())
            d.append((dd, float(md)))
        if not d:
            continue
        n = len(d); k = sum(1 for x, m in d if x <= m)
        tot += n; ok += k
        meds.append(np.median([x for x, _ in d]))
        per.append((pdb, n, k, np.median([x for x, _ in d])))
    return tot, ok, (np.median(meds) if meds else None), per


if __name__ == "__main__":
    res = {}
    for arm, (ydir, pdir) in ARMS.items():
        if not ydir.exists():
            print("%s: yaml 디렉터리 없음 (%s)" % (arm, ydir)); continue
        res[arm] = run(arm, ydir, pdir)
        tot, ok, med, per = res[arm]
        if not tot:
            print("%s: 측정 없음" % arm); continue
        print("=== %s ===" % arm)
        print("  접촉 %d 중 충족 %d = %.0f%%  |  실측 거리 중앙 %.1f A (주문 6)"
              % (tot, ok, 100 * ok / tot, med))
        for pdb, n, k, m in per:
            print("    %-6s %2d/%2d  %.1f A" % (pdb, k, n, m))

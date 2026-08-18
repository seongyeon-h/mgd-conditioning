#!/usr/bin/env python
"""EXP-21 (E-A) · 빠진 **보조인자**를 입력에 되돌려 놓는 팔.

왜 필요한가
  MGBench-88 에서 정답 포켓(양쪽)으로도 살아나지 않는 26개를 층화한 결과, 그중 15개가
  KRAS-CypA 분자접착제이고 **전부 입력에 접착제 하나뿐**이었다. 등재 구조의 KRAS 는
  GNP(GTP 유사체) 또는 GDP+AF3 와 촉매 Mg2+ 를 물고 있다. KRAS 의 switch I/II 는
  뉴클레오타이드에 따라 형태가 정해지고, **그 영역이 곧 CypA-접착제 계면**이다.
  등재에 2종 이상의 결합 헤테로 성분을 가진 복합체는 미회수 16/26 대 회수 3/23 이다.

  즉 이 층의 결핍은 조건화 채널이 아니라 **입력의 화학 조성**일 수 있다. 그렇다면
  가중치를 건드리지 않고 리간드 한 줄을 더하는 것으로 고쳐진다 - 논문의 "학습이 아니라
  조건화" 우산에 **새 채널 한 줄**이 붙는다.

팔 구성
  a1   ctl          + 보조인자      제약 없이 조성만 고친다
  a2   pocket_both  + 보조인자      조성 + 포켓 제약
  a1g  ctl          + **규칙 예측** 보조인자   GT-free 공급기

  a1/a2 는 등재에 실제로 있는 보조인자를 넣는 **오라클**이다. a1g 는 서열만 보고
  P-loop 공통모티프 `G.{4}GK[ST]` 를 찾아 구아닌 뉴클레오타이드 + Mg2+ 를 넣는
  **정답 구조를 쓰지 않는** 공급기이며, 등재가 GDP+AF3 인 4개에서 오라클과 갈린다.
  ⚠️ 정확한 문자열 `GAGGVGKS` 로는 안 된다 - G12C/G12D 변이체에서 깨져 15개 중 3개만
  잡힌다. 반드시 정규식을 쓸 것.

사전등록 (판정선은 15개 중 PPI 성공 수, DockQ >= 0.49)
  a1 >= 4   -> 결핍은 조건화가 아니라 입력 화학 조성이다.
  a1 < 2 이고 a2 >= 6 -> 보조인자는 포켓 제약이 물리기 위한 **전제조건**이다.
  둘 다 낮다 -> 이 층은 다른 이유로 실패한다. E-B(접촉 채널 강제)로 넘어간다.

  보조 지표(정답 불필요): 예측된 뉴클레오타이드가 **P-loop 에 앉는가**. 사용자 자문의
  권고대로, 뉴클레오타이드가 엉뚱한 곳에 뜨면 a1/a2 는 조성을 고친 것이 아니므로
  `pocket: 뉴클레오타이드 -> P-loop` 제약을 덧댄 팔이 추가로 필요하다.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

# 소형 GTPase P-loop (Walker A) 공통모티프. G12 변이체에서도 깨지지 않는다.
PLOOP = re.compile(r"G.{4}GK[ST]")

# 등재 구조에서 읽은 보조인자 조성. 접착제(ZNI)는 이미 입력에 있으므로 뺀다.
DEPOSITED = {
    "MGBENCH_8TBF": ["GNP", "MG"], "MGBENCH_8TBG": ["GNP", "MG"],
    "MGBENCH_8TBH": ["GNP", "MG"], "MGBENCH_8TBI": ["GNP", "MG"],
    "MGBENCH_8TBJ": ["GNP", "MG"], "MGBENCH_8TBK": ["GNP", "MG"],
    "MGBENCH_8TBL": ["GNP", "MG"], "MGBENCH_8TBM": ["GNP", "MG"],
    "MGBENCH_8TBN": ["GNP", "MG"],
    "MGBENCH_9BI1": ["GNP", "MG"], "MGBENCH_9BI2": ["GNP", "MG"],
    "MGBENCH_9BGH": ["GDP", "AF3", "MG"], "MGBENCH_9BHO": ["GDP", "AF3", "MG"],
    "MGBENCH_9BHP": ["GDP", "AF3", "MG"], "MGBENCH_9BHQ": ["GDP", "AF3", "MG"],
}

IDS = list(DEPOSITED)


def free_ids(text: str, n: int) -> list[str]:
    """이미 쓰인 체인 id 를 피해 새 id 를 n 개 고른다."""
    used = set(re.findall(r"^\s*id:\s*([A-Za-z0-9]+)\s*$", text, re.M))
    out = []
    for ch in "DEFGHIJKLMNOPQRSTUVWXYZ":
        if ch not in used:
            out.append(ch)
        if len(out) == n:
            break
    return out


def rule_cofactor(row) -> list[str] | None:
    """서열만 보고 보조인자를 고른다 - 정답 구조를 쓰지 않는다."""
    for e in row["sequences"]:
        if "protein" in e and PLOOP.search(e["protein"]["sequence"]):
            return ["GNP", "MG"]        # 구아닌 뉴클레오타이드 + 촉매 금속
    return None


def add(text: str, ccds: list[str]) -> str:
    ids = free_ids(text, len(ccds))
    body = text.rstrip("\n")
    # constraints 블록이 있으면 그 앞(=sequences 끝)에 끼워 넣어야 한다.
    lines = body.split("\n")
    at = next((i for i, l in enumerate(lines) if l.startswith("constraints:")), len(lines))
    ins = []
    for cid, ccd in zip(ids, ccds):
        ins += ["  - ligand:", "      id: %s" % cid, "      ccd: %s" % ccd]
    return "\n".join(lines[:at] + ins + lines[at:]) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path,
                    default=Path("data/boltz_cache_input/cache_list.jsonl"))
    ap.add_argument("--oracle-dir", type=Path, default=Path("data/oracle"))
    ap.add_argument("--out", type=Path, default=Path("data/cof"))
    args = ap.parse_args()

    rows = {r["complex_id"]: r for r in
            (json.loads(l) for l in args.rows.open(encoding="utf-8"))}

    plan = {"a1": ("ctl", "dep"), "a2": ("pocket_both", "dep"), "a1g": ("ctl", "rule")}
    for arm in plan:
        (args.out / arm).mkdir(parents=True, exist_ok=True)

    stat = []
    for cid in IDS:
        row = rows[cid]
        rule = rule_cofactor(row)
        dep = DEPOSITED[cid]
        for arm, (src, kind) in plan.items():
            ccds = dep if kind == "dep" else rule
            if not ccds:
                continue
            base = (args.oracle_dir / src / ("%s.yaml" % cid)).read_text(encoding="utf-8")
            (args.out / arm / ("%s.yaml" % cid)).write_text(add(base, ccds), encoding="utf-8")
        stat.append(dict(complex_id=cid, deposited=dep, rule=rule,
                         rule_matches=(rule == dep)))

    (args.out / "cof_stats.jsonl").write_text(
        "".join(json.dumps(s) + "\n" for s in stat), encoding="utf-8")

    n = sum(1 for s in stat if s["rule"])
    agree = sum(1 for s in stat if s["rule_matches"])
    print("복합체 %d개 · 팔 %s" % (len(stat), ", ".join(plan)))
    print("규칙 예측기가 보조인자를 부여한 복합체: %d/%d" % (n, len(stat)))
    print("규칙이 등재 조성과 완전 일치: %d/%d (나머지는 GDP+AF3 를 GNP 로 대체)"
          % (agree, len(stat)))
    for arm in plan:
        print("  %-4s %d개" % (arm, len(list((args.out / arm).glob("*.yaml")))))


if __name__ == "__main__":
    main()

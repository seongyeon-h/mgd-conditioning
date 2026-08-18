#!/usr/bin/env python
"""EXP-20 준비 · 미공개 MGD 코어의 템플릿-OFF YAML 생성.

왜 필요한가
  영역 주장(참 잔기 0개도 작동한다)은 지금 계열 하나·씨드 하나에 얹혀 있다. 그 폭을
  넓히려면 컷오프 이후 공개된 MGD 코어(133행 / 93 PDB, Boltz-2 미공개)에서 같은 실험을
  돌려야 하는데, 이 집합에는 `data/yaml88_off` 에 해당하는 기본 YAML 이 없다.

  ⚠️ `mk_yaml88.py` 와 **같은 코드 경로**를 쓴다. 템플릿 블록만 없고 나머지는 동일해야
  MGBench-88 에서 얻은 결과와 비교 가능하다. MSA 경로 규약(`data/msa/<basename>`)도
  그대로 따른다.

  🔴 학습이 개입하지 않는 실험이므로 이 집합에 대한 누수 질문은 성립하지 않는다.
  오라클도 손상 스윕도 순수 추론이다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path,
                    default=Path("data/boltz_cache_input/cache_list_mgd_core.jsonl"))
    ap.add_argument("--ids", type=Path, default=Path("data/_mgdcore_usable.txt"),
                    help="적격 복합체 목록. 없으면 전체를 쓴다")
    ap.add_argument("--msa-dir", type=Path, default=Path("data/msa"))
    ap.add_argument("--out", type=Path, default=Path("data/yaml_mgdcore_off"))
    args = ap.parse_args()

    rows = {r["complex_id"]: r for r in
            (json.loads(l) for l in args.rows.open(encoding="utf-8"))}
    ids = ([l.strip() for l in args.ids.read_text().split() if l.strip()]
           if args.ids.exists() else sorted(rows))
    args.out.mkdir(parents=True, exist_ok=True)

    n_written, skip = 0, []
    for cid in ids:
        r = rows.get(cid)
        if r is None:
            skip.append((cid, "행 없음"))
            continue
        base = ["version: 1", "sequences:"]
        ok = True
        for e in r.get("sequences") or []:
            if "protein" in e:
                p = e["protein"]
                a3m = (args.msa_dir / Path(p["msa"]).name)
                if not a3m.exists():
                    ok = False
                    skip.append((cid, "MSA 없음 %s" % a3m.name))
                    break
                base += ["  - protein:",
                         "      id: %s" % p["id"],
                         "      sequence: %s" % p["sequence"],
                         "      msa: %s" % a3m.resolve().as_posix()]
            elif "ligand" in e:
                g = e["ligand"]
                base += ["  - ligand:", "      id: %s" % g["id"]]
                base.append("      ccd: %s" % g["ccd"] if g.get("ccd")
                            else "      smiles: '%s'" % g["smiles"])
        if not ok:
            continue
        (args.out / ("%s.yaml" % cid)).write_text("\n".join(base) + "\n",
                                                  encoding="utf-8")
        n_written += 1

    print("yaml %d개 -> %s" % (n_written, args.out))
    if skip:
        print("건너뜀 %d개:" % len(skip), skip[:5])


if __name__ == "__main__":
    main()

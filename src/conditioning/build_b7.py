#!/usr/bin/env python
"""EXP-22 (E-B) 3단계 · 두 채널을 각자의 자유도에 맞게 동시에 준다.

왜 이 팔이 필요한가
  2단계에서 갈렸다.
    포켓 제약(양쪽 정답)  리간드 RMSD 15.8 -> 10.8 A 로 **리간드**를 당기지만
                          계면은 못 만든다(PPI 0/22).
    강제된 접촉 20쌍(b6)  PPI 1 -> **7/22** 로 **계면**을 만들지만
                          리간드는 14.7 A 로 그대로다(MG 0).

  두 채널이 서로 다른 자유도를 담당한다는 진단과 정확히 맞는다. 포켓은 리간드의 위치를,
  접촉은 두 단백질의 상대 방향을 지정한다. 그러니 합쳐야 한다. 이 조합은 한 번도 돌린
  적이 없다(b4 는 접촉이 3쌍뿐이었다).

b7 = pocket_both 의 포켓 블록 + b6 의 강제된 접촉 20쌍
"""
from __future__ import annotations

import argparse
from pathlib import Path


def head_and_constraints(text: str) -> tuple[str, str]:
    lines = text.rstrip("\n").split("\n")
    at = next((i for i, l in enumerate(lines) if l.startswith("constraints:")), None)
    if at is None:
        return "\n".join(lines), ""
    return "\n".join(lines[:at]), "\n".join(lines[at + 1:])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--b6", type=Path, default=Path("data/frc/b6"))
    ap.add_argument("--pocket", type=Path, default=Path("data/oracle/pocket_both"))
    ap.add_argument("--out", type=Path, default=Path("data/frc/b7"))
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    n, skip = 0, []
    for f in sorted(args.b6.glob("*.yaml")):
        pk = args.pocket / f.name
        if not pk.exists():
            skip.append(f.stem)
            continue
        head, con = head_and_constraints(f.read_text(encoding="utf-8"))
        _, pkt = head_and_constraints(pk.read_text(encoding="utf-8"))
        if not pkt.strip() or not con.strip():
            skip.append(f.stem)
            continue
        (args.out / f.name).write_text(
            head + "\nconstraints:\n" + pkt + "\n" + con + "\n", encoding="utf-8")
        n += 1
    print("b7 %d개 -> %s" % (n, args.out))
    if skip:
        print("건너뜀:", [s[9:] for s in skip])


if __name__ == "__main__":
    main()

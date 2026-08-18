#!/usr/bin/env python
"""EXP-22 (E-B) · 무시되는 접촉 채널을 **퍼텐셜로 강제**한다.

왜 필요한가
  [[measurement_mgbench_unrescued_strata]] 에서 두 채널이 정반대로 실패함을 쟀다.
    pocket  제약: 충족률 0.91 (회수군 0.93과 동일) - **지켜지지만 축퇴**되어 있다.
                  리간드를 데리고 가는 강체 변환에 불변이라 상대 방향을 지정 못 한다.
    contact 제약: 충족률 0.00, 6 A 를 주문했는데 쌍 거리 중앙 **18.4 A** - **무시된다.**

  코드에서 이유가 확정됐다. `featurizerv2.py:2095` 가 `if not force: continue` 이므로
  force=False 인 접촉 제약은 **퍼텐셜에 항목이 0개**로 들어간다. 즉 z 조건화로만 들어가고
  확산 과정에서는 아무 힘도 받지 않는다. `contact_guidance_update` 는 기본 True 이므로
  `force: true` 만 주면 켜지고 `--use_potentials` 는 필요 없다(그 플래그는 입자 재샘플링
  까지 켜서 3배 비싸지고 효과가 뒤섞인다).

퍼텐셜의 실제 성질 (자문 우려에 대한 확인)
  - `ContactPotentital` 은 FlatBottomPotential 이고 k=1 인 **선형** 벌점이다. 조화 인력이
    아니므로 폭주하지 않는다.
  - union 집계가 soft-min(`union_lambda` 8.0 -> 0.0)이라 두 잔기의 **가장 가까운 원자쌍**만
    기준을 만족하면 된다. 모든 원자를 6 A 안에 밀어넣지 않는다.
  - 그래도 곁사슬 충돌 가능성은 남으므로 완화판(8 A)을 게이트로 준비한다.

팔
  b1  contact_true(force=true, 6 A)               강제만
  b2  pocket_both + contact_true (force 없음)      결합만 - 한 번도 안 해봄
  b4  pocket_both + contact_true(force=true)      결합 + 강제
  b3  contact_true(force=true, 8 A)               완화판 - 게이트로만 실행

대상
  포켓 오라클로도 안 살아난 26개 전부. 접촉 충족률 0.00 인 17개가 표적이고, 이미 물리는
  9개는 **강제가 해를 끼치지 않는지** 보는 내부 대조군이다.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path


def split_constraints(text: str) -> tuple[str, str]:
    """(sequences 본문, constraints 본문) 로 가른다."""
    lines = text.rstrip("\n").split("\n")
    at = next((i for i, l in enumerate(lines) if l.startswith("constraints:")), None)
    if at is None:
        return "\n".join(lines), ""
    return "\n".join(lines[:at]), "\n".join(lines[at + 1:])


def force_contacts(block: str, max_distance: float | None) -> str:
    """contact 블록마다 force: true 를 넣고, 필요하면 거리 기준을 바꾼다."""
    out = []
    for line in block.split("\n"):
        m = re.match(r"^(\s*)max_distance:\s*[\d.]+\s*$", line)
        if m and max_distance is not None:
            line = "%smax_distance: %g" % (m.group(1), max_distance)
        out.append(line)
        if m:
            out.append("%sforce: true" % m.group(1))
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oracle-dir", type=Path, default=Path("data/oracle"))
    ap.add_argument("--ids", type=Path, default=Path("data/_unrescued.txt"))
    ap.add_argument("--out", type=Path, default=Path("data/frc"))
    args = ap.parse_args()

    ids = [l.strip() for l in args.ids.read_text().split() if l.strip()]
    for arm in ("b1", "b2", "b3", "b4"):
        (args.out / arm).mkdir(parents=True, exist_ok=True)

    made = {a: 0 for a in ("b1", "b2", "b3", "b4")}
    skip = []
    for cid in ids:
        f_ctl = args.oracle_dir / "ctl" / ("%s.yaml" % cid)
        f_pkt = args.oracle_dir / "pocket_both" / ("%s.yaml" % cid)
        f_con = args.oracle_dir / "contact_true" / ("%s.yaml" % cid)
        if not (f_ctl.exists() and f_con.exists()):
            skip.append((cid, "입력 없음"))
            continue
        body, _ = split_constraints(f_ctl.read_text(encoding="utf-8"))
        _, con = split_constraints(f_con.read_text(encoding="utf-8"))
        pkt = ""
        if f_pkt.exists():
            _, pkt = split_constraints(f_pkt.read_text(encoding="utf-8"))
        if not con.strip():
            skip.append((cid, "접촉 제약 없음"))
            continue

        write = {
            "b1": body + "\nconstraints:\n" + force_contacts(con, None),
            "b3": body + "\nconstraints:\n" + force_contacts(con, 8.0),
        }
        if pkt.strip():
            write["b2"] = body + "\nconstraints:\n" + pkt + "\n" + con
            write["b4"] = body + "\nconstraints:\n" + pkt + "\n" + force_contacts(con, None)

        for arm, txt in write.items():
            (args.out / arm / ("%s.yaml" % cid)).write_text(
                txt.rstrip("\n") + "\n", encoding="utf-8")
            made[arm] += 1

    print("대상 %d개" % len(ids))
    for a, n in made.items():
        print("  %-3s %d개 -> %s" % (a, n, args.out / a))
    if skip:
        import collections
        print("건너뜀:", collections.Counter(x[1] for x in skip))


if __name__ == "__main__":
    main()

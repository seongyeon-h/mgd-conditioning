#!/usr/bin/env python
"""MD 증강 저장소 정리 — **조사가 먼저이고 삭제는 기본값이 아니다.**

배경: 팀은 MD 증강을 쓰지 않기로 합의했고 코드는 이미 있으므로, 공간이 모자라면
쓸모가 낮은 순으로 지워도 좋다는 위임을 받았다.

🔴 그런데 기록상 MD 실행은 **다른 팀**이 하고 있고 그 산출물은 `/data/aiffel/md` 에 있다
   (memory: decision_md_augmentation_targets — "Another team runs the MD (OpenMM,
   /data/aiffel/md ...). They asked only *which* rows.").
   우리 팀의 합의가 다른 팀의 데이터를 지울 근거는 되지 못한다. 그래서 이 스크립트는
   기본적으로 **아무것도 지우지 않는다.** 먼저 목록과 소유자를 찍고, 사람이 범위를
   확인한 다음에만 --apply 로 실행한다.

쓸모 순위 (낮을수록 먼저 지운다). 근거는 "지운 것을 다시 만들 수 있는가"와
"그것 없이 결정을 되짚을 수 있는가" 둘뿐이다.

  1 (가장 낮음) 궤적 원본 .dcd/.xtc/.trr/.h5/.nc
        같은 입력·같은 시드로 재생성 가능하고, 우리가 쓰려던 것은 궤적이 아니라
        거기서 고른 컨포머다. 용량의 대부분을 차지한다.
  2 평형화 단계 산출물 (equil/, 0.6 ns)
        생산 구간이 이미 있으면 의미가 없다.
  3 체크포인트/재시작 .chk .rst .rst7 .cpt
        이어 돌릴 계획이 있을 때만 값이 있는데, 이어 돌리지 않기로 했다.
  4 프레임별 PDB 덤프 frames/ *.pdb
        선정 컨포머 집합으로 이미 요약되었다면 중복이다.
  5 실패/중복 실행 디렉터리 (로그에 오류가 있거나 이름이 _old/_bak/_dup)

  절대 지우지 않는다 (--apply 여부와 무관):
        md_recommended.jsonl · md_priority.{jsonl,csv} · README*  · *.md
        선정 컨포머 최종본 · 실행 로그 *.log *.out (결정을 되짚는 근거)
        우리 저장소 밖의 경로, /data/aiffel 밖의 경로
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

TIERS = [
    (1, "궤적 원본", re.compile(r"\.(dcd|xtc|trr|h5|nc|netcdf)$", re.I)),
    (2, "평형화 산출물", re.compile(r"(^|/)(equil|equilibration|min)(/|$)", re.I)),
    (3, "체크포인트", re.compile(r"\.(chk|rst7?|cpt|restart)$", re.I)),
    (4, "프레임 덤프", re.compile(r"(^|/)frames?(/|$).*\.(pdb|cif)$", re.I)),
    (5, "실패·중복 실행", re.compile(r"(_old|_bak|_dup|\.failed)(/|$)", re.I)),
]
NEVER = re.compile(
    r"(md_recommended|md_priority|README|\.md$|\.log$|\.out$|\.jsonl$|\.csv$)", re.I)


def human(n: int) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return "%.1f %s" % (n, u)
        n /= 1024.0
    return "?"


def scan(root: Path):
    rows = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            p = Path(dirpath) / fn
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            rel = str(p).replace("\\", "/")
            if NEVER.search(rel):
                rows.append((0, "보존", p, sz)); continue
            tier = None
            for t, name, pat in TIERS:
                if pat.search(rel):
                    tier = (t, name); break
            rows.append(((tier[0] if tier else 9),
                         (tier[1] if tier else "분류 안 됨"), p, sz))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+", type=Path,
                    help="조사할 경로. /data/aiffel 밖은 거부한다.")
    ap.add_argument("--free-target-gb", type=float, default=0.0,
                    help="이만큼 확보되면 멈춘다. 0 이면 목록만 낸다.")
    ap.add_argument("--apply", action="store_true",
                    help="실제로 지운다. 기본값은 조사만.")
    a = ap.parse_args()

    for r in a.roots:
        s = str(r).replace("\\", "/")
        if not s.startswith("/data/aiffel"):
            raise SystemExit("거부: %s 는 /data/aiffel 밖이다." % s)

    rows = []
    for r in a.roots:
        if not r.exists():
            print("없음:", r); continue
        rows += scan(r)

    by_tier: dict[tuple, list] = {}
    for t, name, p, sz in rows:
        by_tier.setdefault((t, name), []).append((p, sz))

    total = sum(sz for _, _, _, sz in rows)
    print("총 %s, 파일 %d 개\n" % (human(total), len(rows)))
    print("%-4s %-16s %10s %8s" % ("순위", "분류", "용량", "파일"))
    for (t, name), items in sorted(by_tier.items()):
        s = sum(sz for _, sz in items)
        print("%-4s %-16s %10s %8d" % (t if t else "보존", name, human(s), len(items)))

    if not a.apply:
        print("\n조사만 했다. 지우려면 범위를 사람이 확인한 뒤 --apply 를 붙인다.")
        print("소유자 확인: ls -ld <경로>  /  stat -c '%U %G %n' <경로>")
        return

    need = int(a.free_target_gb * 1024 ** 3)
    freed = 0
    for (t, name), items in sorted(by_tier.items()):
        if t == 0 or t == 9:
            continue                       # 보존 · 분류 안 된 것은 건드리지 않는다
        for p, sz in sorted(items, key=lambda x: -x[1]):
            if need and freed >= need:
                print("\n목표 확보. 여기서 멈춘다."); return
            try:
                p.unlink(); freed += sz
                print("삭제 [%d %s] %s (%s)" % (t, name, p, human(sz)))
            except OSError as e:
                print("실패:", p, e)
    print("\n확보 %s" % human(freed))


if __name__ == "__main__":
    main()

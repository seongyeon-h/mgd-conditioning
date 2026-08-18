#!/usr/bin/env bash
# 예측 좌표로 재구성한 국소성 필터의 구조 시험 (GT 좌표 의존 제거 확인)
# 앞선 작업이 GPU 를 놓을 때까지 기다린 뒤 씨드 3개.
set -u
# 저장소 루트를 스크립트 위치에서 계산한다 — 어디서 실행해도 상대경로가 맞는다.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# 백본 위치는 환경변수로 바꿀 수 있다 (기본값은 저장소 안의 checkpoints/).
BOLTZ_CKPT="${BOLTZ_CKPT:-checkpoints/boltz2_conf.ckpt}"
BOLTZ_CACHE="${BOLTZ_CACHE:-checkpoints}"
# 프로젝트 환경 스크립트가 있으면 읽는다 (없어도 진행).
[ -f env.sh ] && source env.sh
L=logs/locp_chain.log
say(){ echo "[$(date +%m-%d_%H:%M)] [locp] $*" >> "$L"; }
for i in $(seq 1 2880); do
  nb=$(ps -eo cmd | grep -c '[b]oltz predict')
  na=$(ps -eo cmd | grep -c '[r]un_arm.sh')
  nc=$(ps -eo cmd | grep -c '[r]un_e20_arms2.sh')
  nm=$(ps -eo cmd | grep -c '[c]ache_trunk.py')
  if [ "$nb" -eq 0 ] && [ "$na" -eq 0 ] && [ "$nc" -eq 0 ] && [ "$nm" -eq 0 ]; then break; fi
  sleep 60
done
say "=== 선행 종료 확인, 시작 ==="
for s in 17 7 8; do
  say "씨드 $s"
  bash run_arm.sh "locp_s$s" "$s" data/e18lp/locp9 data/e18lp/locp15
done
say "DONE"

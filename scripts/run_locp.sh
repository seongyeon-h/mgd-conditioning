#!/usr/bin/env bash
# 예측 좌표로 재구성한 국소성 필터의 구조 시험 (GT 좌표 의존 제거 확인)
# 앞선 작업이 GPU 를 놓을 때까지 기다린 뒤 씨드 3개.
set -u
cd /data/aiffel/run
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

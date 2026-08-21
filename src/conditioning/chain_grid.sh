#!/usr/bin/env bash
# EXP-2B 후속 체인 — run_grid.sh 가 끝나면 재채점하고 사전등록된 분석을 돌린다.
#
# 왜 체인인가: 실행이 길고 사람이 자리에 없다. 채점 인자 누락으로 한 번 비어 나온 적이
# 있으므로(예측은 grid_flat 에 보존), 재채점을 반드시 거친 뒤 분석으로 넘어간다.
set -u
cd /data/aiffel/run
L=logs/grid_chain2.log
mkdir -p logs
say() { echo "[$(date +%m-%d_%H:%M)] [chain2] $*" >> "$L"; }

say "=== 대기 시작 ==="
for i in $(seq 1 2880); do
  if ! ps -eo cmd | grep -q '[r]un_grid.sh'; then break; fi
  sleep 60
done
say "run_grid 종료 확인"

bash scripts_cache/rescore_grid.sh
say "재채점 종료: $(ls data/grid_score_*.jsonl 2>/dev/null | wc -l) 파일"

python3 scripts_cache/analyse_grid.py >> "$L" 2>&1
say "분석 종료: $(stat -c %s data/grid_analysis.json 2>/dev/null || echo 0) 바이트"
say "=== CHAIN DONE ==="

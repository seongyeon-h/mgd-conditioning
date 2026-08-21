#!/usr/bin/env bash
# EXP-2B · 주 층 mgd50 재채점 — 행 파일이 틀렸다.
#
# 🔴 `data/boltz_cache_input/cache_list.jsonl` 에는 **NEWPDB 행이 0개**다(4,644행 전부
#    다른 출처). mgd50 은 컷오프 이후 MGD 코어라 거기 없고, 그래서 모든 팔이 0행을 냈다.
#    bu20(MGBENCH_*)은 같은 파일로 정상 채점됐다.
#    맞는 행 파일은 EXP-20 이 쓴 `data/_e20t.jsonl` — 정확히 그 50개이고
#    structure_path 도 살아 있다.
#
# 예측은 다시 돌리지 않는다. data/grid_arm/mgd50_s*/ 에 재정리돼 있다.
set -u
source /data/aiffel/mgd/env.sh
cd /data/aiffel/run

L=logs/grid_mgd50.log
mkdir -p logs
say() { echo "[$(date +%m-%d_%H:%M)] [mgd50] $*" >> "$L"; }
ROWS=data/_e20t.jsonl
[ -f "$ROWS" ] || { say "🔴 행 파일 없음"; exit 1; }

say "=== mgd50 재채점 ($(wc -l < $ROWS) 행) ==="
for dest in data/grid_arm/mgd50_s*/; do
  key="$(basename "$dest")"; sd="${key##*_s}"
  for armdir in "$dest"*/; do
    [ -d "$armdir" ] || continue
    arm="$(basename "$armdir")"
    out="data/grid_score_mgd50_s${sd}_${arm}.jsonl"
    python3 scripts_cache/score_pilot.py \
      --preds "$armdir" --jsonl "$ROWS" --out "$out" >> "$L" 2>&1
    say "  s$sd $arm -> $(wc -l < "$out" 2>/dev/null || echo 0) 행"
  done
done

say "=== 분석 재실행 ==="
python3 scripts_cache/analyse_grid.py >> "$L" 2>&1
say "분석 $(stat -c %s data/grid_analysis.json 2>/dev/null || echo 0) 바이트"
say "=== MGD50 DONE ==="

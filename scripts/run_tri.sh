#!/usr/bin/env bash
# EXP-24 · 조건화가 화합물 판별(히트 선별)에 쓸 수 있는가
#   off  제약 없음 (기준 스크리닝)
#   on   레퍼런스 복합체에서 옮긴 쌍 단위 조건화 + 샘플러 강화
# 양성 30 / 음성 30 (교차 짝짓기) · 계열 16 · 컷오프 이후 MGD 코어
set -u
source /data/aiffel/mgd/env.sh
cd /data/aiffel/run
LOG=logs/tri.log; mkdir -p logs
say() { echo "[$(date +%m-%d_%H:%M)] [tri] $*" | tee -a $LOG; }
for i in $(seq 1 1200); do
  n=$(( $(ps -eo cmd | grep -c "[r]un_arm.sh") + $(ps -eo cmd | grep -c "[b]oltz predict") ))
  [ "$n" -eq 0 ] && break; sleep 30
done
say "시작."
flatten() {
  local tag=$1 dest=$2; mkdir -p "$dest"
  find "data/${tag}_out" -name "*__*_model_*.cif" | while read -r f; do
    b=$(basename "$f"); arm=${b%%__*}; rest=${b#*__}
    cid=${rest%%_model_*}; n=${rest##*_model_}; n=${n%.cif}
    d="$dest/$arm/$cid"; mkdir -p "$d"; cp "$f" "$d/${cid}_model_${n}.cif"
    cj="$(dirname "$f")/confidence_${b%.cif}.json"; [ -f "$cj" ] && cp "$cj" "$d/confidence_${cid}_model_${n}.json"
  done
}
say "--- off (제약 없음) ---"
bash scripts/run_arm.sh tri_off 17 data/tri/off
say "예측 $(find data/tri_off_out -name "*_model_0.cif" 2>/dev/null | wc -l)/60"
flatten tri_off data/tri_flat
say "--- on (조건화 + 샘플러) ---"
EXTRA_ARGS="--use_potentials" bash scripts/run_arm.sh tri_on 17 data/tri/on
say "예측 $(find data/tri_on_out -name "*_model_0.cif" 2>/dev/null | wc -l)/60"
flatten tri_on data/tri_flat
say "=== EXP-24 예측 완료 ==="

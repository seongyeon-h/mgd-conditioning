#!/usr/bin/env bash
# E-S6 · 실패하는 6개를 제약 약화로 고칠 수 있는가.
#   w8    같은 10쌍, max_distance 8
#   k3    3쌍만, 6 유지
#   k3w8  3쌍 + 8
# 조건은 c10 과 동일(씨드 17, 200스텝, recycling 3, 2샘플, --use_potentials).
set -u
source /data/aiffel/mgd/env.sh
cd /data/aiffel/run
L=logs/es6_chain.log; mkdir -p logs
say() { echo "[$(date +%m-%d_%H:%M)] [es6] $*" >> "$L"; }

for i in $(seq 1 2880); do
  nb=$(ps -eo cmd | grep -c '[b]oltz predict'); na=$(ps -eo cmd | grep -c '[r]un_arm.sh')
  [ "$nb" -eq 0 ] && [ "$na" -eq 0 ] && break
  sleep 30
done
say "=== 시작 ==="

flatten() {
  local tag=$1 dest=$2; mkdir -p "$dest"
  find "data/${tag}_out" -name "*__*_model_*.cif" | while read -r f; do
    b=$(basename "$f"); arm=${b%%__*}; rest=${b#*__}
    cid=${rest%%_model_*}; n=${rest##*_model_}; n=${n%.cif}
    d="$dest/$arm/$cid"; mkdir -p "$d"; cp -f "$f" "$d/${cid}_model_${n}.cif"
  done
}

for sd in ${SEEDS:-17}; do
  TAG="es6_s${sd}"; say "$TAG 시작"
  EXTRA_ARGS="--use_potentials" bash scripts_cache/run_arm.sh "$TAG" "$sd" \
    data/es6_arms/w8 data/es6_arms/k3 data/es6_arms/k3w8
  say "$TAG 예측 $(find data/${TAG}_out -name '*_model_0.cif' 2>/dev/null | wc -l)"
  FLAT="data/es6_flat/s${sd}"; flatten "$TAG" "$FLAT"
  for a in w8 k3 k3w8; do
    [ -d "$FLAT/$a" ] || continue
    python3 scripts_cache/score_pilot.py --preds "$FLAT/$a" \
      --jsonl data/boltz_cache_input/cache_list.jsonl \
      --out "data/es6_score_s${sd}_${a}.jsonl" >> "$L" 2>&1
    say "  채점 $a -> $(wc -l < data/es6_score_s${sd}_${a}.jsonl 2>/dev/null || echo 0) 행"
  done
  rm -rf "data/${TAG}_out" "data/${TAG}_sh"
  say "$TAG 정리. 여유 $(df -h /data | tail -1 | awk '{print $4}')"
done
say "=== ES6 DONE ==="

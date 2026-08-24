#!/usr/bin/env bash
# E-R6c · fxn = 교정 접촉 10쌍만 (포켓 없음) + force. 2x2 의 빈 칸을 채운다.
set -u
source /data/aiffel/mgd/env.sh
cd /data/aiffel/run
L=logs/fix_chain.log; mkdir -p logs
say() { echo "[$(date +%m-%d_%H:%M)] [fxn] $*" >> "$L"; }
for i in $(seq 1 2880); do
  nb=$(ps -eo cmd | grep -c '[b]oltz predict'); na=$(ps -eo cmd | grep -c '[r]un_arm.sh')
  [ "$nb" -eq 0 ] && [ "$na" -eq 0 ] && break
  sleep 30
done
say "=== 선행 작업 없음 확인. 시작 ==="
flatten() {
  local tag=$1 dest=$2; mkdir -p "$dest"
  find "data/${tag}_out" -name "*__*_model_*.cif" | while read -r f; do
    b=$(basename "$f"); arm=${b%%__*}; rest=${b#*__}
    cid=${rest%%_model_*}; n=${rest##*_model_}; n=${n%.cif}
    d="$dest/$arm/$cid"; mkdir -p "$d"; cp -f "$f" "$d/${cid}_model_${n}.cif"
  done
}
for sd in ${SEEDS:-17}; do
  TAG="fxn_s${sd}"; say "$TAG 시작"
  EXTRA_ARGS="--use_potentials" bash scripts_cache/run_arm.sh "$TAG" "$sd" data/fix_arms/fxn
  say "$TAG 예측 $(find data/${TAG}_out -name '*_model_0.cif' 2>/dev/null | wc -l) cif"
  FLAT="data/fix_flat/s${sd}"; flatten "$TAG" "$FLAT"
  python3 scripts_cache/score_pilot.py --preds "$FLAT/fxn" \
    --jsonl data/boltz_cache_input/cache_list.jsonl \
    --out "data/fix_score_s${sd}_fxn.jsonl" >> "$L" 2>&1
  say "  채점 fxn -> $(wc -l < data/fix_score_s${sd}_fxn.jsonl 2>/dev/null || echo 0) 행"
  rm -rf "data/${TAG}_out" "data/${TAG}_sh"
  say "$TAG 정리. 여유 $(df -h /data | tail -1 | awk '{print \$4}')"
done
say "=== FXC DONE ==="

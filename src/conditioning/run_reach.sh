#!/usr/bin/env bash
# E-S1 · 도달가능성 — 제약 없이 10 표본을 뽑아, 걸지 않은 제약이 우연히 충족되는지 본다.
#
# c10 과 모든 조건을 맞춘다(씨드 17, 200 스텝, recycling 3, --use_potentials).
# 다른 것은 **제약이 없다는 것과 표본이 10개라는 것** 둘뿐이다.
set -u
source /data/aiffel/mgd/env.sh
cd /data/aiffel/run
L=logs/reach_chain.log; mkdir -p logs
say() { echo "[$(date +%m-%d_%H:%M)] [reach] $*" >> "$L"; }
for i in $(seq 1 2880); do
  nb=$(ps -eo cmd | grep -c '[b]oltz predict'); na=$(ps -eo cmd | grep -c '[r]un_arm.sh')
  [ "$nb" -eq 0 ] && [ "$na" -eq 0 ] && break
  sleep 30
done
say "=== 시작 (샘플 ${SAMPLES:-10}) ==="
flatten() {
  local tag=$1 dest=$2; mkdir -p "$dest"
  find "data/${tag}_out" -name "*__*_model_*.cif" | while read -r f; do
    b=$(basename "$f"); arm=${b%%__*}; rest=${b#*__}
    cid=${rest%%_model_*}; n=${rest##*_model_}; n=${n%.cif}
    d="$dest/$arm/$cid"; mkdir -p "$d"; cp -f "$f" "$d/${cid}_model_${n}.cif"
  done
}
for sd in ${SEEDS:-17}; do
  TAG="reach_s${sd}"; say "$TAG 시작"
  SAMPLES=${SAMPLES:-10} EXTRA_ARGS="--use_potentials" \
    bash scripts_cache/run_arm.sh "$TAG" "$sd" data/reach_arms/un0
  say "$TAG 예측 $(find data/${TAG}_out -name '*_model_0.cif' 2>/dev/null | wc -l) 복합체"
  FLAT="data/reach_flat/s${sd}"; flatten "$TAG" "$FLAT"
  say "  평탄화 $(find $FLAT -name '*.cif' | wc -l) cif"
  python3 scripts_cache/score_pilot.py --preds "$FLAT/un0" \
    --jsonl data/boltz_cache_input/cache_list.jsonl \
    --out "data/reach_score_s${sd}_un0.jsonl" >> "$L" 2>&1
  say "  채점 -> $(wc -l < data/reach_score_s${sd}_un0.jsonl 2>/dev/null || echo 0) 행"
  # 🔴 표본을 지우지 않는다. 표본 자체가 이 실험의 측정 대상이다.
  rm -rf "data/${TAG}_out" "data/${TAG}_sh"
  say "$TAG 정리(원본만). 여유 $(df -h /data | tail -1 | awk '{print $4}')"
done
say "=== REACH DONE ==="

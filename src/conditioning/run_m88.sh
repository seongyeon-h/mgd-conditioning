#!/usr/bin/env bash
# E-M1 · MGBench-88 전체에서 MG 실패를 컨포머와 배치로 분해한다.
#   m88   대표 수치 조리법 그대로 (템플릿 ON, SMILES)
#   m88c  같은 것에서 SMILES -> ccd (컨포머 출처만 바꿈)
# 조건은 프로젝트 규약: 200 스텝 · recycling 3 · 2 샘플 · --use_potentials.
set -u
source /data/aiffel/mgd/env.sh
cd /data/aiffel/run
L=logs/m88_chain.log; mkdir -p logs
say() { echo "[$(date +%m-%d_%H:%M)] [m88] $*" >> "$L"; }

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
  TAG="m88_s${sd}"; say "$TAG 시작"
  EXTRA_ARGS="--use_potentials" bash scripts_cache/run_arm.sh "$TAG" "$sd" \
    data/m88_arms/m88 data/m88_arms/m88c
  say "$TAG 예측 $(find data/${TAG}_out -name '*_model_0.cif' 2>/dev/null | wc -l)"
  FLAT="data/m88_flat/s${sd}"; flatten "$TAG" "$FLAT"
  for a in m88 m88c; do
    [ -d "$FLAT/$a" ] || continue
    python3 scripts_cache/score_pilot.py --preds "$FLAT/$a" \
      --jsonl data/boltz_cache_input/cache_list.jsonl \
      --out "data/m88_score_s${sd}_${a}.jsonl" >> "$L" 2>&1
    say "  채점 $a -> $(wc -l < data/m88_score_s${sd}_${a}.jsonl 2>/dev/null || echo 0) 행"
  done
  # 🔴 예측을 지우지 않는다 — 컨포머 오차를 재려면 구조가 필요하다
  rm -rf "data/${TAG}_out" "data/${TAG}_sh"
  say "$TAG 정리(원본만). 여유 $(df -h /data | tail -1 | awk '{print $4}')"
done
say "=== M88 DONE ==="

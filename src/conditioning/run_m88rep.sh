#!/usr/bin/env bash
# E-M2b · m88a 의 씨드 복제. 이 프로젝트는 씨드 하나짜리 주장을 두 번 철회했다
# (LoRA, 충족률 선택자). +13 / 계열가중 +7.8%p 를 주장하려면 이것이 없으면 안 된다.
#
# 짝지은 비교를 유지하려고 **기저(m88c)도 같은 씨드로** 돌린다.
#   씨드 7, 8 x {m88c, m88a} = 348 예측
# 열화 실험이 끝날 때까지 기다렸다가 시작한다.
set -u
source /data/aiffel/mgd/env.sh
cd /data/aiffel/run
L=logs/m88rep_chain.log; mkdir -p logs
say() { echo "[$(date +%m-%d_%H:%M)] [m88rep] $*" >> "$L"; }

for i in $(seq 1 2880); do
  nb=$(ps -eo cmd | grep -c '[b]oltz predict'); na=$(ps -eo cmd | grep -c '[r]un_arm.sh')
  [ "$nb" -eq 0 ] && [ "$na" -eq 0 ] && break
  sleep 60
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

for sd in 7 8; do
  TAG="m88rep_s${sd}"; say "$TAG 시작"
  EXTRA_ARGS="--use_potentials" bash scripts_cache/run_arm.sh "$TAG" "$sd" \
    data/m88_arms/m88c data/m88_arms/m88a
  say "$TAG 예측 $(find data/${TAG}_out -name '*_model_0.cif' 2>/dev/null | wc -l)"
  FLAT="data/m88rep_flat/s${sd}"; flatten "$TAG" "$FLAT"
  for a in m88c m88a; do
    [ -d "$FLAT/$a" ] || continue
    python3 scripts_cache/score_pilot.py --preds "$FLAT/$a" \
      --jsonl data/boltz_cache_input/cache_list.jsonl \
      --out "data/m88rep_score_s${sd}_${a}.jsonl" >> "$L" 2>&1
    say "  채점 s${sd} $a -> $(wc -l < data/m88rep_score_s${sd}_${a}.jsonl 2>/dev/null || echo 0) 행"
  done
  rm -rf "data/${TAG}_out" "data/${TAG}_sh"
  say "$TAG 정리. 여유 $(df -h /data | tail -1 | awk '{print $4}')"
done
say "=== M88REP DONE ==="

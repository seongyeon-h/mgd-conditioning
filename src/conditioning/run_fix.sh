#!/usr/bin/env bash
# E-R6 · 표적 재구축 실행 — 결함 16개에 비로소 정답 포켓을 준다.
#
#   fxo  두 사슬 모두 정답 포켓 (오라클)
#   fxw  약한 쪽만 정답 포켓
#
# 조건은 c10/lgc 계열과 동일: ccd 리간드 · force 없음(포켓만) · --use_potentials.
# 대조군은 이미 있는 c10(결함 포켓) 및 lgc 다. 추가 실행 없음.
#
# 🔴 사전등록 판정은 scripts_cache/build_fixed_targets.py 상단에 고정돼 있다.
set -u
source /data/aiffel/mgd/env.sh
cd /data/aiffel/run

L=logs/fix_chain.log
mkdir -p logs
say() { echo "[$(date +%m-%d_%H:%M)] [fix] $*" >> "$L"; }

ARMS="data/fix_arms/fxo data/fix_arms/fxw"
SEEDS="${SEEDS:-17}"

for i in $(seq 1 2880); do
  nb=$(ps -eo cmd | grep -c '[b]oltz predict')
  na=$(ps -eo cmd | grep -c '[r]un_arm.sh')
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

for sd in $SEEDS; do
  TAG="fix_s${sd}"
  say "$TAG 시작"
  EXTRA_ARGS="--use_potentials" bash scripts_cache/run_arm.sh "$TAG" "$sd" $ARMS
  n=$(find "data/${TAG}_out" -name '*_model_0.cif' 2>/dev/null | wc -l)
  say "$TAG 예측 $n cif"

  FLAT="data/fix_flat/s${sd}"
  flatten "$TAG" "$FLAT"
  for a in fxo fxw; do
    [ -d "$FLAT/$a" ] || continue
    # 🔴 --jsonl 필수. 빠뜨리면 0 행이 나온다(lig 계열에서 이미 한 번 당했다).
    python3 scripts_cache/score_pilot.py --preds "$FLAT/$a" \
      --jsonl data/boltz_cache_input/cache_list.jsonl \
      --out "data/fix_score_s${sd}_${a}.jsonl" >> "$L" 2>&1
    say "  채점 $a -> $(wc -l < data/fix_score_s${sd}_${a}.jsonl 2>/dev/null || echo 0) 행"
  done
  rm -rf "data/${TAG}_out" "data/${TAG}_sh"
  say "$TAG 정리. 여유 $(df -h /data | tail -1 | awk '{print $4}')"
done
say "=== FIX DONE ==="

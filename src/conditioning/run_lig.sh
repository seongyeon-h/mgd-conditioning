#!/usr/bin/env bash
# E-R7/E-R8 · MG 공략 — 리간드 컨포머 출처와 내부 구조 고정
#
# 기저는 c10 (리간드 기준 최적: 중앙 lig_rmsd 7.25 대 c20 의 7.99).
#   lgc  = c10 의 SMILES 를 ccd: 로 교체        (컨포머 출처를 가른다)
#   lga  = lgc + 분자 내 접힘 제약 12쌍          (내부 구조를 못박는다, 오라클 팔)
# 대조군은 이미 존재하는 c10 자체다. 추가 실행 없음.
#
# ec 계열과 동일 조건: 포켓 + force + --use_potentials.
# 씨드 17 로 먼저 읽고, 신호가 있으면 7·8 을 추가한다.
set -u
source /data/aiffel/mgd/env.sh
cd /data/aiffel/run

L=logs/lig_chain.log
mkdir -p logs
say() { echo "[$(date +%m-%d_%H:%M)] [lig] $*" >> "$L"; }

ARMS="data/lig_arms/lgc data/lig_arms/lga"
SEEDS="${SEEDS:-17}"

for i in $(seq 1 2880); do
  nb=$(ps -eo cmd | grep -c '[b]oltz predict')
  na=$(ps -eo cmd | grep -c '[r]un_arm.sh')
  [ "$nb" -eq 0 ] && [ "$na" -eq 0 ] && break
  sleep 30
done
say "=== 선행 작업 없음 확인. 시작 ==="

flatten() {   # run_ec.sh 와 동일 규약: <팔>__<복합체>_model_N.cif -> <dest>/<팔>/<복합체>/
  local tag=$1 dest=$2; mkdir -p "$dest"
  find "data/${tag}_out" -name "*__*_model_*.cif" | while read -r f; do
    b=$(basename "$f"); arm=${b%%__*}; rest=${b#*__}
    cid=${rest%%_model_*}; n=${rest##*_model_}; n=${n%.cif}
    d="$dest/$arm/$cid"; mkdir -p "$d"; cp -f "$f" "$d/${cid}_model_${n}.cif"
  done
}

for sd in $SEEDS; do
  TAG="lig_s${sd}"
  say "$TAG 시작"
  EXTRA_ARGS="--use_potentials" bash scripts_cache/run_arm.sh "$TAG" "$sd" $ARMS
  n=$(find "data/${TAG}_out" -name '*_model_0.cif' 2>/dev/null | wc -l)
  say "$TAG 예측 $n cif"

  FLAT="data/lig_flat/s${sd}"
  flatten "$TAG" "$FLAT"
  for a in lgc lga; do
    [ -d "$FLAT/$a" ] || continue
    python3 scripts_cache/score_pilot.py --preds "$FLAT/$a" \
      --out "data/lig_score_s${sd}_${a}.jsonl" >> "$L" 2>&1
    say "  채점 $a -> $(wc -l < data/lig_score_s${sd}_${a}.jsonl 2>/dev/null || echo 0) 행"
  done
  rm -rf "data/${TAG}_out" "data/${TAG}_sh"
  say "$TAG 정리. 여유 $(df -h /data | tail -1 | awk '{print $4}')"
done

say "=== LIG DONE ==="

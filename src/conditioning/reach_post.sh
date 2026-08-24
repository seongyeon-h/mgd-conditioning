#!/usr/bin/env bash
# E-S1 후처리 — run_arm.sh 직접 호출이라 평탄화·채점을 따로 한다.
#
#   1) 평탄화: reach_s17_out -> reach_flat/s17/un0/<복합체>/<복합체>_model_N.cif (N=0..9)
#   2) 전 표본 채점(오라클 best-of-10 기준선)
#   🔴 표본을 지우지 않는다. 표본이 이 실험의 측정 대상이다.
set -u
source /data/aiffel/mgd/env.sh
cd /data/aiffel/run
L=logs/reach_chain.log
say() { echo "[$(date +%m-%d_%H:%M)] [reach-post] $*" >> "$L"; }

FLAT=data/reach_flat/s17
mkdir -p "$FLAT"
find data/reach_s17_out -name "*__*_model_*.cif" | while read -r f; do
  b=$(basename "$f"); arm=${b%%__*}; rest=${b#*__}
  cid=${rest%%_model_*}; n=${rest##*_model_}; n=${n%.cif}
  d="$FLAT/$arm/$cid"; mkdir -p "$d"; cp -f "$f" "$d/${cid}_model_${n}.cif"
done
say "평탄화 $(find $FLAT -name '*.cif' | wc -l) cif / $(ls $FLAT/un0 2>/dev/null | wc -l) 복합체"

python3 scripts_cache/score_pilot.py --preds "$FLAT/un0" \
  --jsonl data/boltz_cache_input/cache_list.jsonl \
  --out data/reach_score_s17_un0_oracle.jsonl >> "$L" 2>&1
say "전표본 채점(오라클 best-of-10) -> $(wc -l < data/reach_score_s17_un0_oracle.jsonl 2>/dev/null || echo 0) 행"
say "=== POST DONE ==="

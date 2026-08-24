#!/usr/bin/env bash
# E-S1 씨드 7 후처리 — 무제약 기준선의 복제.
set -u
source /data/aiffel/mgd/env.sh
cd /data/aiffel/run
until [ "$(ps -eo cmd | grep -c '[b]oltz predict')" -eq 0 ]; do sleep 30; done

FLAT=data/reach_flat/s7
mkdir -p "$FLAT"
find data/reach_s7_out -name "*__*_model_*.cif" | while read -r f; do
  b=$(basename "$f"); arm=${b%%__*}; rest=${b#*__}
  cid=${rest%%_model_*}; n=${rest##*_model_}; n=${n%.cif}
  d="$FLAT/$arm/$cid"; mkdir -p "$d"; cp -f "$f" "$d/${cid}_model_${n}.cif"
done
echo "flat $(find "$FLAT" -name '*.cif' | wc -l)"

python3 scripts_cache/score_pilot.py --preds "$FLAT/un0" \
  --jsonl data/boltz_cache_input/cache_list.jsonl \
  --out data/reach_score_s7_un0_oracle.jsonl 2>&1 | tail -2

sed 's#UN = "data/reach_flat/s17/un0"#UN = "data/reach_flat/s7/un0"#' \
  scripts_cache/reach_sat_server.py > scripts_cache/_reach_sat_s7.py
REACH_OUT=data/_reach_sat_all_s7.json python3 scripts_cache/_reach_sat_s7.py 2>&1 | tail -3
echo "POST7 DONE"

#!/usr/bin/env bash
# EXP-2B 복구 — 예측을 다시 돌리지 않는다. 두 가지를 고친다.
#
# 🔴 결함 1 · flatten 이 팔 이름을 잃었다.
#    run_arm.sh 는 입력을 `<팔>__<복합체>.yaml` 로 샤딩하므로 산출물도
#    `<팔>__<복합체>_model_N.cif` 다. 프로젝트 관례(run_ec.sh)는 이를
#    `<dest>/<팔>/<복합체>/<복합체>_model_N.cif` 로 되돌려 놓는데, 내 flatten 은
#    보이는 대로 복사해 `boltz_results_gN/` 밑에 그대로 두었다.
#    다행히 **파일명이 팔을 담고 있고 694개가 전부 고유**하므로 손실은 없다.
#
# 🔴 결함 2 · 분석기가 numpy 를 못 찾았다. chain_grid.sh 가 env.sh 를 소싱하지 않아
#    시스템 python3 로 돌았다. 여기서는 소싱한다.
#
# 채점기는 `<preds>/<cid>/<cid>*` 또는 `<preds>/<cid>*` 를 찾으므로 위 구조면 된다.
# confidence json 은 채점에 쓰이지 않는다(score_pilot.py 에 참조 없음).
set -u
source /data/aiffel/mgd/env.sh
cd /data/aiffel/run

L=logs/grid_refix.log
mkdir -p logs
say() { echo "[$(date +%m-%d_%H:%M)] [refix] $*" >> "$L"; }
ROWS=data/boltz_cache_input/cache_list.jsonl

say "=== 재정리 시작 ==="
for flat in data/grid_flat/*/; do
  key="$(basename "$flat")"                # mgd50_s17
  dest="data/grid_arm/${key}"
  mkdir -p "$dest"
  n=0
  find "$flat" -name '*__*_model_*.cif' | while read -r f; do
    b="$(basename "$f")"
    arm="${b%%__*}"
    rest="${b#*__}"
    cid="${rest%%_model_*}"
    idx="${rest##*_model_}"; idx="${idx%.cif}"
    d="$dest/$arm/$cid"
    mkdir -p "$d"
    cp -f "$f" "$d/${cid}_model_${idx}.cif"
  done
  say "  $key -> $(find "$dest" -name '*.cif' | wc -l) cif, 팔 $(ls "$dest" | tr '\n' ' ')"
done

say "=== 재채점 ==="
for dest in data/grid_arm/*/; do
  key="$(basename "$dest")"
  co="${key%%_*}"; sd="${key##*_s}"
  for armdir in "$dest"*/; do
    [ -d "$armdir" ] || continue
    arm="$(basename "$armdir")"
    out="data/grid_score_${co}_s${sd}_${arm}.jsonl"
    if [ -s "$out" ] && [ "$(wc -l < "$out")" -gt 0 ]; then
      say "  건너뜀 $co s$sd $arm ($(wc -l < "$out") 행)"; continue
    fi
    python3 scripts_cache/score_pilot.py \
      --preds "$armdir" --jsonl "$ROWS" --out "$out" >> "$L" 2>&1
    say "  채점 $co s$sd $arm -> $(wc -l < "$out" 2>/dev/null || echo 0) 행"
  done
done

# 팔 이름이 아닌 잘못된 채점 산출물(boltz_results_g*)은 치운다
mkdir -p data/_grid_bad
mv -f data/grid_score_*_boltz_results_g*.jsonl data/_grid_bad/ 2>/dev/null || true

say "=== 분석 ==="
python3 scripts_cache/analyse_grid.py >> "$L" 2>&1
say "분석 산출 $(stat -c %s data/grid_analysis.json 2>/dev/null || echo 0) 바이트"
say "=== REFIX DONE ==="

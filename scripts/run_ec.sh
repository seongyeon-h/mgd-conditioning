#!/usr/bin/env bash
# EXP-23 (E-C) · 접촉 채널의 공급자 요건 — 개수 / 정밀도 / 배치
# 모든 팔은 E-B 최고 설정(포켓 동반 + force + --use_potentials)을 쓴다.
set -u
# 저장소 루트를 스크립트 위치에서 계산한다 — 어디서 실행해도 상대경로가 맞는다.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# 백본 위치는 환경변수로 바꿀 수 있다 (기본값은 저장소 안의 checkpoints/).
BOLTZ_CKPT="${BOLTZ_CKPT:-checkpoints/boltz2_conf.ckpt}"
BOLTZ_CACHE="${BOLTZ_CACHE:-checkpoints}"
# 프로젝트 환경 스크립트가 있으면 읽는다 (없어도 진행).
[ -f env.sh ] && source env.sh
LOG=logs/ec.log; mkdir -p logs
say() { echo "[$(date +%m-%d_%H:%M)] [ec] $*" | tee -a $LOG; }
for i in $(seq 1 1200); do
  n=$(( $(ps -eo cmd | grep -c "[r]un_arm.sh") + $(ps -eo cmd | grep -c "[b]oltz predict") ))
  [ "$n" -eq 0 ] && break; sleep 30
done
say "시작."
flatten() {
  local tag=$1 dest=$2; mkdir -p "$dest"
  find "data/${tag}_out" -name "*__*_model_*.cif" | while read -r f; do
    b=$(basename "$f"); arm=${b%%__*}; rest=${b#*__}
    cid=${rest%%_model_*}; n=${rest##*_model_}; n=${n%.cif}
    d="$dest/$arm/$cid"; mkdir -p "$d"; cp "$f" "$d/${cid}_model_${n}.cif"
    cj="$(dirname "$f")/confidence_${b%.cif}.json"; [ -f "$cj" ] && cp "$cj" "$d/confidence_${cid}_model_${n}.json"
  done
}
ARMS="c3 c6 c10 c20 d6 s10 s20 s40 self"
for sd in 17; do
  dirs=""; for a in $ARMS; do dirs="$dirs data/ec/$a"; done
  say "--- 시드 $sd · $ARMS ---"
  EXTRA_ARGS="--use_potentials" bash scripts/run_arm.sh ec_s$sd $sd $dirs
  say "예측 $(find data/ec_s${sd}_out -name "*_model_0.cif" 2>/dev/null | wc -l)"
  flatten ec_s$sd data/ec_flat/s$sd
  for a in $ARMS; do
    [ -d "data/ec_flat/s$sd/$a" ] || continue
    python3 src/conditioning/score_pilot.py --preds "data/ec_flat/s$sd/$a" \
      --jsonl data/boltz_cache_input/cache_list.jsonl --out "data/ec_score_s${sd}_${a}.jsonl" >> $LOG 2>&1
    say "채점 s$sd $a -> $(wc -l < data/ec_score_s${sd}_${a}.jsonl) 행"
  done
done
say "=== E-C 시드 17 완료 ==="

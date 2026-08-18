#!/usr/bin/env bash
# EXP-22 (E-B) 5단계 · 최고 팔(b8, b9)을 시드 7, 8 로 재현한다.
# 대조군 b0p 도 같이 돌려 시드마다 대조가 성립하는지 본다.
set -u
# 저장소 루트를 스크립트 위치에서 계산한다 — 어디서 실행해도 상대경로가 맞는다.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# 백본 위치는 환경변수로 바꿀 수 있다 (기본값은 저장소 안의 checkpoints/).
BOLTZ_CKPT="${BOLTZ_CKPT:-checkpoints/boltz2_conf.ckpt}"
BOLTZ_CACHE="${BOLTZ_CACHE:-checkpoints}"
# 프로젝트 환경 스크립트가 있으면 읽는다 (없어도 진행).
[ -f env.sh ] && source env.sh
LOG=logs/frc5.log; mkdir -p logs
say() { echo "[$(date +%m-%d_%H:%M)] [frc5] $*" | tee -a $LOG; }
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
for sd in 7 8; do
  say "--- 시드 $sd · b0p b8 b9 ---"
  EXTRA_ARGS="--use_potentials" bash scripts/run_arm.sh frc5_s$sd $sd data/frc/b0p data/frc/b8 data/frc/b9
  say "예측 $(find data/frc5_s${sd}_out -name "*_model_0.cif" 2>/dev/null | wc -l)"
  flatten frc5_s$sd data/frc_flat/s$sd
  for a in b0p b8 b9; do
    [ -d "data/frc_flat/s$sd/$a" ] || continue
    python3 src/conditioning/score_pilot.py --preds "data/frc_flat/s$sd/$a" \
      --jsonl data/boltz_cache_input/cache_list.jsonl --out "data/frc_score_s${sd}_${a}.jsonl" >> $LOG 2>&1
    say "채점 s$sd $a -> $(wc -l < data/frc_score_s${sd}_${a}.jsonl) 행"
  done
done
say "=== E-B 5단계 완료 ==="

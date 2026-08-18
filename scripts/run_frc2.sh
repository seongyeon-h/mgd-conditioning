#!/usr/bin/env bash
# EXP-22 (E-B) 2단계 · 강제를 세 방향으로 올린다 — 실행 체인
#
# 1단계 결과: force 는 도달하나(퍼텐셜 750회 호출 · 원자쌍 212 · union 3 · 임계 6 A)
#             쌍 거리 18.4 -> 17.1 A 로 거의 안 밀린다. 접힘/충돌 무변화이므로 충돌 폭발이
#             아니라 **힘 부족**이다.
#
# 팔
#   b3  3쌍 · force · 8 A        거리 완화 (자문 권고)
#   b6  20쌍 · force · 6 A       개수 증가
#   b5  3쌍 · force · 6 A + --use_potentials   스티어링 강화(입자 3 + 에너지 재샘플링)
#       b5 는 b1 과 같은 yaml 을 쓰고 실행 플래그만 다르다.
#
# b5 는 입자 3개라 3배 비싸므로 마지막에 따로 돌린다.
#
# 사용법:  nohup bash scripts/run_frc2.sh > logs/frc2_stdout.log 2>&1 &
set -u
# 저장소 루트를 스크립트 위치에서 계산한다 — 어디서 실행해도 상대경로가 맞는다.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# 백본 위치는 환경변수로 바꿀 수 있다 (기본값은 저장소 안의 checkpoints/).
BOLTZ_CKPT="${BOLTZ_CKPT:-checkpoints/boltz2_conf.ckpt}"
BOLTZ_CACHE="${BOLTZ_CACHE:-checkpoints}"
# 프로젝트 환경 스크립트가 있으면 읽는다 (없어도 진행).
[ -f env.sh ] && source env.sh
mkdir -p logs
LOG=logs/frc2.log
say() { echo "[$(date +%m-%d_%H:%M)] [frc2] $*" | tee -a $LOG; }

for i in $(seq 1 1200); do
  n=$(( $(ps -eo cmd | grep -c '[r]un_arm.sh') + $(ps -eo cmd | grep -c '[b]oltz predict') ))
  [ "$n" -eq 0 ] && break
  sleep 30
done
say "시작."

flatten() {
  local tag=$1 dest=$2
  rm -rf "$dest"; mkdir -p "$dest"
  find "data/${tag}_out" -name "*__*_model_*.cif" | while read -r f; do
    local b arm rest cid n d
    b=$(basename "$f"); arm=${b%%__*}; rest=${b#*__}
    cid=${rest%%_model_*}; n=${rest##*_model_}; n=${n%.cif}
    d="$dest/$arm/$cid"; mkdir -p "$d"
    cp "$f" "$d/${cid}_model_${n}.cif"
    local cj="$(dirname "$f")/confidence_${b%.cif}.json"
    [ -f "$cj" ] && cp "$cj" "$d/confidence_${cid}_model_${n}.json"
  done
}

score_arm() {  # score_arm <flatdir> <arm> <outname>
  python3 src/conditioning/score_pilot.py --preds "$1/$2" \
    --jsonl data/boltz_cache_input/cache_list.jsonl \
    --out "data/frc_score_$3.jsonl" >> $LOG 2>&1
  say "채점 $3 -> $(wc -l < data/frc_score_$3.jsonl) 행"
}

# --- 거리 완화 + 개수 증가 (같은 실행에 묶는다) ---
say "--- 시드 17 · b3(8A) + b6(20쌍) ---"
bash scripts/run_arm.sh frc2_s17 17 data/frc/b3 data/frc/b6
say "예측 $(find data/frc2_s17_out -name '*_model_0.cif' 2>/dev/null | wc -l)"
flatten frc2_s17 data/frc_flat/s17
score_arm data/frc_flat/s17 b3 s17_b3
score_arm data/frc_flat/s17 b6 s17_b6

# --- 스티어링 강화: 같은 yaml(b1)에 --use_potentials ---
say "--- 시드 17 · b5 (b1 yaml + --use_potentials, 입자 3개) ---"
rm -rf data/frc/b5; cp -r data/frc/b1 data/frc/b5
EXTRA_ARGS="--use_potentials" bash scripts/run_arm.sh frc2b_s17 17 data/frc/b5
say "예측 $(find data/frc2b_s17_out -name '*_model_0.cif' 2>/dev/null | wc -l)"
flatten frc2b_s17 data/frc_flat/s17b5
mkdir -p data/frc_flat/s17
cp -r data/frc_flat/s17b5/b5 data/frc_flat/s17/ 2>/dev/null || true
score_arm data/frc_flat/s17 b5 s17_b5

say "=== 2단계 판정 ==="
python3 src/conditioning/check_force_effect.py --seed 17 --arms b1,b3,b6,b5 \
  --out data/frc_verdict2_s17.json 2>&1 | tee -a $LOG
say "=== E-B 2단계 완료 ==="

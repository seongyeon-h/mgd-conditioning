#!/usr/bin/env bash
# EXP-22 (E-B) · 무시되는 접촉 채널을 퍼텐셜로 강제한다 — 실행 체인
#
# 대상: 포켓 오라클로도 안 살아난 26개. 접촉 충족률 0.00 인 17개가 표적이고, 이미 물리는
#       9개는 강제가 해를 끼치지 않는지 보는 내부 대조군이다.
#
# 팔  b1 접촉+force(6 A) · b2 포켓+접촉(force 없음) · b4 포켓+접촉+force
#     b3 접촉+force(8 A)  — 게이트가 CLASH 를 내면 그때만 실행 (자문 권고)
#
# 게이트 (사전등록)
#   WORKS        충족 오르고 DockQ 0.15 초과 -> 시드 7,8 로 확장
#   CLASH        충족 오르는데 충돌/접힘 손상 -> b3(8 A) 실행 후 재판정
#   INSUFFICIENT 충족 오르고 손상 없는데 DockQ 바닥 -> 정보 부족. 확인용으로 시드 7,8
#   NOREACH      충족 그대로 -> 퍼텐셜이 안 닿는다. 멈추고 코드로.
#
# 사용법:  nohup bash scripts/run_frc.sh > logs/frc_chain_stdout.log 2>&1 &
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
LOG=logs/frc_chain.log
say() { echo "[$(date +%m-%d_%H:%M)] [frc] $*" | tee -a $LOG; }

for i in $(seq 1 1200); do
  n=$(( $(ps -eo cmd | grep -c '[r]un_cof.sh') + $(ps -eo cmd | grep -c '[r]un_arm.sh') + $(ps -eo cmd | grep -c '[b]oltz predict') ))
  [ "$n" -eq 0 ] && break
  [ $((i % 20)) -eq 0 ] && say "대기중 (선행 작업 $n)"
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

run_seed() {   # run_seed <seed> <arm...>
  local sd=$1; shift
  local dirs=""; for a in "$@"; do dirs="$dirs data/frc/$a"; done
  say "--- 시드 $sd · 팔 $* ---"
  bash scripts/run_arm.sh "frc_s${sd}" "$sd" $dirs
  say "시드 $sd 예측 $(find "data/frc_s${sd}_out" -name '*_model_0.cif' 2>/dev/null | wc -l)"
  flatten "frc_s${sd}" "data/frc_flat/s${sd}"
  for a in "$@"; do
    [ -d "data/frc_flat/s${sd}/$a" ] || continue
    python3 src/conditioning/score_pilot.py --preds "data/frc_flat/s${sd}/$a" \
      --jsonl data/boltz_cache_input/cache_list.jsonl \
      --out "data/frc_score_s${sd}_${a}.jsonl" >> $LOG 2>&1
    say "채점 s$sd $a -> $(wc -l < data/frc_score_s${sd}_${a}.jsonl) 행"
  done
}

run_seed 17 b1 b2 b4
say "=== 게이트 판정 ==="
python3 src/conditioning/check_force_effect.py --seed 17 --arms b1,b2,b4 \
  --out data/frc_verdict_s17.json 2>&1 | tee -a $LOG
V=$(python3 -c "import json;print(json.load(open('data/frc_verdict_s17.json'))['verdict'])" 2>/dev/null || echo NOREACH)
say "VERDICT=$V"

if [ "$V" = "NOREACH" ]; then
  say "퍼텐셜이 닿지 않는다 — 멈춘다. 코드 확인 필요."
  exit 0
fi

if [ "$V" = "CLASH" ]; then
  say "충돌 의심 — 완화판 b3(8 A) 를 시드 17 로 실행한다."
  run_seed 17b b3
  # 완화판은 별도 태그로 돌렸으므로 판정에 쓰도록 자리를 맞춘다
  mkdir -p data/frc_flat/s17
  cp -r data/frc_flat/s17b/b3 data/frc_flat/s17/ 2>/dev/null || true
  cp data/frc_score_s17b_b3.jsonl data/frc_score_s17_b3.jsonl 2>/dev/null || true
  python3 src/conditioning/check_force_effect.py --seed 17 --arms b1,b2,b4,b3 \
    --out data/frc_verdict_s17_relaxed.json 2>&1 | tee -a $LOG
  ARMS="b1 b2 b4 b3"
else
  ARMS="b1 b2 b4"
fi

run_seed 7 $ARMS
run_seed 8 $ARMS
say "=== E-B 전체 완료 ==="

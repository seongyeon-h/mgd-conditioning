#!/usr/bin/env bash
# EXP-21 (E-A) · 빠진 보조인자를 되돌려 놓는다 — 실행 체인
#
# 대상: MGBench-88 에서 정답 포켓(양쪽)으로도 살아나지 않은 26개 중, KRAS-CypA
#       분자접착제 15개. 전부 입력에 접착제 하나뿐이고 등재에는 GNP/GDP + Mg 가 있다.
#
# 팔
#   a1   ctl         + 등재 보조인자      (오라클 · 조성만 고침)
#   a2   pocket_both + 등재 보조인자      (오라클 · 조성 + 포켓 제약)
#   a1g  ctl         + 규칙 예측 보조인자 (GT-free · P-loop 정규식 -> GNP+Mg)
#
# 게이트 (사용자 자문 권고 반영)
#   시드 17 을 먼저 돌리고 **뉴클레오타이드가 P-loop 에 앉았는지** 확인한다. 안착률이
#   0.6 미만이면 조성을 고친 것이 아니므로 남은 시드를 태우지 않고 멈춘다. 그 경우
#   `pocket: 뉴클레오타이드 -> P-loop` 제약을 덧댄 팔이 따로 필요하다.
#
# 사용법:  nohup bash scripts/run_cof.sh > logs/cof_chain.log 2>&1 &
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
LOG=logs/cof_chain.log
say() { echo "[$(date +%m-%d_%H:%M)] [cof] $*" | tee -a $LOG; }

ARMS="data/cof/a1 data/cof/a2 data/cof/a1g"

# 앞선 작업(run_locp.sh 체인)이 끝날 때까지 기다린다. run_arm.sh 자체도 boltz 를
# 기다리지만, 체인 스크립트가 다음 팔을 띄우는 순간의 공백에 끼어들면 GPU 를 뺏는다.
for i in $(seq 1 1200); do
  n1=$(ps -eo cmd | grep -c '[r]un_locp.sh')
  n2=$(ps -eo cmd | grep -c '[r]un_arm.sh')
  n3=$(ps -eo cmd | grep -c '[b]oltz predict')
  [ "$n1" -eq 0 ] && [ "$n2" -eq 0 ] && [ "$n3" -eq 0 ] && break
  [ $((i % 20)) -eq 0 ] && say "대기중 (locp=$n1 arm=$n2 boltz=$n3)"
  sleep 30
done
say "앞선 작업 종료 확인. 시작."

flatten() {   # flatten <tag> <dest>
  local tag=$1 dest=$2
  rm -rf "$dest"; mkdir -p "$dest"
  find "data/${tag}_out" -name "*__*_model_*.cif" | while read -r f; do
    local b arm rest cid n d
    b=$(basename "$f")
    arm=${b%%__*}; rest=${b#*__}
    cid=${rest%%_model_*}; n=${rest##*_model_}; n=${n%.cif}
    d="$dest/$arm/$cid"; mkdir -p "$d"
    cp "$f" "$d/${cid}_model_${n}.cif"
    local cj="$(dirname "$f")/confidence_${b%.cif}.json"
    [ -f "$cj" ] && cp "$cj" "$d/confidence_${cid}_model_${n}.json"
  done
}

score_all() {  # score_all <flatdir> <seed>
  local fd=$1 sd=$2
  for arm in a1 a2 a1g; do
    [ -d "$fd/$arm" ] || continue
    python3 src/conditioning/score_pilot.py \
      --preds "$fd/$arm" \
      --jsonl data/boltz_cache_input/cache_list.jsonl \
      --out "data/cof_score_s${sd}_${arm}.jsonl" >> $LOG 2>&1
    say "채점 s$sd $arm -> $(wc -l < data/cof_score_s${sd}_${arm}.jsonl) 행"
  done
}

run_seed() {   # run_seed <seed>
  local sd=$1
  say "--- 시드 $sd 시작 ---"
  bash scripts/run_arm.sh "cof_s${sd}" "$sd" $ARMS
  local n; n=$(find "data/cof_s${sd}_out" -name '*_model_0.cif' 2>/dev/null | wc -l)
  say "시드 $sd 예측 $n/45"
  flatten "cof_s${sd}" "data/cof_flat/s${sd}"
  score_all "data/cof_flat/s${sd}" "$sd"
}

run_seed 17

say "=== 사전점검: 뉴클레오타이드 안착 ==="
python3 src/conditioning/check_cofactor_placement.py \
  --pred data/cof_flat/s17 --arm a1 --out data/cof_place_s17.json 2>&1 | tee -a $LOG
GATE=$(python3 -c "import json;print('PASS' if json.load(open('data/cof_place_s17.json'))['rate']>=0.6 else 'FAIL')" 2>/dev/null || echo FAIL)
say "GATE=$GATE"

if [ "$GATE" != "PASS" ]; then
  say "게이트 실패 — 남은 시드를 태우지 않고 멈춘다. 제약 덧댄 팔이 필요하다."
  exit 0
fi

run_seed 7
run_seed 8
say "=== E-A 전체 완료 ==="

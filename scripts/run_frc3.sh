#!/usr/bin/env bash
# EXP-22 (E-B) 3단계 · 살아난 팔을 시드로 재현하고 두 채널을 합친다
#
#   b7  포켓 + 강제 접촉 20쌍  (시드 17, 7, 8)
#   b6  강제 접촉 20쌍          (시드 7, 8 — 17 은 이미 있음)
#
# 왜: 2단계에서 b6 가 PPI 1 -> 7/22 을 냈지만 리간드는 14.7 A 로 그대로였고, 포켓 제약은
#     리간드를 10.8 A 로 당기지만 계면을 못 만들었다. 두 채널이 다른 자유도를 담당하므로
#     합친 팔이 필요하고, 7/22 이 시드 잡음이 아님을 확인해야 한다.
#
# 🔴 flatten 은 대상 디렉터리를 지우지 않는다. 2단계에서 rm -rf 로 1단계 결과를 날렸다.
#
# 사용법:  nohup bash scripts/run_frc3.sh > logs/frc3_stdout.log 2>&1 &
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
LOG=logs/frc3.log
say() { echo "[$(date +%m-%d_%H:%M)] [frc3] $*" | tee -a $LOG; }

for i in $(seq 1 1200); do
  n=$(( $(ps -eo cmd | grep -c '[r]un_frc2.sh') + $(ps -eo cmd | grep -c '[r]un_arm.sh') + $(ps -eo cmd | grep -c '[b]oltz predict') ))
  [ "$n" -eq 0 ] && break
  sleep 30
done
say "시작."

flatten() {          # 지우지 않고 덧쓴다
  local tag=$1 dest=$2
  mkdir -p "$dest"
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

go() {               # go <tag> <seed> <arm...>
  local tag=$1 sd=$2; shift 2
  local dirs=""; for a in "$@"; do dirs="$dirs data/frc/$a"; done
  say "--- $tag 시드 $sd · 팔 $* ---"
  bash scripts/run_arm.sh "$tag" "$sd" $dirs
  say "예측 $(find data/${tag}_out -name '*_model_0.cif' 2>/dev/null | wc -l)"
  flatten "$tag" "data/frc_flat/s${sd}"
  for a in "$@"; do
    [ -d "data/frc_flat/s${sd}/$a" ] || continue
    python3 src/conditioning/score_pilot.py --preds "data/frc_flat/s${sd}/$a" \
      --jsonl data/boltz_cache_input/cache_list.jsonl \
      --out "data/frc_score_s${sd}_${a}.jsonl" >> $LOG 2>&1
    say "채점 s${sd} $a -> $(wc -l < data/frc_score_s${sd}_${a}.jsonl) 행"
  done
}

go frc3_s17 17 b7
go frc3_s7   7 b6 b7
go frc3_s8   8 b6 b7

say "=== 최종 판정 ==="
python3 src/conditioning/check_force_effect.py --seed 17 --arms b1,b3,b6,b7 2>&1 | tee -a $LOG
say "=== E-B 전체 완료 ==="

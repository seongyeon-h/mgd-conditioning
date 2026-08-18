#!/usr/bin/env bash
# EXP-22 (E-B) 4단계 · 두 지렛대를 합치고, 무엇보다 **대조군**을 놓는다
#
# 2단계에서 서로 다른 두 지렛대가 각각 통했다.
#   b6  강제 접촉 20쌍          소수가 움직이되 문턱을 넘는다   PPI 1 -> 7/22
#   b5  3쌍 + --use_potentials  전부가 움직이되 문턱 아래       DockQ 중앙 0.038 -> 0.202
#
# 🔴 대조군이 없으면 b5 의 이득을 접촉 채널의 공으로 돌릴 수 없다. `--use_potentials` 는
#    fk_steering(입자 3 + 재샘플링)과 physical_guidance(PoseBusters 류 물리 퍼텐셜)를
#    **함께** 켜므로, 제약이 전혀 없어도 구조가 좋아질 수 있다. 그래서 b0p 를 놓는다.
#
# 팔 (전부 시드 17)
#   b0p  제약 없음 + --use_potentials     ← 대조군. 스티어링 자체의 효과
#   b8   20쌍 강제  + --use_potentials     두 지렛대 결합
#   b9   포켓+20쌍 강제 + --use_potentials 세 채널 전부
#
# 사용법:  nohup setsid bash scripts/run_frc4.sh > logs/frc4_stdout.log 2>&1 &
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
LOG=logs/frc4.log
say() { echo "[$(date +%m-%d_%H:%M)] [frc4] $*" | tee -a $LOG; }

for i in $(seq 1 1200); do
  n=$(( $(ps -eo cmd | grep -c '[r]un_frc3.sh') + $(ps -eo cmd | grep -c '[r]un_arm.sh') + $(ps -eo cmd | grep -c '[b]oltz predict') ))
  [ "$n" -eq 0 ] && break
  sleep 30
done
say "시작."

# 대조군과 결합 팔의 yaml 을 만든다 (제약 내용은 기존 팔 그대로, 실행 플래그만 다르다)
rm -rf data/frc/b0p data/frc/b8 data/frc/b9
mkdir -p data/frc/b0p
for f in data/frc/b6/*.yaml; do cp "data/oracle/ctl/$(basename "$f")" data/frc/b0p/ 2>/dev/null || true; done
cp -r data/frc/b6 data/frc/b8
cp -r data/frc/b7 data/frc/b9
say "yaml: b0p $(ls data/frc/b0p | wc -l) · b8 $(ls data/frc/b8 | wc -l) · b9 $(ls data/frc/b9 | wc -l)"

flatten() {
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

say "--- 시드 17 · b0p + b8 + b9 (--use_potentials) ---"
EXTRA_ARGS="--use_potentials" bash scripts/run_arm.sh frc4_s17 17 \
  data/frc/b0p data/frc/b8 data/frc/b9
say "예측 $(find data/frc4_s17_out -name '*_model_0.cif' 2>/dev/null | wc -l)"
flatten frc4_s17 data/frc_flat/s17
for a in b0p b8 b9; do
  [ -d "data/frc_flat/s17/$a" ] || continue
  python3 src/conditioning/score_pilot.py --preds "data/frc_flat/s17/$a" \
    --jsonl data/boltz_cache_input/cache_list.jsonl \
    --out "data/frc_score_s17_${a}.jsonl" >> $LOG 2>&1
  say "채점 s17 $a -> $(wc -l < data/frc_score_s17_${a}.jsonl) 행"
done
say "=== E-B 4단계 완료 ==="

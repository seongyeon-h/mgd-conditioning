#!/usr/bin/env bash
# EXP-20 · 영역 주장은 계열 하나를 넘어 일반화되는가
#
# 왜 이 실험이 필요한가
#   논문에서 가장 인용될 주장---"제약이 전달하는 것은 잔기 집합이 아니라 영역이며,
#   참 잔기가 하나도 없어도 17/20"---은 지금 **계열 하나(8BU*) · 씨드 하나**에 얹혀
#   있다. 공급자 표는 EXP-19 로 씨드 3개를 확보했지만 그 위의 개념적 주장은 아직이다.
#
# 대상
#   컷오프(2023-06) 이후 공개되어 Boltz-2 가 **본 적 없는** MGD 코어에서, 아래 조건을
#   모두 만족하는 77 복합체 / 53 PDB:
#     2단백질 + 1리간드 · 가교(양쪽 모두 리간드 접촉) · 약한 쪽 GT 포켓 >= 3잔기 ·
#     8~20 A 껍질에 비접촉 잔기 >= 9개(noise9 를 원 정의 그대로 만들 수 있어야 함)
#   🔴 학습이 전혀 개입하지 않으므로 이 집합에 대한 누수 질문은 성립하지 않는다.
#
# 🔴 이전 세션 코드와 다른 점 — 반드시 유지할 것
#   `build_bracket.py` 는 **체인 A 를 약한 쪽으로 하드코딩**한다. 8BU* 에서는 우연히
#   맞았지만, 이 집합에서는 77개 중 **31개가 체인 B 가 약한 쪽**이다. 프로젝트의 정본
#   정의(`build_weakside_dataset.py:207`)인 `weak = 리간드 접촉이 적은 사슬` 을 복합체마다
#   다시 판정한다.
#
# 사용법
#   bash run_e20.sh floor          # 1단계: 무제약 바닥 (77 예측)
#   bash run_e20.sh arms <seed>    # 2단계: 실패군에 팔 투입
set -u
MODE="${1:?사용법: run_e20.sh floor|arms [seed]}"
SEED="${2:-17}"
# 저장소 루트를 스크립트 위치에서 계산한다 — 어디서 실행해도 상대경로가 맞는다.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# 백본 위치는 환경변수로 바꿀 수 있다 (기본값은 저장소 안의 checkpoints/).
BOLTZ_CKPT="${BOLTZ_CKPT:-checkpoints/boltz2_conf.ckpt}"
BOLTZ_CACHE="${BOLTZ_CACHE:-checkpoints}"
# 프로젝트 환경 스크립트가 있으면 읽는다 (없어도 진행).
[ -f env.sh ] && source env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SAMPLES=2
LOG=logs/exp20_${MODE}_s${SEED}.log
mkdir -p logs
say() { echo "[$(date +%m-%d_%H:%M)] [e20 $MODE s$SEED] $*" >> $LOG; }

# 팀원 점유 GPU 자동 회피
# 🔴 2026-08-14 수정 — "cmdline 이 우리 프로젝트 경로면 우리 것"이라는 이전 판정은
# 같은 계정으로 도는 팀원 작업을 우리 것으로
# 오판했다. 우리 파이프라인 프로세스만 우리 것으로 센다.
OURS='boltz predict|cache_trunk\.py'
free_gpus() {
  local out=""
  for i in 0 1 2 3; do
    local foreign=0
    for p in $(nvidia-smi -i "$i" --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
      p=${p//[!0-9]/}
      [ -z "$p" ] && continue
      if ! tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -qE "$OURS"; then
        foreign=1
      fi
    done
    [ "$foreign" -eq 0 ] && out="$out $i"
  done
  echo "$out"
}

case "$MODE" in
  floor) SRC_DIRS="data/yaml_mgdcore_off"; PREFIX="ctl"; WORK=data/e20_floor_sh; OUT=data/e20_floor_out ;;
  arms)  SRC_DIRS="data/e20/gt_weak data/e20/k1 data/e20/k2 data/e20/noise9 data/e20/far9"
         PREFIX=""; WORK=data/e20_arms_s${SEED}_sh; OUT=data/e20_arms_s${SEED}_out ;;
  *) echo "알 수 없는 모드: $MODE"; exit 1 ;;
esac

for i in $(seq 1 720); do
  [ "$(ps -eo cmd | grep -c '[b]oltz predict')" -eq 0 ] && break
  sleep 30
done

GPUS=$(free_gpus); NG=$(echo $GPUS | wc -w)
say "=== 시작 · GPU [$GPUS] ($NG장) ==="
[ "$NG" -eq 0 ] && { say "ABORT: 팀원이 전부 점유"; exit 1; }

rm -rf $WORK $OUT; mkdir -p $WORK
i=0
for d in $SRC_DIRS; do
  [ -d "$d" ] || { say "경고: $d 없음"; continue; }
  arm=$([ -n "$PREFIX" ] && echo "$PREFIX" || basename "$d")
  for f in "$d"/*.yaml; do
    [ -f "$f" ] || continue
    c=$(basename "$f" .yaml)
    g=$(echo $GPUS | cut -d' ' -f$(( i % NG + 1 )))
    mkdir -p "$WORK/g$g"
    cp "$f" "$WORK/g$g/${arm}__${c}.yaml"
    i=$((i+1))
  done
done
say "$i yaml 을 $NG 장에 분배"
[ "$i" -eq 0 ] && { say "ABORT: yaml 0개"; exit 1; }

for g in $GPUS; do
  [ -d "$WORK/g$g" ] || continue
  CUDA_VISIBLE_DEVICES=$g nohup boltz predict "$WORK/g$g" \
    --out_dir "$OUT/g$g" \
    --checkpoint "$BOLTZ_CKPT" \
    --cache "$BOLTZ_CACHE" --no_kernels \
    --recycling_steps 3 --sampling_steps 200 --diffusion_samples $SAMPLES \
    --seed $SEED --output_format mmcif --num_workers 2 --override \
    > "logs/e20_${MODE}_s${SEED}_g$g.log" 2>&1 &
  say "gpu$g 시작 ($(ls "$WORK/g$g" | wc -l) yaml)"
done
wait
say "DONE $(find $OUT -name '*_model_0.cif' | wc -l)/$i cif"

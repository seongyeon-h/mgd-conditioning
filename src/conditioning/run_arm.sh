#!/usr/bin/env bash
# 범용 팔 실행기 — 여러 후속 실험이 같은 조건을 공유하므로 한 곳에 모은다.
#
#   bash run_arm.sh <tag> <seed> <yaml_dir> [yaml_dir ...]
#
# 각 yaml_dir 의 basename 이 팔 이름이 되고, 예측은 data/<tag>_out/g<N>/... 에 쌓인다.
# 조건은 프로젝트 규약 고정: 템플릿 OFF · 200 스텝 · recycling 3 · 2 샘플 ·
# --seed 명시 · protein_iptm 선택은 채점 단계에서.
#
# 팀원이 점유한 GPU 는 자동으로 뺀다. 앞선 boltz 작업이 있으면 끝날 때까지 기다린다.
set -u
TAG="${1:?사용법: run_arm.sh <tag> <seed> <yaml_dir>...}"
SEED="${2:?seed 필요}"
shift 2
SRC_DIRS="$@"
[ -z "$SRC_DIRS" ] && { echo "yaml_dir 이 없다"; exit 1; }

source /data/aiffel/mgd/env.sh
cd /data/aiffel/run
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORK=data/${TAG}_sh
OUT=data/${TAG}_out
LOG=logs/${TAG}.log
SAMPLES=${SAMPLES:-2}
# 2026-08-24 21:17 사고: 로컬의 낡은 사본을 서버로 올려 이 파일을 덮어썼고
#   EXTRA_ARGS(--use_potentials 전달) 지원이 사라졌다. 아래 ${EXTRA_ARGS:-} 가 복원분.
#   교훈: 서버 스크립트를 올릴 때는 먼저 서버 것을 받아 비교한다.
mkdir -p logs
say() { echo "[$(date +%m-%d_%H:%M)] [$TAG s$SEED] $*" >> $LOG; }

# 🔴 2026-08-14 두 번 고쳤다. 경위를 남긴다.
#   (1) 원래 판정은 "cmdline 에 /data/aiffel 이 있으면 우리 것"이었다. 다른 팀
#       (/data/ab_design)만 상정한 규칙이라, 같은 aiffel 계정으로 도는 팀원의 MD
#       작업(/data/aiffel/md/scripts/run_md.py)을 우리 것으로 오판했다.
#   (2) 그렇다고 "외부 프로세스가 하나라도 있으면 회피"로 바꾸면, 카드당 460 MiB 밖에
#       안 쓰는 MD 때문에 80 GB 카드를 통째로 포기하게 된다.
#   ⇒ 소유자가 아니라 **잔여 VRAM** 으로 판정한다. 우리 작업이 실제로 필요한 만큼
#     (boltz predict 약 23 GB, cache_trunk 약 35 GB) 남아 있는 카드만 쓴다.
FREE_MIN_MIB=${FREE_MIN_MIB:-45000}
free_gpus() {
  local out=""
  while IFS=, read -r idx freemem; do
    idx=${idx//[!0-9]/}; freemem=${freemem//[!0-9]/}
    [ -z "$idx" ] && continue
    [ "${freemem:-0}" -ge "$FREE_MIN_MIB" ] && out="$out $idx"
  done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits)
  echo "$out"
}

for i in $(seq 1 960); do
  [ "$(ps -eo cmd | grep -c '[b]oltz predict')" -eq 0 ] && break
  sleep 30
done

GPUS=$(free_gpus); NG=$(echo $GPUS | wc -w)
say "=== 시작 · GPU [$GPUS] ($NG장) · 소스: $SRC_DIRS ==="
[ "$NG" -eq 0 ] && { say "ABORT: 팀원이 전부 점유"; exit 1; }

rm -rf $WORK $OUT; mkdir -p $WORK
i=0
for d in $SRC_DIRS; do
  [ -d "$d" ] || { say "경고: $d 없음"; continue; }
  arm=$(basename "$d")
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
    --checkpoint /data/aiffel/mgd/boltz_cache/boltz2_conf.ckpt \
    --cache /data/aiffel/mgd/boltz_cache --no_kernels \
    --recycling_steps 3 --sampling_steps 200 --diffusion_samples $SAMPLES \
    --seed $SEED --output_format mmcif --num_workers 2 --override \
    ${EXTRA_ARGS:-} \
    > "logs/${TAG}_g$g.log" 2>&1 &
  say "gpu$g 시작 ($(ls "$WORK/g$g" | wc -l) yaml)"
done
wait
say "DONE $(find $OUT -name '*_model_0.cif' | wc -l)/$i cif"

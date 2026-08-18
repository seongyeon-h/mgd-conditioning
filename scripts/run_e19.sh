#!/bin/bash
# EXP-19 · 씨드 복제 — draft2 §8 헤드라인 표를 씨드 3개로 다시 세운다
#
# 왜 이 실험이 필요한가
#   draft2 §9(EXP-17)가 "구조 수준 비율은 씨드 ≥3개로 보고할 것"을 규약으로 세웠는데,
#   같은 논문의 §8 표 전체가 `--seed 17` 단일 씨드다. 논문이 자기 규약을 자기 헤드라인에
#   적용하지 않았다. 새 과학이 아니라 논문 내적 정합성의 문제다.
#
# 설계
#   팔 6종. 씨드 17은 기존 출력을 재채점해 이미 확보(검증 통과, 아래 참조).
#   이 스크립트는 씨드 하나를 인자로 받아 그 씨드의 전 팔을 돌린다.
#     retr_top3  retr_flat  pred_top3  pred_top9  loc9   (각 22 복합체)
#     gtA_predB  = 천장(정답 약한 쪽)                      (20 복합체 — 8VL9/8VLB 없음)
#   조건은 §8과 완전히 동일: 템플릿 OFF · 200 스텝 · recycling 3 · 2 샘플 ·
#   protein_iptm 선택 · 강한 쪽 = 동결 head 자신의 예측.
#   yaml 은 원 실험의 것을 그대로 재사용한다 (재생성하지 않는다 — 재생성은
#   제약 구성 코드의 버전 차이를 새 교란으로 들여온다).
#
# ⭐ 사전등록 — 씨드 7·8 의 숫자를 보기 전에 확정 (2026-08-13)
#   지표: PPI = DockQ ≥ 0.49 복합체 수 · MG = 리간드 RMSD < 2.0 Å 복합체 수.
#         둘 다 2샘플 protein_iptm 선택 후. 씨드 17 관측값을 괄호에 적어둔다.
#
#   H1 · 헤드라인 (§8.4 국소성 필터의 구제)   loc9 − pred_top9  (PPI, 씨드17 = +15)
#        PASS     3개 씨드 전부에서 마진 ≥ +10
#        PARTIAL  3개 전부 ≥ +5 이나 일부 < +10
#        FAIL     한 씨드라도 < +5  → §8.4 를 약화 서술해야 한다
#
#   H2 · 붕괴 (§8)                            pred_top3 − pred_top9 (PPI, 씨드17 = +13)
#        PASS     3개 전부 ≥ +7      FAIL  한 씨드라도 ≤ 0
#
#   H3 · 역전 (§5·§8)                         retr_flat − retr_top3
#        PPI (씨드17 = +1) → 🔴 **사전 선언: 이 마진은 잡음으로 간주하며 결과와
#             무관하게 PPI 우위 주장은 하지 않는다.**
#        MG  (씨드17 = +6) → PASS  3개 전부 ≥ +3 이고 평균 ≥ +4
#                            PARTIAL 평균 ≥ +2 이고 부호 뒤집힘 없음
#                            FAIL  평균 < +2 또는 부호 뒤집힘
#                                  → "패치를 전부 쓰라"를 "해롭지 않다"로 격하
#
#   H4 · 천장 동일성 (분모 구멍 — 이번에 새로 닫는다)
#        §8.4 표는 loc9 **20/22** 를 오라클 **20/20** 과 나란히 놓는데 오라클 팔은
#        8VL9/8VLB 를 애초에 돌린 적이 없다. 그 둘은 검색이 실패하는 바로 그 복합체다.
#        ⇒ 전 팔을 **공통 20개(8BU\*)로 제한한 표를 함께 보고**한다.
#        PASS ("오라클과 동급") 3개 씨드 전부에서 loc9(20부분집합) ≥ gtA_predB − 1
#
#   보고 규약 (프로젝트 규약): 모든 마진에 **씨드 간 폭(max−min)을 분모로 병기**한다.
#
# 🔴 이 실험이 고치지 못하는 것 — 미리 적어둔다
#   22개는 한 단백질쌍의 구축물 20개 + 2개다. 씨드 복제는 **런 간 분산**만 다루며
#   §11.1(헤드라인을 단백질 하나가 지탱한다)은 그대로 남는다. 여기서 나온 어떤 PASS도
#   "새 단백질로 일반화된다"로 읽어서는 안 된다.
#
# 검증 (이 스크립트를 돌리기 전에 이미 통과)
#   기존 씨드 17 출력을 이 파이프라인으로 재채점 → 8개 팔 전부 발표값과 일치
#   19/9 · 20/13 · 20/15 · 18/10 · 5/1 · 2/0 · 20/13 · 19/12
#   ⇒ 채점기·평탄화·선택 로직이 논문을 재현한다.
#   ⚠️ 서버에는 GT cif 가 없어 채점이 불가능했다(no native 22). 2026-08-13 에
#      data/"MG-PDB & MGBench"/cif_files/MGD (88개) 를 업로드해 해결.
#
# 사용법:  bash run_e19.sh 7
set -u
SEED="${1:?사용법: run_e19.sh <seed>}"
# 저장소 루트를 스크립트 위치에서 계산한다 — 어디서 실행해도 상대경로가 맞는다.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# 백본 위치는 환경변수로 바꿀 수 있다 (기본값은 저장소 안의 checkpoints/).
BOLTZ_CKPT="${BOLTZ_CKPT:-checkpoints/boltz2_conf.ckpt}"
BOLTZ_CACHE="${BOLTZ_CACHE:-checkpoints}"
# 프로젝트 환경 스크립트가 있으면 읽는다 (없어도 진행).
[ -f env.sh ] && source env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORK=data/e19_s${SEED}_sh
OUT=data/e19_s${SEED}_out
LOG=logs/exp19_s${SEED}.log
SAMPLES=2
mkdir -p logs
say() { echo "[$(date +%m-%d_%H:%M)] [e19 s$SEED] $*" >> $LOG; }

# 팀원 점유 GPU 자동 회피 — 우리 파이프라인 밖 프로세스가 붙은 카드는 제외
free_gpus() {
  local out=""
  for i in 0 1 2 3; do
    local foreign=0
    for p in $(nvidia-smi -i "$i" --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
      p=${p//[!0-9]/}
      [ -z "$p" ] && continue
      if ! tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -qE "boltz predict|cache_trunk.py"; then
        foreign=1
      fi
    done
    [ "$foreign" -eq 0 ] && out="$out $i"
  done
  echo "$out"
}

# 앞선 boltz 작업이 남아 있으면 기다린다 (GPU 경합 방지)
for i in $(seq 1 720); do
  [ "$(ps -eo cmd | grep -c '[b]oltz predict')" -eq 0 ] && break
  sleep 30
done

GPUS=$(free_gpus); NG=$(echo $GPUS | wc -w)
say "=== 시작 · 사용 가능 GPU [$GPUS] ($NG장) ==="
[ "$NG" -eq 0 ] && { say "ABORT: 팀원이 전부 점유"; exit 1; }

rm -rf $WORK $OUT; mkdir -p $WORK
i=0
stage() {  # stage <arm> <srcdir>
  local arm="$1" src="$2"
  for f in "$src"/*.yaml; do
    [ -f "$f" ] || continue
    local c g
    c=$(basename "$f" .yaml)
    g=$(echo $GPUS | cut -d' ' -f$(( i % NG + 1 )))
    mkdir -p "$WORK/g$g"
    cp "$f" "$WORK/g$g/${arm}__${c}.yaml"
    i=$((i+1))
  done
}

stage retr_top3 data/e18s/retr_top3
stage retr_flat data/e18s/retr_flat
stage pred_top3 data/e18s/pred_top3
stage pred_top9 data/e18p2/pred_top9
stage loc9      data/e18l/loc9
# 천장: 원 실행이 샤드(s2/s3)로 흩어져 있고 접두사가 없다 — 여기서 통일한다
for sh in data/ho_sh_gtA_predB/*/; do
  [ -d "$sh" ] && stage gtA_predB "$sh"
done

say "$i yaml 을 $NG 장에 분배 (기대 130)"
[ "$i" -ne 130 ] && say "⚠️ yaml 수가 기대와 다르다: $i (계속 진행하되 채점에서 확인할 것)"
[ "$i" -eq 0 ] && { say "ABORT: yaml 0개"; exit 1; }

for g in $GPUS; do
  [ -d "$WORK/g$g" ] || continue
  CUDA_VISIBLE_DEVICES=$g nohup boltz predict "$WORK/g$g" \
    --out_dir "$OUT/g$g" \
    --checkpoint "$BOLTZ_CKPT" \
    --cache "$BOLTZ_CACHE" --no_kernels \
    --recycling_steps 3 --sampling_steps 200 --diffusion_samples $SAMPLES \
    --seed $SEED --output_format mmcif --num_workers 2 --override \
    > "logs/e19_s${SEED}_g$g.log" 2>&1 &
  say "gpu$g 시작 ($(ls "$WORK/g$g" | wc -l) yaml)"
done
wait
say "DONE $(find $OUT -name '*_model_0.cif' | wc -l)/$i cif"

#!/usr/bin/env bash
# EXP-20 팔 실행 — 씨드 3개를 순차로.
#
# 대상: 컷오프 이후 공개된 MGD 코어 중 무제약에서 실패한 50 복합체 / 37 PDB
#       (바닥 패스 결과 77개 중 27개는 무제약으로도 성공 -> 제외)
# 팔  : gt_weak(천장) · k1 · k2 · noise9(참 0개, 8~20 A) · far9(참 0개, 25~40 A)
#       240 yaml/씨드 (far9 는 25~40 A 껍질이 없는 10개 복합체에서 생략됨)
#
# ⭐ 사전등록 — 숫자를 보기 전에 고정
#   H-A  noise9 가 gt_weak 의 50% 이상을 회복      -> 영역 주장이 계열을 넘어 일반화된다
#   H-B  far9 는 바닥(0/50)과 구분되지 않는다      -> 영역에 상한이 있다
#   H-C  k1 <= k2 <= gt_weak 의 순서가 크게 뒤집히지 않는다
#   실패 시: noise9 가 바닥 수준이면 영역 주장을 8BU* 계열 고유 현상으로 축소 서술한다.
#
# 앞선 작업(ctl22, mech)이 GPU 를 놓을 때까지 기다린 뒤 시작한다.
set -u
# 저장소 루트를 스크립트 위치에서 계산한다 — 어디서 실행해도 상대경로가 맞는다.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# 백본 위치는 환경변수로 바꿀 수 있다 (기본값은 저장소 안의 checkpoints/).
BOLTZ_CKPT="${BOLTZ_CKPT:-checkpoints/boltz2_conf.ckpt}"
BOLTZ_CACHE="${BOLTZ_CACHE:-checkpoints}"
# 프로젝트 환경 스크립트가 있으면 읽는다 (없어도 진행).
[ -f env.sh ] && source env.sh
L=logs/e20_arms_chain.log
say() { echo "[$(date +%m-%d_%H:%M)] [e20arms] $*" >> "$L"; }

for i in $(seq 1 1440); do
  nb=$(ps -eo cmd | grep -c '[b]oltz predict')
  na=$(ps -eo cmd | grep -c '[r]un_arm.sh')
  nm=$(ps -eo cmd | grep -c '[r]un_mech.sh')
  if [ "$nb" -eq 0 ] && [ "$na" -eq 0 ] && [ "$nm" -eq 0 ]; then break; fi
  sleep 30
done
say "=== 선행 작업 종료 확인, 팔 실행 시작 ==="

ARMS="data/e20/gt_weak data/e20/k1 data/e20/k2 data/e20/noise9 data/e20/far9"
for s in 17 7 8; do
  say "씨드 $s 시작"
  bash run_arm.sh "e20arm_s$s" "$s" $ARMS
  say "씨드 $s 종료: $(find "data/e20arm_s${s}_out" -name '*_model_0.cif' 2>/dev/null | wc -l) cif"
done
say "DONE 전 씨드"

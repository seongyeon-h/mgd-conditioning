#!/usr/bin/env bash
# EXP-2B · 중심 오프셋 × 집합 지름 십자 설계 실행
#
# 사전등록: docs/prereg_exp2b.md (팔 생성 후, 결과 관측 전에 고정됨)
#
# 팔 7개 × 두 층 × 씨드 3개.
#   오프셋 행 (지름 15 A 고정): o06 o12 o20 o28
#   지름   행 (오프셋 6 A 고정): d18 d28 d38
#   d08 은 기하 하한(비접촉 9개로 만들 수 있는 최소 지름 중앙값 10.6 A) 때문에
#   o06 과 같은 팔이 되어 사전에 폐기했다. 사전등록 §2 참조.
#
# 조건은 EXP-20 의 noise9/far9 와 **동일**해야 비교가 성립한다:
#   순수 포켓 제약 · max_distance 6 · 템플릿 OFF · 200 스텝 · recycling 3 · 2 샘플
#   ⇒ EXTRA_ARGS 를 주지 않는다(--use_potentials 는 접촉 채널 실험 전용).
#
# 🔴 디스크가 빠듯하다(여유 14 G). 씨드마다 채점을 끝내고 **원본 예측을 지운 뒤**
#    다음 씨드로 넘어간다. 채점 결과(jsonl)와 flat 사본은 남긴다.
# 🔴 flatten 은 지우지 않고 덮어쓴다. 예전에 `rm -rf $dest` 로 앞 단계 결과를 날린 적이 있다.
set -u
source /data/aiffel/mgd/env.sh
cd /data/aiffel/run

L=logs/grid_chain.log
mkdir -p logs
say() { echo "[$(date +%m-%d_%H:%M)] [grid] $*" >> "$L"; }

CELLS="o06 o12 o20 o28 d18 d28 d38"
COHORTS="mgd50 bu20"

# 선행 GPU 작업이 끝날 때까지 기다린다 (팀원 작업 방해 금지)
for i in $(seq 1 2880); do
  nb=$(ps -eo cmd | grep -c '[b]oltz predict')
  na=$(ps -eo cmd | grep -c '[r]un_arm.sh')
  if [ "$nb" -eq 0 ] && [ "$na" -eq 0 ]; then break; fi
  sleep 30
done
say "=== 선행 작업 없음 확인. 시작 ==="

flatten() {   # <tag> <dest>  : g*/<arm>/<complex>/*.cif -> <dest>/<arm>/
  local tag="$1" dest="$2"
  mkdir -p "$dest"
  for g in data/${tag}_out/g*; do
    [ -d "$g" ] || continue
    for armdir in "$g"/*; do
      [ -d "$armdir" ] || continue
      local arm; arm="$(basename "$armdir")"
      mkdir -p "$dest/$arm"
      find "$armdir" -name '*_model_*.cif' -exec cp -f {} "$dest/$arm/" \; 2>/dev/null
    done
  done
}

for co in $COHORTS; do
  DIRS=""
  for c in $CELLS; do
    [ -d "data/grid/$co/$c" ] && DIRS="$DIRS data/grid/$co/$c"
  done
  [ -z "$DIRS" ] && { say "$co: yaml 없음, 건너뜀"; continue; }

  for s in 17 7 8; do
    TAG="grid_${co}_s${s}"
    if [ -f "data/grid_score_${co}_s${s}_o06.jsonl" ]; then
      say "$TAG 이미 채점됨, 건너뜀"; continue
    fi
    say "$TAG 시작 ($(echo $DIRS | wc -w) 팔)"
    bash scripts_cache/run_arm.sh "$TAG" "$s" $DIRS
    n=$(find "data/${TAG}_out" -name '*_model_0.cif' 2>/dev/null | wc -l)
    say "$TAG 예측 $n cif"

    FLAT="data/grid_flat/${co}_s${s}"
    flatten "$TAG" "$FLAT"

    for c in $CELLS; do
      [ -d "$FLAT/$c" ] || continue
      python3 scripts_cache/score_pilot.py \
        --preds "$FLAT/$c" \
        --out "data/grid_score_${co}_s${s}_${c}.jsonl" >> "$L" 2>&1
      say "  채점 $c -> $(wc -l < data/grid_score_${co}_s${s}_${c}.jsonl 2>/dev/null || echo 0) 행"
    done

    # 원본 예측을 지워 디스크를 되돌린다. flat 사본과 jsonl 은 남긴다.
    rm -rf "data/${TAG}_out" "data/${TAG}_sh"
    say "$TAG 정리 완료. 여유 $(df -h /data | tail -1 | awk '{print $4}')"
  done
done

say "=== DONE 전 층·전 씨드 ==="

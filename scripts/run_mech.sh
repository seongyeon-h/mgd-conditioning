#!/usr/bin/env bash
# EXP-20 §기전 · 제약이 z 의 계면 채널을 실제로 복구하는가
#
# 지금까지 우리는 "포켓 제약이 z_init 에 가산되므로(boltz2.py:430) z 가 바뀐다"를
# 아키텍처로부터 **추론**만 했다. 여기서는 제약을 건 상태로 트렁크를 다시 돌려 z 를
# 캐싱하고, 동결 distogram head 로 체인 간 접촉 재현율(zA)을 직접 잰다.
# 템플릿에서 이미 잰 것(zA 0.000 -> 0.780)과 같은 축에 놓여 하나의 기전 그림이 된다.
#
# 팔: 무제약(기존 trunk_cache) · gt_weak(천장) · noise9(참 잔기 0개)
# 대상: 8BU* 20개 — 구조 효과가 0/20 -> 20/20 로 가장 큰 집합
#
# 사전등록
#   M1  gt_weak 의 zA 가 무제약보다 유의하게 높다        -> 제약은 계면 채널을 복구한다
#   M2  noise9 의 zA 도 무제약보다 높다                  -> 참 잔기 없이도 복구한다
#       (M2 가 성립하면 "영역이 전달된다"가 구조 지표가 아니라 표현 수준에서 확인된다)
#   실패 시: zA 가 그대로면 제약은 z 를 고치지 않고 디코더 단계에서만 작용하는 것이며,
#            논문의 기전 서술을 그렇게 바꾼다.
set -u
# 저장소 루트를 스크립트 위치에서 계산한다 — 어디서 실행해도 상대경로가 맞는다.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# 백본 위치는 환경변수로 바꿀 수 있다 (기본값은 저장소 안의 checkpoints/).
BOLTZ_CKPT="${BOLTZ_CKPT:-checkpoints/boltz2_conf.ckpt}"
BOLTZ_CACHE="${BOLTZ_CACHE:-checkpoints}"
# 프로젝트 환경 스크립트가 있으면 읽는다 (없어도 진행).
[ -f env.sh ] && source env.sh
L=logs/mech.log
say() { echo "[$(date +%m-%d_%H:%M)] [mech] $*" >> "$L"; }

# boltz 예측도 없고 큐에 걸린 run_arm.sh 도 없을 때까지 기다린다.
# (앞 작업이 끝나는 순간 동시에 깨어나 GPU 를 다투는 것을 막는다)
for i in $(seq 1 960); do
  nb=$(ps -eo cmd | grep -c '[b]oltz predict')
  na=$(ps -eo cmd | grep -c '[r]un_arm.sh')
  if [ "$nb" -eq 0 ] && [ "$na" -eq 0 ]; then break; fi
  sleep 30
done
say "=== 시작 ==="

cache_one() {   # cache_one <tag> <yaml_dir>
  local tag="$1" src="$2" out="data/trunk_cache_$1"
  say "캐싱 $tag <- $src"
  python src/conditioning/cache_trunk.py --root . \
    --jsonl boltz_cache_input/cache_list.jsonl --ids data/_bu20.txt \
    --yaml-dir "$src" --out "$out" --cache "$BOLTZ_CACHE" \
    --max-tokens 4096 --recycling 3 >> "$L" 2>&1
  say "  -> $(ls "$out"/*.npz 2>/dev/null | wc -l) npz"
}

cache_one gtweak20 data/gtweak20
cache_one noise9   data/e16b/noise9

for tag in trunk_cache trunk_cache_gtweak20 trunk_cache_noise9; do
  say "zrecall $tag"
  python zrecall_sweep.py --rows data/_bu20.jsonl --cache-dir "data/$tag" \
    --target-dir train_targets --ckpt $BOLTZ_CKPT \
    --out "data/zrec_$tag.jsonl" >> "$L" 2>&1
  say "  -> $(wc -l < "data/zrec_$tag.jsonl" 2>/dev/null || echo 0) 행"
done
say "DONE"

#!/usr/bin/env python
"""EXP-22 (E-B) 진단 · `force: true` 가 실제로 확산 퍼텐셜에 도달하는가.

왜 필요한가
  b1(접촉 제약 + force)이 쌍 거리를 18.4 -> 17.1 A 로 거의 못 움직였다. 접힘도 충돌도
  변하지 않았으므로 "너무 세서 깨졌다"가 아니라 "힘이 안 걸렸다"에 가깝다. 코드 독해로는
  경로가 다 열려 있어 보이므로(`compute_constraint_features=True`,
  `contact_guidance_update` 기본 True), 추측을 멈추고 실행 중인 객체를 찍는다.

무엇을 찍는가
  1. get_potentials 가 돌려준 퍼텐셜 목록과 steering_args
  2. ContactPotentital.compute_args 가 받은 원자쌍 개수 / union 그룹 수 / 임계값
  3. 그 퍼텐셜이 실제로 에너지와 기울기를 내는지 (compute 호출 횟수와 값)

사용법
  python3 scripts_cache/debug_force.py <yaml> [--out DIR]
"""
from __future__ import annotations

import os
import argparse
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("yaml", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/_dbg_force"))
    ap.add_argument("--gpu", default="0")
    args = ap.parse_args()

    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    from boltz.model.potentials import potentials as P

    stat = {"calls": 0, "pairs": 0, "unions": 0, "thr": None, "energy": []}

    orig_args = P.ContactPotentital.compute_args

    def patched_args(self, feats, parameters):
        idx = feats["contact_pair_index"][0]
        uni = feats["contact_union_index"][0]
        thr = feats["contact_thresholds"][0]
        stat["calls"] += 1
        stat["pairs"] = int(idx.shape[1]) if idx.numel() else 0
        stat["unions"] = int(uni.max().item()) + 1 if uni.numel() else 0
        stat["thr"] = sorted(set(thr.tolist())) if thr.numel() else []
        if stat["calls"] <= 2:
            print("[DBG] ContactPotentital.compute_args 호출 #%d · 원자쌍 %d · "
                  "union %d · 임계 %s" % (stat["calls"], stat["pairs"],
                                          stat["unions"], stat["thr"]), flush=True)
        return orig_args(self, feats, parameters)

    P.ContactPotentital.compute_args = patched_args

    orig_get = P.get_potentials

    def patched_get(steering_args, boltz2=False):
        pots = orig_get(steering_args, boltz2=boltz2)
        print("[DBG] steering_args = %s" % dict(steering_args), flush=True)
        print("[DBG] 퍼텐셜 %d개: %s"
              % (len(pots), [type(p).__name__ for p in pots]), flush=True)
        for p in pots:
            if type(p).__name__ == "ContactPotentital":
                print("[DBG] Contact 파라미터 = %s" % p.parameters, flush=True)
        return pots

    P.get_potentials = patched_get

    # 에너지/기울기가 실제로 나오는지
    if hasattr(P.ContactPotentital, "compute"):
        orig_compute = P.ContactPotentital.compute

        def patched_compute(self, *a, **k):
            out = orig_compute(self, *a, **k)
            try:
                v = out[0] if isinstance(out, tuple) else out
                stat["energy"].append(float(v.sum().item()))
            except Exception:                                    # noqa: BLE001
                pass
            return out
        P.ContactPotentital.compute = patched_compute

    work = args.out / "in"
    work.mkdir(parents=True, exist_ok=True)
    dst = work / args.yaml.name
    dst.write_text(args.yaml.read_text(encoding="utf-8"), encoding="utf-8")

    sys.argv = [
        "boltz", "predict", str(work),
        "--out_dir", str(args.out / "out"),
        "--checkpoint", os.environ.get("BOLTZ_CKPT", "checkpoints/boltz2_conf.ckpt"),
        "--cache", os.environ.get("BOLTZ_CACHE", "checkpoints"), "--no_kernels",
        "--recycling_steps", "3", "--sampling_steps", "200",
        "--diffusion_samples", "1", "--seed", "17",
        "--output_format", "mmcif", "--num_workers", "2", "--override",
    ]
    from boltz.main import cli
    try:
        cli(standalone_mode=False)
    except SystemExit:
        pass

    print()
    print("=== 요약 ===")
    print("compute_args 호출 %d회 · 원자쌍 %d · union %d · 임계 %s"
          % (stat["calls"], stat["pairs"], stat["unions"], stat["thr"]))
    if stat["energy"]:
        import statistics as st
        print("에너지 호출 %d회 · 합 중앙 %.4f · 최대 %.4f"
              % (len(stat["energy"]), st.median(stat["energy"]),
                 max(stat["energy"])))
    else:
        print("에너지 기록 없음 (compute 후크가 안 걸렸거나 호출되지 않음)")
    if stat["unions"] == 0:
        print("판정: 퍼텐셜에 항목이 0개 — force 가 특징 생성까지 못 왔다.")
    elif not stat["energy"]:
        print("판정: 항목은 있는데 계산이 안 돈다 — steering 경로가 꺼져 있다.")
    else:
        print("판정: 퍼텐셜은 돌고 있다 — 세기/스케줄 문제로 좁혀진다.")


if __name__ == "__main__":
    main()

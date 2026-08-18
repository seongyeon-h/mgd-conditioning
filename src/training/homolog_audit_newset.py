#!/usr/bin/env python
"""EXP-20 · 새 평가셋(미공개 MGD 코어)에 대한 상동성 감사.

왜 필요한가
  약한쪽 예측기는 MGBench-88 을 평가 대상으로 삼아 엄격 분리(상동체 identity>=0.50 ∪
  동일 PDB id, 227/4,392행 제외)로 학습됐다. 그 분리는 **MGBench 를 향한 것**이므로,
  평가 대상을 MGD 코어로 바꾸면 분리가 다시 검증돼야 한다.

  ⚠️ 여기서 하는 것은 **감사**이지 재학습이 아니다. 프로젝트 규약대로 누수 제거는
  학습 쪽에서 하지만, 재학습은 비용이 크므로 우선 **각 평가 복합체가 학습 풀에 대해
  어느 상동성 구간에 있는지**를 재고, 결과를 그 구간별로 층화해 보고한다.
  (MGBench 에서 쓴 것과 같은 방식: >=0.90 / 0.50-0.90 / <0.50)

  동일성 정의·정렬기·길이 사전필터는 `homolog_audit.py` 에서 그대로 가져온다.
  값이 이전 감사와 비교 가능해야 하기 때문이다.

학습 풀의 정의
  weakside_ds manifest 에서 is_eval=False 인 4,392행 **빼기** 엄격 규칙으로 제외된
  227행 = 실제로 예측기가 본 4,165행.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from homolog_audit import aligner, identity, weak_seq  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ds", type=Path, default=Path("data/weakside_ds"))
    ap.add_argument("--exclude", type=Path,
                    default=Path("data/weakside_exclude_strict.json"))
    ap.add_argument("--train-rows", type=Path,
                    default=Path("data/boltz_cache_input/cache_list.jsonl"))
    ap.add_argument("--eval-rows", type=Path,
                    default=Path("data/boltz_cache_input/cache_list_mgd_core.jsonl"))
    ap.add_argument("--eval-ids", type=Path, default=Path("data/_mgdcore_usable.txt"))
    ap.add_argument("--target-dir", type=Path, default=Path("train_targets"))
    ap.add_argument("--pocket-cut", type=float, default=8.0)
    ap.add_argument("--len-tol", type=float, default=0.5)
    ap.add_argument("--out", type=Path, default=Path("data/homolog_audit_mgdcore.jsonl"))
    args = ap.parse_args()

    # ---- 학습 풀 (엄격 제외 반영) ----------------------------------------
    man = [json.loads(l) for l in (args.ds / "manifest.jsonl").open(encoding="utf-8")]
    excluded = set()
    if args.exclude.exists():
        d = json.load(args.exclude.open(encoding="utf-8"))
        ex = d.get("excluded") or d.get("detail") or []
        for x in ex:
            excluded.add(x if isinstance(x, str) else x.get("complex_id"))
    rows_tr = {}
    for l in args.train_rows.open(encoding="utf-8"):
        r = json.loads(l)
        rows_tr.setdefault(r["complex_id"], r)

    tr_seq = {}
    for m in man:
        if m["is_eval"]:
            continue
        cid = m["complex_id"]
        if cid in excluded:
            continue
        r = rows_tr.get(cid)
        if r is None:
            continue
        s = weak_seq(r, args.target_dir / f"{cid}.npz", args.pocket_cut)
        if s:
            tr_seq[cid] = s

    # ---- 새 평가셋 --------------------------------------------------------
    rows_ev = {json.loads(l)["complex_id"]: json.loads(l)
               for l in args.eval_rows.open(encoding="utf-8")}
    ids = [l.strip() for l in args.eval_ids.read_text().split() if l.strip()]
    ev_seq = {}
    for cid in ids:
        r = rows_ev.get(cid)
        if r is None:
            continue
        s = weak_seq(r, args.target_dir / f"{cid}.npz", args.pocket_cut)
        if s:
            ev_seq[cid] = s

    print("평가 서열 %d개 · 학습 서열 %d개 (엄격 제외 %d 반영)"
          % (len(ev_seq), len(tr_seq), len(excluded)))

    # ---- 최대 동일성 -------------------------------------------------------
    eng = aligner()
    out = []
    tr_items = list(tr_seq.items())
    for k, (cid, es) in enumerate(sorted(ev_seq.items()), 1):
        best, best_id = 0.0, None
        for tcid, ts in tr_items:
            lo, hi = len(es) * (1 - args.len_tol), len(es) * (1 + args.len_tol)
            if not (lo <= len(ts) <= hi):
                continue
            v = identity(eng, es, ts)
            if v > best:
                best, best_id = v, tcid
                if best >= 0.999:
                    break
        out.append(dict(complex_id=cid, weak_len=len(es),
                        max_identity=round(best, 3), nearest_train=best_id))
        if k % 10 == 0:
            print("  %d/%d ..." % (k, len(ev_seq)), flush=True)

    args.out.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out),
                        encoding="utf-8")

    def band(v: float) -> str:
        return ">=0.90" if v >= 0.90 else ("0.50-0.90" if v >= 0.50 else "<0.50 신규")

    c = Counter(band(o["max_identity"]) for o in out)
    print("\n=== 상동성 구간 ===")
    for b in (">=0.90", "0.50-0.90", "<0.50 신규"):
        print("  %-12s %3d" % (b, c.get(b, 0)))
    print("-> %s" % args.out)


if __name__ == "__main__":
    main()

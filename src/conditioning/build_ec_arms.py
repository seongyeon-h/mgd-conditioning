#!/usr/bin/env python
"""EXP-23 (E-C) · 접촉 채널의 **공급자에게 무엇을 요구하는가**.

왜 필요한가
  E-B 에서 접촉 채널이 결핍을 실어 나를 수 있음을 보였다(1/22 -> 12.3/22, 학습 없음).
  그러나 거기 쓴 것은 **정답 접촉쌍 20개** — 사실상 계면 전체다. 논문의 주장이 되려면
  공급자에게 실제로 무엇이 필요한지 갈라야 한다. 세 축을 각각 독립으로 흔든다.

    개수   3 / 6 / 10 / 20 쌍
    정밀도 쌍의 잔기를 같은 사슬 안에서 5-10 / 10-20 / 25-40 A 떨어진 곳으로 옮긴다
    배치   같은 개수일 때 **흩뿌린 것** 대 **뭉친 것**

  포켓 채널에서 이미 나온 결론([[measurement_constraint_communicates_a_region]])은
  "제약이 전달하는 것은 잔기 집합이 아니라 영역"이었다. 그것이 **도구 하나의 성질**인지
  **조건화 인터페이스 자체의 성질**인지는 두 번째 채널에서 재현되어야만 말할 수 있다.
  이 실험이 그 질문이다.

흩뿌림 = 최원점 표집 (자문 권고)
  `farthest_point_sampling()` 하나를 오라클 팔과 GT-free 공급기가 **똑같이** 쓴다.
  후보 집합만 다르다(정답 접촉쌍 대 모델 자신의 예측). 따라서 두 결과의 차이는
  선택 알고리즘이 아니라 **정보원**의 차이로만 해석된다.

팔
  c3 c6 c10 c20   정답 쌍, FPS 로 흩뿌려 k 개        개수 축
  d6              정답 쌍, **뭉쳐서** 6개            배치 축 (c6 과 짝)
  s10 s20 s40     k=20, 잔기를 껍질만큼 이동          정밀도 축
                  s20/s40 은 참 접촉을 하나도 포함하지 않도록 강제한다
  self            **모델 자신의** 무제약 예측에서 뽑은 계면 잔기, FPS k=20
                  정답을 전혀 안 쓴다. 제약하는 **행위**가 중요한지 **내용**이 중요한지 가른다

  모든 팔은 E-B 의 최고 설정을 따른다: 포켓 제약 동반 + force + --use_potentials.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_pilot import load as load_struct           # noqa: E402
from fold_quality import pair_chain                   # noqa: E402


def farthest_point_sampling(xyz: np.ndarray, k: int) -> list[int]:
    """서로 가장 멀리 떨어지도록 k 개를 고른다 (최원점 표집).

    오라클 팔과 GT-free 공급기가 **같은 함수**를 쓴다. 시작점은 집합의 무게중심에서
    가장 먼 점으로 고정해 결정적이다(난수 없음).
    """
    if len(xyz) <= k:
        return list(range(len(xyz)))
    start = int(np.argmax(np.linalg.norm(xyz - xyz.mean(0), axis=1)))
    sel = [start]
    d = np.linalg.norm(xyz - xyz[start], axis=1)
    while len(sel) < k:
        nxt = int(np.argmax(d))
        sel.append(nxt)
        d = np.minimum(d, np.linalg.norm(xyz - xyz[nxt], axis=1))
    return sel


def closest_cluster(xyz: np.ndarray, k: int) -> list[int]:
    """가장 뭉쳐 있는 k 개 (FPS 의 정반대). 각 점의 k-근방 반경이 최소인 곳을 고른다."""
    if len(xyz) <= k:
        return list(range(len(xyz)))
    D = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    rad = np.sort(D, axis=1)[:, k - 1]
    c = int(np.argmin(rad))
    return list(np.argsort(D[c])[:k])


def chain_map(cid, rows):
    """입력 사슬 -> (등재 사슬, 서열인덱스->등재인덱스, 등재 CB 좌표)."""
    row = rows[cid]
    natp, _ = load_struct(Path("data") / row["structure_path"])
    out = []
    for e in row["sequences"]:
        if "protein" not in e:
            continue
        ps = e["protein"]["sequence"]
        best = None
        for nch, d in natp.items():
            ns = "".join(d["seq"])
            if len(ns) < 20:
                continue
            i_n, i_p = pair_chain(ns, ps)
            cov = len(i_n) / max(1, min(len(ns), len(ps)))
            if best is None or cov > best[0]:
                best = (cov, nch, i_n, i_p)
        if best is None or best[0] < 0.8:
            return None
        cov, nch, i_n, i_p = best
        fwd = {int(b): int(a) for a, b in zip(i_n, i_p)}      # 서열 -> 등재
        out.append(dict(id=e["protein"]["id"], nch=nch, fwd=fwd,
                        rep=np.asarray(natp[nch]["rep"], float),
                        n=len(ps)))
    return out if len(out) == 2 else None


def gt_pairs(cm, cut=8.0):
    """등재에서 사슬 간 접촉 잔기 쌍 (서열 번호 1-based) + 중점 좌표."""
    A, B = cm
    ia = sorted(A["fwd"]); ib = sorted(B["fwd"])
    RA = A["rep"][[A["fwd"][i] for i in ia]]
    RB = B["rep"][[B["fwd"][i] for i in ib]]
    D = np.linalg.norm(RA[:, None, :] - RB[None, :, :], axis=-1)
    D = np.where(np.isfinite(D), D, np.inf)
    out = []
    for x, y in zip(*np.where(D < cut)):
        out.append((ia[x] + 1, ib[y] + 1,
                    (RA[x] + RB[y]) / 2.0, float(D[x, y])))
    return out


def shift_residue(chain, seq_idx0, lo, hi, forbidden):
    """같은 사슬 안에서 원 잔기로부터 [lo,hi) A 떨어진 잔기 하나를 고른다."""
    keys = sorted(chain["fwd"])
    R = chain["rep"]
    o = R[chain["fwd"][seq_idx0]]
    if not np.isfinite(o).all():
        return None
    cand = []
    for s in keys:
        if s in forbidden:
            continue
        p = R[chain["fwd"][s]]
        if not np.isfinite(p).all():
            continue
        d = float(np.linalg.norm(p - o))
        if lo <= d < hi:
            cand.append((d, s))
    if not cand:
        return None
    cand.sort()
    return cand[len(cand) // 2][1]                      # 껍질 안 중앙값 잔기


def self_pairs(cid, rows, k):
    """모델 자신의 무제약 예측에서 계면 잔기 쌍을 뽑는다. 정답을 전혀 안 쓴다."""
    p = sorted(Path("data/orc_flat/ctl/%s" % cid).glob("*_model_0.cif"))
    if not p:
        return []
    prd, _ = load_struct(p[0])
    chs = [e["protein"]["id"] for e in rows[cid]["sequences"]
           if "protein" in e and e["protein"]["id"] in prd]
    if len(chs) != 2:
        return []
    RA = np.asarray(prd[chs[0]]["rep"], float)
    RB = np.asarray(prd[chs[1]]["rep"], float)
    D = np.linalg.norm(RA[:, None, :] - RB[None, :, :], axis=-1)
    D = np.where(np.isfinite(D), D, np.inf)
    idx = np.dstack(np.unravel_index(np.argsort(D, axis=None), D.shape))[0]
    cand = []
    for x, y in idx[:400]:
        if not np.isfinite(D[x, y]):
            break
        cand.append((int(x) + 1, int(y) + 1, (RA[x] + RB[y]) / 2.0, float(D[x, y])))
        if len(cand) >= 120:
            break
    if len(cand) < 3:
        return []
    mid = np.asarray([c[2] for c in cand])
    return [cand[i] for i in farthest_point_sampling(mid, k)]


def emit(head, pkt, pairs, chA, chB):
    blk = ["constraints:"]
    if pkt.strip():
        blk.append(pkt)
    for a, b, *_ in pairs:
        blk += ["  - contact:",
                "      token1: [%s, %d]" % (chA, a),
                "      token2: [%s, %d]" % (chB, b),
                "      max_distance: 6",
                "      force: true"]
    return head + "\n" + "\n".join(blk) + "\n"


def split_head(text):
    lines = text.rstrip("\n").split("\n")
    at = next((i for i, l in enumerate(lines) if l.startswith("constraints:")), None)
    if at is None:
        return "\n".join(lines), ""
    return "\n".join(lines[:at]), "\n".join(lines[at + 1:])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path,
                    default=Path("data/boltz_cache_input/cache_list.jsonl"))
    ap.add_argument("--ids", type=Path, default=Path("data/_unrescued.txt"))
    ap.add_argument("--out", type=Path, default=Path("data/ec"))
    args = ap.parse_args()

    rows = {r["complex_id"]: r for r in
            (json.loads(l) for l in args.rows.open(encoding="utf-8"))}
    ids = [l.strip() for l in args.ids.read_text().split() if l.strip()]

    ARMS = ["c3", "c6", "c10", "c20", "d6", "s10", "s20", "s40", "self"]
    for a in ARMS:
        (args.out / a).mkdir(parents=True, exist_ok=True)

    made = {a: 0 for a in ARMS}
    stat = []
    for cid in ids:
        base = Path("data/oracle/ctl") / ("%s.yaml" % cid)
        pkf = Path("data/oracle/pocket_both") / ("%s.yaml" % cid)
        if not base.exists() or not pkf.exists():
            continue
        cm = chain_map(cid, rows)
        if cm is None:
            continue
        head, _ = split_head(base.read_text(encoding="utf-8"))
        _, pkt = split_head(pkf.read_text(encoding="utf-8"))
        A, B = cm
        gp = gt_pairs(cm)
        if len(gp) < 3:
            continue
        mid = np.asarray([g[2] for g in gp])

        # 개수 축 (FPS 로 흩뿌림)
        for k, arm in ((3, "c3"), (6, "c6"), (10, "c10"), (20, "c20")):
            sel = farthest_point_sampling(mid, k)
            (args.out / arm / ("%s.yaml" % cid)).write_text(
                emit(head, pkt, [gp[i] for i in sel], A["id"], B["id"]),
                encoding="utf-8")
            made[arm] += 1
        # 배치 축 (뭉침, c6 과 같은 개수)
        sel = closest_cluster(mid, 6)
        (args.out / "d6" / ("%s.yaml" % cid)).write_text(
            emit(head, pkt, [gp[i] for i in sel], A["id"], B["id"]), encoding="utf-8")
        made["d6"] += 1

        # 정밀도 축: c20 을 껍질만큼 옮긴다
        sel20 = farthest_point_sampling(mid, 20)
        trueA = {g[0] for g in gp}
        trueB = {g[1] for g in gp}
        for lo, hi, arm in ((5, 10, "s10"), (10, 20, "s20"), (25, 40, "s40")):
            moved = []
            for i in sel20:
                a, b = gp[i][0], gp[i][1]
                fa = trueA if lo >= 10 else set()
                fb = trueB if lo >= 10 else set()
                na = shift_residue(A, a - 1, lo, hi, {x - 1 for x in fa})
                nb = shift_residue(B, b - 1, lo, hi, {x - 1 for x in fb})
                if na is None or nb is None:
                    continue
                moved.append((na + 1, nb + 1))
            if len(moved) >= 3:
                (args.out / arm / ("%s.yaml" % cid)).write_text(
                    emit(head, pkt, moved, A["id"], B["id"]), encoding="utf-8")
                made[arm] += 1
                if arm == "s20":
                    hit = sum(1 for a, b in moved if a in trueA and b in trueB)
                    stat.append(dict(complex_id=cid, s20_true_pairs=hit,
                                     n=len(moved)))

        # GT-free: 모델 자신의 예측
        sp = self_pairs(cid, rows, 20)
        if len(sp) >= 3:
            (args.out / "self" / ("%s.yaml" % cid)).write_text(
                emit(head, pkt, sp, A["id"], B["id"]), encoding="utf-8")
            made["self"] += 1

    print("팔별 생성:", {a: made[a] for a in ARMS})
    if stat:
        tot = sum(s["s20_true_pairs"] for s in stat)
        print("s20 에 남은 참 접촉쌍: 총 %d개 (%d 복합체) — 0 이어야 한다" % (tot, len(stat)))
    (args.out / "ec_stats.jsonl").write_text(
        "".join(json.dumps(s) + "\n" for s in stat), encoding="utf-8")


if __name__ == "__main__":
    main()

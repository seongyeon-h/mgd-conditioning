#!/usr/bin/env python
"""EXP-24 · 조건화가 **화합물 판별**에 쓸 수 있는가 (히트 선별 축).

왜 필요한가
  지금까지의 모든 측정은 "정답 리간드를 준 상태에서의 구조 정확도"다. 히트 선별은
  "여러 화합물 중 어느 것이 3체를 만드는가"를 묻는 **다른 축**이고 우리는 그것을 한 번도
  재지 않았다. 그리고 우리 자신의 결과가 경고를 준다---MG 지표(리간드 RMSD $<2$ A)는
  E-B/E-C 의 어떤 팔에서도 4/22 로 미동이 없었다. 계면은 만들어져도 글루는 제자리를
  못 찾는다. 따라서 이 실험은 **양성일 수도 음성일 수도 있고 둘 다 논문에 쓸 수 있다.**

설계에서 결정적인 것 — 조건화는 화합물에 의존하면 안 된다
  음성군에는 정답 구조가 없다. 화합물마다 다른 조건화를 주면 비교가 성립하지 않는다.
  그래서 조건화를 **단백질 쌍 단위로 한 번만** 뽑는다: 같은 쌍의 **다른** 등재 구조
  하나(레퍼런스)에서 포켓 제약과 접촉쌍을 만들어 그 쌍의 **모든** 화합물에 동일하게
  적용한다. 이것은 (i) 실제 스크리닝 상황과 같고, (ii) 우리 논문의 amortization 논증
  ---접촉 패치는 글루가 아니라 단백질 쌍의 성질---을 직접 검증하며,
  (iii) 양성/음성에 대칭이라 교란이 없다.

집합
  양성  컷오프 이후 MGD 코어에서 같은 단백질 쌍에 결정된 **다른** 글루들
        (레퍼런스로 쓴 하나는 제외)
  음성  **교차 짝짓기** --- 실제 존재하는 글루인데 *다른* 쌍의 것을 이 쌍에 물린다.
        화학적으로 실재하는 분자이므로 인공 decoy 편향이 적다.
  ⚠️ 교차 글루가 우연히 이 쌍에도 붙을 수 있으므로 음성 라벨은 완벽하지 않다. 논문에
     명시할 것. 활성/IC50 라벨은 데이터에 존재하지 않는다(확인함).

팔
  off  제약 없음                     기준 스크리닝
  on   레퍼런스에서 옮긴 조건화        포켓 + 접촉 20쌍(force) + 샘플러

판정
  정답 구조를 쓰지 않는 점수만 쓴다: protein_iptm, ligand_iptm, 그리고 예측 내부 기하
  (리간드가 두 사슬을 가교하는가, 계면 접촉 수). 양성/음성 AUC 로 판정한다.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_pilot import load as load_struct           # noqa: E402
from fold_quality import pair_chain                   # noqa: E402
from build_ec_arms import farthest_point_sampling     # noqa: E402


def lig_of(row):
    for e in row["sequences"]:
        if "ligand" in e:
            return e["ligand"]
    return None


def emit_yaml(row, ligand, constraints: str = "") -> str:
    """행의 단백질 + 지정한 리간드로 yaml 을 만든다."""
    out = ["version: 1", "sequences:"]
    for e in row["sequences"]:
        if "protein" not in e:
            continue
        p = e["protein"]
        out += ["  - protein:", "      id: %s" % p["id"],
                "      sequence: %s" % p["sequence"]]
        if p.get("msa"):
            # 캐시 행은 상대경로(`msa/xxx.a3m`)를 담는다. boltz 는 실행 위치를 기준으로
            # 풀기 때문에 그대로 쓰면 깨진다. 기존 yaml 과 같이 절대경로로 고정한다.
            m = str(p["msa"])
            if not m.startswith("/"):
                m = "/data/aiffel/run/data/" + m.lstrip("./")
            out.append("      msa: %s" % m)
    smi = ligand.get("smiles")
    out += ["  - ligand:", "      id: %s" % ligand["id"]]
    out.append("      smiles: '%s'" % smi if smi else "      ccd: %s" % ligand["ccd"])
    body = "\n".join(out)
    return body + ("\n" + constraints if constraints else "") + "\n"


def reference_constraints(ref_row, pocket_cut=8.0, k_pairs=20, max_distance=6.0):
    """레퍼런스 복합체에서 포켓 제약 + 접촉쌍을 만든다. 같은 서열이므로 번호가 그대로 이전된다."""
    cid = ref_row["complex_id"]
    tf = Path("train_targets/%s.npz" % cid)
    nat_path = Path("data") / ref_row["structure_path"]
    if not tf.exists() or not nat_path.exists():
        return None
    prot = [e["protein"] for e in ref_row["sequences"] if "protein" in e]
    lig = lig_of(ref_row)
    if len(prot) != 2 or lig is None:
        return None
    na, nb = len(prot[0]["sequence"]), len(prot[1]["sequence"])
    cA, cB, cl = prot[0]["id"], prot[1]["id"], lig["id"]

    # --- 포켓 제약 (양쪽 사슬)
    tg = np.load(tf)
    near = tg["lig_nearest"]
    base = tg["token_mask"] & tg["is_protein"] & np.isfinite(near)
    hit = np.where(base & (near < pocket_cut))[0]
    A = sorted(int(i) + 1 for i in hit if i < na)
    B = sorted(int(i) - na + 1 for i in hit if na <= i < na + nb)
    if not A or not B:
        return None

    # --- 접촉쌍 (등재에서, FPS 로 흩뿌려 k 개)
    natp, _ = load_struct(nat_path)
    mapped = []
    for e in prot:
        best = None
        for nch, d in natp.items():
            ns = "".join(d["seq"])
            if len(ns) < 8:
                continue
            i_n, i_p = pair_chain(ns, e["sequence"])
            cov = len(i_n) / max(1, min(len(ns), len(e["sequence"])))
            if best is None or cov > best[0]:
                best = (cov, nch, i_n, i_p)
        if best is None or best[0] < 0.8:
            return None
        mapped.append((best[1], {int(b): int(a) for a, b in zip(best[2], best[3])}))
    (nA, mA), (nB2, mB) = mapped
    if nA == nB2:
        return None
    ia, ib = sorted(mA), sorted(mB)
    RA = np.asarray(natp[nA]["rep"], float)[[mA[i] for i in ia]]
    RB = np.asarray(natp[nB2]["rep"], float)[[mB[i] for i in ib]]
    D = np.linalg.norm(RA[:, None, :] - RB[None, :, :], axis=-1)
    D = np.where(np.isfinite(D), D, np.inf)
    pairs = [(ia[x] + 1, ib[y] + 1, (RA[x] + RB[y]) / 2.0)
             for x, y in zip(*np.where(D < 8.0))]
    if len(pairs) < 3:
        return None
    sel = farthest_point_sampling(np.asarray([p[2] for p in pairs]), k_pairs)

    blk = ["constraints:",
           "  - pocket:",
           "      binder: %s" % cl,
           "      contacts: [%s]" % ", ".join(
               ["[%s, %d]" % (cA, i) for i in A] + ["[%s, %d]" % (cB, j) for j in B]),
           "      max_distance: %g" % max_distance]
    for i in sel:
        a, b, _ = pairs[i]
        blk += ["  - contact:",
                "      token1: [%s, %d]" % (cA, a),
                "      token2: [%s, %d]" % (cB, b),
                "      max_distance: %g" % max_distance,
                "      force: true"]
    return "\n".join(blk)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path,
                    default=Path("data/boltz_cache_input/cache_list_mgd_core.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/tri"))
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.rows.open(encoding="utf-8")]

    # 단백질 쌍으로 묶고, 화합물 중복(사본)을 제거한다
    fam = collections.OrderedDict()
    for r in rows:
        pr = [e["protein"] for e in r["sequences"] if "protein" in e]
        lg = lig_of(r)
        if len(pr) != 2 or lg is None:
            continue
        key = tuple(sorted(p["sequence"] for p in pr))
        smi = lg.get("smiles") or lg.get("ccd")
        fam.setdefault(key, collections.OrderedDict()).setdefault(smi, r)

    fams = [(k, list(v.items())) for k, v in fam.items() if len(v) >= 2]
    fams.sort(key=lambda x: -len(x[1]))
    print("고유 화합물 2개 이상인 단백질 쌍: %d개" % len(fams))

    for a in ("off", "on"):
        (args.out / a).mkdir(parents=True, exist_ok=True)

    # 레퍼런스를 정하고 조건화를 만든다
    plans, skipped = [], 0
    for fi, (key, members) in enumerate(fams):
        ref_smi, ref_row = members[0]
        con = reference_constraints(ref_row)
        if con is None:
            skipped += 1
            continue
        plans.append(dict(fi=fi, key=key, ref=ref_row, con=con,
                          pos=members[1:]))
    print("레퍼런스 조건화 생성 성공 %d개 (실패 %d)" % (len(plans), skipped))

    # 음성: 다른 계열의 화합물을 돌아가며 가져온다
    pool = [(p["fi"], smi, row) for p in plans for smi, row in p["pos"]]
    manifest = []
    for p in plans:
        others = [x for x in pool if x[0] != p["fi"]]
        if not others:
            continue
        for j, (smi, row) in enumerate(p["pos"]):
            tgt_lig = lig_of(row)
            # 양성
            cid = "TRI_P%02d_%02d" % (p["fi"], j)
            for arm, con in (("off", ""), ("on", p["con"])):
                (args.out / arm / ("%s.yaml" % cid)).write_text(
                    emit_yaml(p["ref"], tgt_lig, con), encoding="utf-8")
            manifest.append(dict(id=cid, label=1, family=p["fi"],
                                 compound=smi, source=row["complex_id"]))
            # 음성 (교차 짝짓기)
            osmi, orow = others[(p["fi"] * 7 + j) % len(others)][1:]
            olig = lig_of(orow)
            cid = "TRI_N%02d_%02d" % (p["fi"], j)
            for arm, con in (("off", ""), ("on", p["con"])):
                (args.out / arm / ("%s.yaml" % cid)).write_text(
                    emit_yaml(p["ref"], olig, con), encoding="utf-8")
            manifest.append(dict(id=cid, label=0, family=p["fi"],
                                 compound=osmi, source=orow["complex_id"]))

    (args.out / "manifest.jsonl").write_text(
        "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in manifest),
        encoding="utf-8")
    npos = sum(1 for m in manifest if m["label"] == 1)
    print("양성 %d · 음성 %d · 계열 %d" % (npos, len(manifest) - npos,
                                          len({m["family"] for m in manifest})))
    for a in ("off", "on"):
        print("  %-3s yaml %d개" % (a, len(list((args.out / a).glob("*.yaml")))))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""무작위 잔기 집합 null — 영역 주장의 정보량을 정량화한다.

심사 지적: "참 잔기 0개, 8--20 A 껍질이 17/20"의 정보량은 *약한 쪽 사슬 잔기 중 참
부위 20 A 안에 있는 비율*에 전적으로 달려 있다. 그 비율이 30%라면 아무 잔기나 아홉 개
집어도 자주 통했을 것이고, 영역 주장은 거의 자명해진다.

그래서 정보를 전혀 갖지 않은 공급자가 이 축의 어디에 앉는지를 등재 좌표만으로 계산한다.
GPU도, 모델 추론도 필요 없다.

정의는 실제 팔을 만든 `build_bracket_general.py` 를 그대로 따른다.
  · 약한 쪽  = 리간드 접촉(가장 가까운 리간드 원자까지 < 8 A)이 **더 적은** 사슬
               (단 양쪽 모두 > 0 — 가교하는 글루만 대상)
  · 참 부위  = 약한 쪽에서 접촉 < 8 A 인 잔기들
  · 중심     = 그 잔기들의 CA 평균
  · 거리     = 각 잔기 CB(GLY 는 CA) 에서 그 중심까지
  · 껍질     = 비접촉 & 8 <= d <= 20  (noise9 가 뽑히던 풀)

🔴 예전에 이 프로젝트에서 한 번 낸 오류를 구조적으로 막는다: 등재 구조에는 글루 말고도
   보조인자·저온보호제·변형 잔기가 함께 들어 있어, 아무 HETATM 이나 집으면 GTP 포켓을
   글루 포켓으로 착각하게 된다. 그래서 리간드는
     (1) 폴리머가 아니고(label_seq_id 가 '.'),
     (2) 중원자 10개 이상,
     (3) 흔한 결정화 첨가물이 아니며,
     (4) **두 단백질 사슬을 동시에 접촉하는 정도가 최대**인 것
   으로 고른다. (4)가 곧 '분자 글루'의 정의이므로 이 선택은 자기 정당화된다.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

# 결정화 첨가물·완충제. 글루 후보에서 제외한다.
JUNK = {
    "HOH", "DOD", "GOL", "EDO", "PEG", "PGE", "PG4", "1PE", "2PE", "P6G", "12P",
    "SO4", "PO4", "NO3", "CL", "NA", "MG", "ZN", "CA", "K", "MN", "FE", "CU",
    "ACT", "ACY", "FMT", "CIT", "TRS", "MES", "EPE", "IMD", "DMS", "IPA", "MPD",
    "BME", "TCE", "TLA", "SIN", "MLI", "AZI", "BR", "IOD", "F", "NH4", "CD",
    "NI", "CO", "HG", "PT", "AU", "SR", "BA", "CS", "RB", "LI", "XE", "KR",
}


# ----------------------------------------------------------------- mmCIF 파싱
def parse_atom_site(path: Path):
    """_atom_site 루프만 읽어 원자 딕셔너리 리스트로 돌려준다."""
    cols, rows, in_loop, in_hdr = [], [], False, False
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("_atom_site."):
                if not in_loop:
                    in_loop, in_hdr, cols = True, True, []
                cols.append(s.split(".", 1)[1])
                continue
            if in_loop and in_hdr:
                in_hdr = False
            if in_loop and not in_hdr:
                if s.startswith("#") or s.startswith("loop_") or not s:
                    break
                parts = s.split()
                if len(parts) != len(cols):
                    continue
                rows.append(parts)
    idx = {c: i for i, c in enumerate(cols)}
    return cols, idx, rows


def load_atoms(path: Path):
    cols, idx, rows = parse_atom_site(path)
    need = ["group_PDB", "label_atom_id", "label_alt_id", "label_comp_id",
            "label_asym_id", "label_seq_id", "Cartn_x", "Cartn_y", "Cartn_z",
            "auth_asym_id", "auth_seq_id", "type_symbol", "pdbx_PDB_model_num"]
    for k in need:
        if k not in idx:
            raise SystemExit("%s: _atom_site 에 %s 없음" % (path.name, k))
    out = []
    for r in rows:
        if r[idx["pdbx_PDB_model_num"]] not in ("1", "."):
            continue
        alt = r[idx["label_alt_id"]]
        if alt not in (".", "?", "A"):
            continue
        if r[idx["type_symbol"]].upper() == "H":
            continue
        try:
            xyz = (float(r[idx["Cartn_x"]]), float(r[idx["Cartn_y"]]),
                   float(r[idx["Cartn_z"]]))
        except ValueError:
            continue
        out.append(dict(
            het=r[idx["group_PDB"]] == "HETATM",
            atom=r[idx["label_atom_id"]].strip('"'),
            comp=r[idx["label_comp_id"]],
            asym=r[idx["label_asym_id"]],
            seq=r[idx["label_seq_id"]],
            auth_asym=r[idx["auth_asym_id"]],
            auth_seq=r[idx["auth_seq_id"]],
            xyz=xyz,
        ))
    return out


# ------------------------------------------------------- 사슬 · 리간드 조립
def build_chains(atoms, min_res=5):
    """폴리머 잔기를 (label_asym_id) 사슬별로 모은다.

    ⚠️ 문턱을 30 으로 두면 **degron 펩타이드를 가교하는 글루**(8A68·8ADM 등, 상대가
    8~9 잔기)가 통째로 빠진다. 그 부류에서는 약한 쪽이 곧 부위 전체라 null 이 자명해지는데,
    그것 자체가 보고할 결과이므로 배제하지 않고 층으로 나눈다.
    """
    chains: dict[str, dict] = {}
    for a in atoms:
        if a["seq"] == ".":
            continue                      # 폴리머가 아니다
        ch = chains.setdefault(a["asym"], {})
        res = ch.setdefault(a["seq"], dict(comp=a["comp"], atoms=[], ca=None,
                                           auth_asym=a["auth_asym"],
                                           auth_seq=a["auth_seq"]))
        res["atoms"].append(a["xyz"])
        # 정본 좌표 규약: CB, GLY 는 CA (prep_targets.py 의 token_xyz 와 동일).
        # CA 는 CB 가 없을 때만 대체로 쓴다.
        if a["atom"] == "CB":
            res["ca"] = a["xyz"]
        elif a["atom"] == "CA" and res["ca"] is None:
            res["ca"] = a["xyz"]
    # 단백질로 보이는 사슬만 (잔기 30개 이상 & CA 를 가진 잔기가 다수)
    keep = {}
    for cid, ch in chains.items():
        if len(ch) < min_res:
            continue
        if sum(1 for r in ch.values() if r["ca"] is not None) < 0.5 * len(ch):
            continue
        keep[cid] = ch
    return keep


def build_ligands(atoms, min_heavy=10):
    ligs: dict[str, dict] = {}
    for a in atoms:
        if a["seq"] != "." or a["comp"] in JUNK:
            continue
        L = ligs.setdefault(a["asym"] + "|" + a["auth_seq"],
                            dict(comp=a["comp"], xyz=[]))
        L["xyz"].append(a["xyz"])
    return {k: v for k, v in ligs.items() if len(v["xyz"]) >= min_heavy}


def min_dists(res_atoms: list, lig: np.ndarray) -> float:
    A = np.asarray(res_atoms, float)
    return float(np.sqrt(((A[:, None, :] - lig[None, :, :]) ** 2).sum(-1)).min())


# --------------------------------------------------------------------- 본체
def analyse(path: Path, cut=8.0, lo=8.0, hi=20.0, k=9, draws=40000, seed=0,
            min_res=5):
    atoms = load_atoms(path)
    chains = build_chains(atoms, min_res=min_res)
    ligs = build_ligands(atoms)
    if len(chains) < 2 or not ligs:
        return dict(complex=path.stem, skip="사슬 또는 리간드 부족")

    # --- 글루 = 두 사슬을 가장 강하게 가교하는 비폴리머 -----------------------
    best = None
    for lk, L in ligs.items():
        lxyz = np.asarray(L["xyz"], float)
        cnt = {}
        for cid, ch in chains.items():
            c = 0
            for r in ch.values():
                if min_dists(r["atoms"], lxyz) < cut:
                    c += 1
            if c:
                cnt[cid] = c
        if len(cnt) < 2:
            continue
        top = sorted(cnt.items(), key=lambda kv: -kv[1])[:2]
        bridge = min(top[0][1], top[1][1])
        if best is None or bridge > best[0]:
            best = (bridge, lk, L["comp"], lxyz, top[0][0], top[1][0], cnt)
    if best is None or best[0] == 0:
        return dict(complex=path.stem, skip="가교 리간드 없음")

    _, lk, comp, lxyz, cA, cB, cnt = best

    # --- 약한 쪽 = 접촉이 적은 사슬 -----------------------------------------
    weak = cA if cnt[cA] <= cnt[cB] else cB
    ch = chains[weak]

    keys, ca, near = [], [], []
    for sk, r in ch.items():
        if r["ca"] is None:
            continue                       # CA 가 없는 잔기는 좌표 미해석
        keys.append(sk)
        ca.append(r["ca"])
        near.append(min_dists(r["atoms"], lxyz))
    ca = np.asarray(ca, float)
    near = np.asarray(near, float)
    N = len(keys)
    if N < k:
        return dict(complex=path.stem, skip="약한 쪽 잔기가 k 미만")

    true_m = near < cut
    if true_m.sum() < 3:
        return dict(complex=path.stem, skip="참 포켓 3개 미만")

    cen = ca[true_m].mean(0)
    d = np.linalg.norm(ca - cen, axis=1)

    in20 = d <= hi
    pool_near = (~true_m) & (d >= lo) & (d <= hi)

    # --- 무작위 k-집합 null --------------------------------------------------
    # (a) 해석적: 균등 무작위 k개가 모두 20 A 안에 들어갈 확률
    M = int(in20.sum())
    p_all_in = (math.comb(M, k) / math.comb(N, k)) if M >= k else 0.0
    # (b) 몬테카를로: 무작위 k-집합의 '가장 먼 잔기 거리' 분포 = 그림 1 가로축 위치
    rng = np.random.default_rng(seed)
    sub = rng.random((draws, N)).argsort(1)[:, :k]
    maxd = d[sub].max(1)
    ntrue = true_m[sub].sum(1)

    return dict(
        complex=path.stem, ligand=comp, weak_chain=ch[keys[0]]["auth_asym"],
        n_weak=N, n_true=int(true_m.sum()),
        frac_within_20=float(in20.mean()),
        n_pool_near=int(pool_near.sum()),
        p_random_k_all_within_20=float(p_all_in),
        random_maxd_median=float(np.median(maxd)),
        random_maxd_p05=float(np.percentile(maxd, 5)),
        random_precision=float(ntrue.mean() / k),
        site_radius=float(d[true_m].max()),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cif-dir", type=Path,
                    default=Path("data/MG-PDB & MGBench/cif_files/MGD"))
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--k", type=int, default=9)
    ap.add_argument("--hi", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-res", type=int, default=5,
                    help="폴리머 사슬 최소 잔기 수 (5 면 degron 펩타이드도 포함)")
    ap.add_argument("--out", type=Path, default=Path("data/random_null.json"))
    a = ap.parse_args()

    ids = a.ids or [p.stem for p in sorted(a.cif_dir.glob("*.cif"))]
    rows, skipped = [], []
    for cid in ids:
        p = a.cif_dir / (cid + ".cif")
        if not p.exists():
            skipped.append((cid, "파일 없음")); continue
        try:
            r = analyse(p, k=a.k, hi=a.hi, seed=a.seed, min_res=a.min_res)
        except Exception as e:                                   # noqa: BLE001
            skipped.append((cid, "예외: %s" % e)); continue
        if "skip" in r:
            skipped.append((cid, r["skip"]))
        else:
            rows.append(r)

    a.out.write_text(json.dumps(dict(rows=rows, skipped=skipped), indent=1),
                     encoding="utf-8")

    if not rows:
        print("분석된 복합체 없음"); return
    def med(f):
        return float(np.median([r[f] for r in rows]))
    print("복합체 %d 개 (건너뜀 %d)" % (len(rows), len(skipped)))
    print("  약한 쪽 잔기 수 중앙값        %.0f" % med("n_weak"))
    print("  참 접촉 잔기 수 중앙값        %.0f" % med("n_true"))
    print("  20 A 안 잔기 비율 중앙값      %.3f" % med("frac_within_20"))
    print("  8-20 A 껍질 크기 중앙값       %.0f" % med("n_pool_near"))
    print("  무작위 %d-집합이 전부 20 A 안 %.4f" % (a.k, med("p_random_k_all_within_20")))
    print("  무작위 %d-집합 최대거리 중앙값 %.1f A" % (a.k, med("random_maxd_median")))
    print("  무작위 %d-집합 최대거리 5퍼센타일 %.1f A" % (a.k, med("random_maxd_p05")))
    print("  무작위 집합 정밀도 중앙값     %.3f" % med("random_precision"))
    print("  참 부위 반경 중앙값           %.1f A" % med("site_radius"))
    print("->", a.out)


if __name__ == "__main__":
    main()

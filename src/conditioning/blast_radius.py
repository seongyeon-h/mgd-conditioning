#!/usr/bin/env python
"""결함의 파급 범위 — MGBench-88 전체에서 '사본 선택' 위험을 센다.

E-R0 결함의 뿌리는 **다중 복사본 등재에서 어느 사본끼리가 한 삼체 단위인가**를 판정하지
않는 것이다. 49개에 대해서는 파이프라인 기록(`pocket_side.jsonl`)이 있어 정답을 안다.
나머지 39개는 기록이 없으므로 **대리 지표**를 쓴다:

  위험 = 진짜 가교쌍이 알파벳순 첫 두 단백질 사슬이 아니다

먼저 이 대리 지표를 **정답을 아는 49개에서 검증**하고, 통과하면 39개에 적용한다.
검증 없이 39개에 갖다 붙이면 그것이야말로 이 프로젝트가 반복해 온 오류다.
"""
import io, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from build_ligand_arms import deposited_ligand
from random_null import build_chains, load_atoms

CIF = Path(r"C:/Users/Hwang/Desktop/황성연/aigen/data/MG-PDB & MGBench/cif_files/MGD")
BAD = set("8JYC 8JYE 8TBF 8TBG 8TBH 8TBI 8TBK 8TBM 8TBN 9BGH 9BHO 9BHP 9BHQ 9BI1 9BI2".split())


def risk(pdb, cut=8.0):
    """(진짜 가교쌍 auth 문자, 전체 단백질 사슬 수, 위험 여부)"""
    p = CIF / (pdb + ".cif")
    if not p.exists():
        return None
    dep = deposited_ligand(pdb)
    if dep is None:
        return None
    comp, names, lxyz = dep
    chains = build_chains(load_atoms(p), min_res=5)
    auth = {}
    for cid, ch in chains.items():
        keys = sorted(ch.keys(), key=lambda s: int(s))
        a = ch[keys[0]]["auth_asym"]
        n = sum(1 for sk in keys
                if np.sqrt(((np.asarray(ch[sk]["atoms"], float)[:, None, :]
                             - lxyz[None, :, :]) ** 2).sum(-1)).min() < cut)
        auth.setdefault(a, 0)
        auth[a] = max(auth[a], n)
    prot = sorted(auth)
    if len(prot) < 2:
        return None
    top2 = sorted(auth.items(), key=lambda kv: -kv[1])[:2]
    bridge = sorted(k for k, _ in top2)
    first2 = prot[:2]
    return comp, bridge, first2, len(prot), bridge != first2


rows = [json.loads(l) for l in io.open("data/_mg88_rows.jsonl", encoding="utf-8")]
ids = sorted({re.sub(r'^(MGBENCH|NEWPDB|MGD)_', '', r["complex_id"]).split("_")[0].upper()
              for r in rows})
known = set(json.load(io.open("data/_target_audit.json", encoding="utf-8"))[0].keys())
audited = {d["pdb"] for d in json.load(io.open("data/_target_audit.json", encoding="utf-8"))}

res = {}
for pdb in ids:
    r = risk(pdb)
    if r:
        res[pdb] = r

# 1단계 · 대리 지표를 정답을 아는 49개에서 검증
tp = fp = fn = tn = 0
for pdb in sorted(audited & set(res)):
    flagged = res[pdb][4]
    truth = pdb in BAD
    tp += flagged and truth; fp += flagged and not truth
    fn += (not flagged) and truth; tn += (not flagged) and not truth
print("=== 1단계 · 대리 지표 검증 (정답을 아는 %d개) ===" % len(audited & set(res)))
print("  적중 %d  오탐 %d  누락 %d  정상판정 %d" % (tp, fp, fn, tn))
ok = (fn == 0 and fp <= 2)
print("  판정: %s" % ("사용 가능" if ok else "🔴 사용 불가 — 39개로 확장하지 않는다"))

print("\n=== 2단계 · 나머지 %d개 ===" % len(set(res) - audited))
if ok:
    risky = [p for p in sorted(set(res) - audited) if res[p][4]]
    for p in risky:
        comp, br, f2, n, _ = res[p]
        print("  %-6s 글루 %-6s 진짜쌍 %s  첫두사슬 %s  단백질사슬 %d"
              % (p, comp, "".join(br), "".join(f2), n))
    print("\n위험 %d / %d" % (len(risky), len(set(res) - audited)))
else:
    print("  (건너뜀)")
print("\n등재 없음/파싱 실패: %d" % (len(ids) - len(res)))

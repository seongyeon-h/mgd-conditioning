#!/usr/bin/env python
"""E-R0 교차검증 — 49개 전부에 대해 파이프라인의 약한 쪽 포켓과 재구축 포켓을 나란히 놓는다.

E-R0 는 `pocket_side.jsonl`(파이프라인 기록)에 근거했다. 여기서는 **등재 구조만 보고**
독립적으로 다시 계산한다. 두 출처가 같은 16개를 지목하면 결함은 확정이고,
동시에 **코호트 F 가 정말 깨끗한지**도 같은 도구로 검증된다 --- 논문의 중심 주장이 F 위에 있다.
"""
import io, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_fixed_targets import true_pocket

rows = [json.loads(l) for l in io.open("data/pocket_side.jsonl", encoding="utf-8")]
out = []
for r in rows:
    pdb = r["cid"].split("_")[-1].upper()
    pipe_weak = min(r["nga"], r["ngb"])
    try:
        got = true_pocket(pdb)
    except Exception as e:                                   # noqa: BLE001
        out.append((pdb, pipe_weak, None, "오류 %s" % type(e).__name__)); continue
    if got is None:
        out.append((pdb, pipe_weak, None, "가교 리간드 없음")); continue
    comp, (n1, c1, s1, h1), (n2, c2, s2, h2) = got
    out.append((pdb, pipe_weak, min(len(h1), len(h2)), comp))

print("%-6s %-10s %-10s %-8s %s" % ("PDB", "파이프라인", "재구축", "글루", "판정"))
bad = []
for pdb, pw, tw, tag in out:
    if tw is None:
        print("%-6s %-10d %-10s %-8s %s" % (pdb, pw, "-", "-", tag)); continue
    flag = "🔴 결함" if (pw <= 3 and tw >= 7) else ("주의" if pw <= 3 else "정상")
    if flag.startswith("🔴"):
        bad.append(pdb)
    print("%-6s %-10d %-10d %-8s %s" % (pdb, pw, tw, tag, flag))
print("\n결함 판정 %d개:" % len(bad))
print(" ".join(sorted(bad)))
io.open("data/_target_audit.json", "w", encoding="utf-8").write(
    json.dumps([dict(pdb=p, pipe=pw, fixed=tw, glue=t) for p, pw, tw, t in out],
               ensure_ascii=False, indent=1))

# 논문 대기 수정안 — 결과 다 모인 뒤 한 번에 적용

> `paper/neurips_ai4science.tex` 는 아직 **건드리지 않았다**. 이 파일은 확정된 문안만 담는다.
> 근거는 `docs/residual_arm_log.md`(잔여 축)와 `docs/mg_axis_log.md`(MG 축).

---

## ✅ 필수 · 하나 — 코호트 R provenance 각주

**왜 필수인가.** 논문은 R 을 *"양쪽 사슬에 정답 포켓을 줘도 구제되지 않는 복합체"*로
**정의**한다(498행). 그런데 그 22개 중 **15개는 약한 쪽 포켓을 2~3잔기로 받았다** —
다중 사본 등재에서 파이프라인이 **글루가 실제로 가교하지 않는 사본**을 골랐기 때문이다.
재현하려는 독자가 데이터를 열면 그 2잔기를 본다. **정의와 데이터가 어긋나 있다.**

**중요**: 이것은 수치 오류가 **아니다**. 재구축 후 재실행해도 결론이 유지된다.
그러므로 각주는 논문을 **약화시키지 않고 오히려 정의를 증거 위에 세운다.**

### 삽입 지점
498행, `From here we address cohort \textbf{R}: ... does not rescue.` 의 문장 끝.

### 문안 (LaTeX, 그대로 붙일 수 있음)

```latex
\footnote{For fifteen of these twenty-two, the pocket supplied at build time was
computed from the wrong copy of a multi-copy deposit, leaving the weak side with
two or three residues rather than the intended contact shell. We rebuilt those
targets from the copy the glue actually bridges (weak side ten to thirteen
residues, every listed contact verified reachable at the asserted distance in the
deposit) and re-ran the arm. The pocket is honoured --- $72\%$ of asserted
contacts fall inside the ordered $6$\,\AA{}, median $4.3$\,\AA{} --- and the
outcome is unchanged: PPI $0/15$ at DockQ $0.041$, against $0.046$ for the
original pocket and $0.033$ unconstrained. The cohort's defining property
therefore holds on evidence rather than by construction.}
```

### 함께 확인한 것 (본문 수정 불필요)
논문이 보고한 수치는 **전부 재현**된다 — 포켓만 → 계면 **0/22**, 리간드 15.8 → 10.8 Å,
합치면 **12.3/22**, **MG 4/22**. 손댈 곳이 없다.

---

## ❌ 넣지 말 것 — 한때 권했다가 철회한 것들

1. **"MG 천장은 컨포머가 9/22 로 묶는다"** — 내가 잘못 쟀다. 그 하한은 *모델이 그때
   출력한 컨포머*로 잰 값이고, 캐시 컨포머로 재면 R 에서도 **19/21 이 2 Å 아래**다.
   → `residual_arm_log.md` 31절. **넣었으면 논문에 오류를 심었다.**
2. **MG 축 전체(도달가능성·앵커·열화)** — 다른 집합(MGBench-88)이고 **오라클 팔**이다.
   8쪽 워크샵 논문에 반쯤 넣으면 둘 다 약해진다. **다음 원고 재료.**
3. **도달가능성 축의 오라클 best-of-10 대조군** — 논문의 현재 대조군보다 가혹하다.
   자진 도입하면 *"다른 데서도 best-of-N 과 비교하라"*가 따라온다. 넣지 말 것.

---

## ⏸ 결과 대기 중 — 나중에 판단

- 열화 실험(`k1`/`far`/`w10`) 결과 → **논문에는 안 들어간다**. 다음 원고의 방향만 정한다
- `m88a` 씨드 복제 → 마찬가지. 단 **복제 없이는 MG 축을 findings 로 쓸 수 없다**

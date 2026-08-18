# Pre-registered decision rules

Decision rules were written into the generating code and the run log **before the
corresponding numbers existed**, including the conditions under which we would have to
retract a preceding claim. This file lists them and whether they fired.

---

## Phase 3 — supply

**Bridging verdict.** If `both > one > none` holds, attribute the effect to *bridging*
rather than to pocket information as such.
→ Held (22 > 11 > 2).

**Predictor verdict.** If top-3 precision falls between the earlier probe (0.111) and
the required bar, report it as a quantified partial result and **do not present it as a
win**.
→ **Fired** (0.333).

**Zero-correct control.** If that arm exceeds 5/20, the retraction we had just made is
itself wrong and must be reported as such.
→ **Fired** (17/20). This forced the reinterpretation of the central section.

**Locality filter.** Pass condition ≥ 15/22.
→ Passed (20/22).

**Seed replication (H1–H4).** Fixed before the new seeds ran. The pass condition for H3
was a mean margin ≥ +4 and the observed mean is **+4.0** — a pass at the boundary,
reported as such. The interface-axis margin was pre-declared as noise *regardless of
outcome*.
→ H1–H4 pass; the new seeds returned 0 and 0 on the interface axis, and the claim was
not made.

**EXP-20 branch.** `both ≥ 10/50` → the bridging mechanism survives and this set is
missing *both* sides. `both ≤ 5/50` → the mechanism does not apply here and a different
diagnosis is needed.
→ The second branch **fired** (5/50).

---

## Phase 4 — the residual failures

**Cofactor verdict (EXP-21).**

- `a1` (composition only) ≥ 4/15 → the deficit is input chemistry.
- `a1` < 2 **and** `a2` (composition + pocket) ≥ 6 → composition is a *precondition* for
  the pocket constraint.
- Both low → this stratum fails for another reason; move to the contact channel.

→ **The third branch fired** (both 0).

*Gate, run first:* if the added nucleotide does not seat at the P-loop, composition has
not been repaired and the remaining seeds are not spent.
→ Passed (15/15 seated, median 0.3 Å from the deposited position).

**Contact-channel verdict (EXP-22).** The primary readout was declared to be
**constraint satisfaction**, which needs no ground truth.

- satisfaction rises, DockQ rises → the channel was merely weak.
- satisfaction rises, DockQ at floor, **with** clashes or fold damage → excessive force;
  relax the threshold.
- satisfaction rises, DockQ at floor, **without** damage → the information is
  insufficient; change the pairs, not the force.
- satisfaction does not rise → the potential never reaches this path; stop and read the
  code.

→ The force-only arm left satisfaction at 0.00 and we recorded the fourth verdict — then
**corrected it** after instrumenting a live run showed the potential executing normally
(750 calls, 212 atom pairs, 3 union groups, threshold 6.0 Å). The cause is insufficient
force. The correction is stated in the paper and in `corrections.md`.

**Supplier requirements (EXP-23).** Declared before running: if displacing pair residues
by 10–20 Å (leaving zero true contacts) retains ≥ 60% of the ground-truth arm, the region
law reproduces on a second channel and may be stated for the conditioning interface in
general; below that, it must be narrowed to proximity constraints.
→ Retained **5%**. The claim was narrowed accordingly.

---

## Reporting conventions these rules imply

- A pass **at the boundary** is reported as a pass at the boundary, with the per-seed
  values printed.
- A claim pre-declared as noise is not made even when the sign is favourable.
- The primary readout is chosen for being computable **without ground truth** wherever
  possible, so it can gate an experiment before scoring and evaluate a supplier directly.

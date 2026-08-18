# Corrections

Errors found in our own measurements, and the propositions they retracted. This file
exists because five of them produced **exactly the value our preferred hypothesis
predicted**, which is the failure mode that does not announce itself.

The rule we adopted, stated once: **if a negative control returns the number your
hypothesis predicts, verify that it failed for the reason you think.**

---

## Silent failures that mimicked the expected answer

1. **A swallowed exception faked a biological negative.**
   A pairwise aligner built with a nucleotide scoring preset raised on every protein
   input; the surrounding handler returned identity `0.000`. The output read as a clean
   "no matching chain".

2. **NaN coordinates faked a negative control.**
   Unresolved residues carry NaN coordinates. These propagated into geometric features,
   drove training to a NaN loss, and the reported precision then equalled the random
   floor *exactly* — which is what the "graze, not pocket" hypothesis predicts. Only
   after imputation did the control become meaningful, and it then agreed for the right
   reason.

3. **A metric saturated at the floor faked agreement.**
   "The two samples agree to |ΔDockQ| 0.006" conflated *both samples being equally
   wrong* with *the samples being the same structure*. Measured in Å they differ by
   3.57, and one pair of samples from the same run reads DockQ 0.84 against 0.03.

4. **A diagnostic counter described an operation the code was not performing.**
   The locality filter logged a "dropped by radius" count that its back-filling scan
   makes ≈0 regardless of how many residues the radius rejected. Read literally it said
   the filter changed nothing, while the same arm moved 5/22 → 20/22. That contradiction
   was the only reason the discrepancy was investigated. The counter was wrong; the arm
   was sound.

5. **A fold-quality tool paired chains by identifier.**
   `fold_quality.py` matched deposited and predicted chains by chain **ID**. Where a
   deposition holds several copies, or orders chains differently, it compared different
   proteins. This manufactured a stratum — "more than half the residual failures cannot
   even fold their individual chains" — that supported our preferred explanation. Paired
   by **sequence**, only 3 of 26 misfold.
   **The diagnostic is alignment coverage: anything below 1.00 means the pairing is
   wrong.** Fixed in this repository; the column is printed by default.

---

## The locality filter's coordinate source

The first implementation computed its distances from the deposited structure's
coordinates rather than from a prediction, so describing it as "using no ground truth"
was **incorrect as written**: no ground-truth *labels* entered the selection, but
ground-truth *geometry* did.

Because the quantity is an intra-chain distance on a single chain — a monomer-fold
property independent of the assembly — substituting the model's own predicted fold was
expected to be harmless. We verified rather than assumed it: the rebuilt filter
(`build_locality_filter_pred.py`) selects an identical residue set in 19 of 22
complexes, median Jaccard 1.000.

---

## Retracted propositions

| # | Claim | Why it fell |
|---|---|---|
| i | "The constraint has a precision cliff at 0.80" | The controlled sweep saturated in all 12 cells. |
| ii | "About three correct residues are required" | Zero correct residues scored 17/20. |
| iii | "Run-to-run variance comes from batch composition and padding" | Byte-identical shards diverged. |
| iv | "A trained axis improves the benchmark" | Three-seed replication: worse, 3/3, both metrics. |
| v | "A retrieved patch should be ranked and truncated" | Inverted at the structure level — the flat patch beats its own top-3. |
| vi | "The learned predictor is at chance on novel proteins" | Rested on n=6; on n=52 it reaches 6.1× over floor. A sample-size artefact, not leakage. |
| vii | "The residual failures fail at the level of individual folds" | The chain-pairing bug above. |
| viii | "The residual failures were never given the pocket oracle" | Those depositions carry several ligands, and our verification code selected a **cofactor** pocket instead of the glue's on one chain. The oracle was correct. |
| ix | "The contact constraint is ignored because the potential never reaches this path" | Instrumented during a live run, the potential executes correctly (750 calls, 212 atom pairs, 3 union groups). The cause is **insufficient force**. |
| x | "The region law is a property of the conditioning interface in general" | It does not reproduce on a second channel. Now stated only for proximity constraints. |

---

## Two pre-registered conditions that fired against us

Recorded here because they are the counterweight to the list above.

- **The zero-correct control.** We had pre-declared that if that arm exceeded 5/20, the
  retraction we had just made was itself wrong and had to be reported as such. It scored
  **17/20**, and forced the reinterpretation that became the paper's central section.
- **The interface-axis margin.** Pre-declared as noise *regardless of outcome*. The new
  seeds returned 0 and 0, and the claim was not made.

---

## A note on multi-copy depositions

Three of the errors above trace to the same root: an asymmetric unit that holds several
copies of the assembly, several ligand entities, or both. Anything that maps a
prediction onto a deposited structure must

1. pair chains by **sequence**, never by identifier, and report the coverage;
2. select the ligand by **identity** (CCD code, or heavy-atom count and element
   composition from the input SMILES), never by "biggest" or "closest"; and
3. try every copy assignment and keep the best, because the biologically meaningful pair
   is not always the first one.

`score_pilot.py` does all three. `fold_quality.py` did not, and that is correction 5.

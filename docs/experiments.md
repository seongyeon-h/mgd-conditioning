# Experiment index

Every experiment that produced a number in the paper, its question, and its verdict.
Experiments are listed in the order they were run; the numbering is the project's own.

## Phase 1 — Where does the failure live?

| ID | Question | Verdict |
|---|---|---|
| EXP-01 | Does paired MSA help molecular glue prediction? | No. Median Δfnat 0.000 → unpaired only. |
| EXP-02 | How badly does a frozen Boltz-2 do on MGD? | MGD 27% vs membrane 64% / other 80%. |
| EXP-03 | Must the trunk be cached? | Trunk is 96% of a step → caching mandatory. |
| EXP-04 | When does the failure happen? | Pretraining exposure + complex size, two factors. |
| EXP-05 | Is a sample selector worth it? | Spread 0.016 → the "after" axis is not where the failure is. |
| **EXP-06** | **Is the pair representation wrong, or the decoder?** | **The representation. 56 of 56 decoder failures already have a wrong `z`.** |
| EXP-07 | Does `z` know where the glue binds? | Only partially, and asymmetrically. |
| EXP-08 | Same protein pair, different glue → different pose? | 92.7% identical → within-pair contrastive learning is dead. |

## Phase 2 — Can training fix it? (a powered negative)

| ID | Question | Verdict |
|---|---|---|
| EXP-09 | How many Pairformer blocks? | 1 / 2 / 4 indistinguishable → 1 block. |
| EXP-10 | Does more data and pair diversity generalise? | Memorisation disappears, ceiling does not move. |
| EXP-11 | Move the main loss to diffusion? | Gain exists **only at the training crop** and inverts at inference size. |
| EXP-12 | Supervise the glue pocket directly? | Missed its pre-registered gate (+0.033 vs +0.05). |
| EXP-13 | Crop matching and LoRA | The crop claim was a four-way confound; schedule-matched replication is null. |
| **EXP-15** | **Is LoRA's advantage larger than seed noise?** | **No — it is reproducibly *worse*, 3/3 seeds, both dev metrics. Our best number is retracted as noise.** |

## Phase 3 — What is actually missing?

| ID | Question | Verdict |
|---|---|---|
| **EXP-14** | Can a dead interface block be synthesised from a live pocket block? | **With ground-truth pockets, yes** (PPI 2→22/47). With predicted pockets, null — the pocket channel is one-sided. **Filling the weak side alone reproduces the oracle** (0→20/20). |
| EXP-16 | How accurate must a supplier be? | 🔴 All 12 cells saturate — the 0.80 requirement never existed. **Zero correct residues scores 17/20.** |
| EXP-17 | Where does run-to-run variance come from? | The **diffusion seed**. Batch/padding hypothesis refuted by byte-identical shards diverging. |
| EXP-18 | Where do we source the missing quantity? | It is an **annotation, not a prediction target** — one deposited donor gives precision@3 1.000. ⭐ A 12 Å locality filter takes a failing predictor 5/22 → 20/22. |
| EXP-19 | The headline table ran on one seed. | All four pre-registrations **pass**. 🔴 The 22 split into 20 supported + 2 novel, and every supplier fails outright on the novel two. |
| EXP-20 | Does the region claim generalise beyond one family? | **The two claims come apart.** Region ordering holds on 50 unseen complexes; supply rescues only 5/50. |

## Phase 4 — The residual failures, channel by channel

These four target the 26 complexes that a ground-truth pocket on **both** chains does
not rescue.

| ID | Question | Verdict |
|---|---|---|
| **EXP-21** | Is the deficit input chemical composition? | **Mechanism yes, outcome no.** Restoring the missing nucleotide takes switch I 3.69 → **0.84 Å** across three seeds while the control region stays fixed — and rescues **0/15**. A 3-line P-loop rule matches the oracle, so this channel's supplier costs nothing. |
| **EXP-22** | Can the ignored contact channel be enforced? | ⭐ **1 → 12.3/22, no training.** `force` alone and 6→8 Å relaxation are both inert (and cause no damage). What works is **20 pairs** and **sampler strengthening**, which are complementary. 🔴 The constraint-free control equals baseline, so the gain is the channel's. |
| **EXP-23** | Does the region law hold on a second channel? | 🔴 **No.** Zero true contacts → 13 → 0.7. **Location travels as a region; orientation does not.** Count saturates at 10 pairs; dispersion is worth +2.0; feeding back the model's own prediction gives 0.3 ⇒ the gain is **content, not the act**. |
| **EXP-24** | Does conditioning transfer to compound selection? | **No.** The frozen model already separates true partners from cross-paired compounds at `ligand_iptm` AUC 0.646; conditioning moves it +0.053 [−0.109, 0.217]. Structural signals are at chance in both arms. |

## Conventions these experiments established

1. **Structure-level rates are reported over ≥3 diffusion seeds**, with the spread
   (max−min) printed alongside. Single-seed comparisons are unreliable exactly at the
   decision boundary.
2. **Every effect is reported with its denominator** — the spread across arms at one
   seed next to the spread across seeds within one arm.
3. **Stratify before pooling.** The 22 complexes of the supplier comparison were 20 with
   training-pool identity 1.000 and 2 with 0.273; reporting them together misleads.
4. **Constraint satisfaction is the primary readout** for conditioning experiments. It
   needs no ground truth, so it gates an experiment before scoring and evaluates a
   supplier directly.
5. **A conditioning experiment needs a constraint-free control.** Turning on a sampler
   mixes the sampler's own effect with the channel's; the control must sit at baseline
   for the conclusion to hold.
6. **Place a feedback control.** Returning the model's own prediction as a constraint
   separates "information helped" from "constraining helped".
7. **Oracle and supplier share the selection routine.** One farthest-point sampler used
   on both sides means the difference between them is the information source, not the
   algorithm.

# Conditioning, Not Training

**What the input interface of a frozen co-folding model actually requires.**

Code and paper for our study of molecular glue ternary complex prediction with a
**frozen** Boltz-2 backbone. No weight is ever updated. The question we ask of each
conditioning channel the backbone already exposes is not *how hard can we push it*
but **what does it require of whatever supplies it** — a question the literature
leaves open, because site conditioning is always evaluated with ground-truth sites.

> **Headline.** On the hardest stratum of MGBench-88 — the failures a ground-truth
> pocket does *not* rescue — combining pocket and enforced contact constraints takes
> interface accuracy from **1/22 to 12.3/22** across three seeds with **no training**.
> A control that enables the same sampler strengthening with *no constraint* is
> indistinguishable from baseline, so the gain belongs to the channel.

---

## The result in one table

Each conditioning channel makes a different demand of its supplier. This table is the
deliverable; the rest of the repository is how we measured it.

| channel | what it requires | what it does **not** require |
|---|---|---|
| **pocket constraint** | the correct **face** (a ~20 Å region) | residue-level precision — a constraint with **zero** correct residues still scores 17/20 |
| **contact constraint** | **residue-level accuracy**, ~10 pairs, dispersed | the whole interface; a tight distance threshold (6→8 Å is inert) |
| **input composition** | chemical knowledge readable from sequence (a 3-line rule) | ground-truth structure — but it repairs only the freedom it governs, and builds no assembly |

**Location can be communicated as a region; orientation cannot.** The region law that
makes pocket conditioning cheap to supply does **not** transfer to the contact channel:
displacing contact-pair residues by 10–20 Å leaves five percent of the ground-truth
result. A pocket constraint is a one-sided *positional* claim, and position admits a
regional approximation; a contact constraint is a pairwise *directional* claim, and
changing which residues they are changes the orientation being asserted.

The two channels also carry different degrees of freedom. Pocket alone pulls the ligand
in (15.8 → 10.8 Å) while the interface stays at 0/22; contacts alone build the interface
(7/22) while the ligand does not move. Only together do both.

---

## Repository layout

```
paper/                     the manuscript (Korean and English), CVPR style
  interim_en.pdf           compiled manuscript — start here
  interim_ko.pdf           Korean version (body + one extra appendix, a claim/experiment map)
  interim_en.tex           source
  interim_ko.tex
  refs.bib
  styles/                  cvpr.sty, ieee.bst, … (move to the project root in Overleaf)

src/conditioning/          ★ the core — constraint construction and evaluation
  build_oracle_yaml.py         ground-truth pocket oracles (floor and ceiling)
  build_both_arm.py            pocket on both chains — the bridging test
  build_bracket_general.py     controlled degradation of pocket precision
  build_locality_filter_pred.py  the 12 Å spatial-coherence filter, from predicted coords
  build_cofactor_arm.py        input chemical composition (P-loop rule → nucleotide)
  build_force_arm.py           contact constraints as diffusion potentials
  build_force_escalation.py    pair count / distance relaxation / sampler strengthening
  build_ec_arms.py             supplier requirements: count · accuracy · dispersion
  build_triage.py              compound discrimination (true partner vs cross-paired)
  score_pilot.py               DockQ / fnat / ligand RMSD scorer
  ligand_rmsd.py               symmetry-corrected ligand RMSD via RDKit graph matching
  fold_quality.py              per-chain fold accuracy  ⚠️ see Corrections
  switch_quality.py            per-region RMSD (switch I / II vs a control region)
  check_force_effect.py        constraint satisfaction — computed without ground truth
  analyse_*.py                 per-experiment analyses
  probe_*.py                   frozen distogram-head probes on the pair representation

src/training/              the training axis, reported as a powered negative result
  mgd_module1.py, train_module1.py   gated residual adapter + diffusion LoRA
  prep_targets.py, build_processed.py, fill_gt_coords.py   supervision targets
  probe_weakside_pocket.py, homolog_audit_newset.py        probes and leakage audit

src/msa/                   unpaired MSA collection (pairing measured null)

scripts/                   experiment runners, one per arm chain
  run_arm.sh               generic arm runner (GPU guard is free-VRAM based)
  run_cof.sh   → EXP-21    cofactor, with an automatic seating gate
  run_frc*.sh  → EXP-22    contact channel, five escalation stages
  run_ec*.sh   → EXP-23    supplier requirements
  run_tri.sh   → EXP-24    compound discrimination

docs/
  experiments.md           every experiment, its question, and its verdict
  preregistration.md       decision rules, written before the numbers existed
  corrections.md           our own measurement errors and retracted claims
  reproduce.md             how to obtain the inputs and re-run an arm
```

**No data is committed.** Deposited structures come from the RCSB PDB and MSAs are
regenerated from ColabFold; `docs/reproduce.md` gives the exact procedure.

**Every path is relative to the repository root.** Shell scripts resolve the root from
their own location, so they run correctly from anywhere. The backbone is expected at
`checkpoints/` and can be moved with two environment variables:

```bash
export BOLTZ_CKPT=/path/to/boltz2_conf.ckpt   # default: checkpoints/boltz2_conf.ckpt
export BOLTZ_CACHE=/path/to/boltz_cache       # default: checkpoints/
```

Inputs are read from `data/` and outputs written beside them; override with `--rows` and
`--out` on any script.

---

## What is here that is not usually here

**Pre-registered decision rules.** Every headline experiment fixed its verdict
conditions in the generating code before the numbers existed, including the conditions
under which we would have to retract a preceding claim. Two of those fired against us,
and one forced a reinterpretation of the paper's central section. See
`docs/preregistration.md`.

**A corrections appendix.** Five silent numerical failures each produced *exactly the
value our preferred hypothesis predicted* — a swallowed exception that read as a clean
biological negative, NaN coordinates that put a control precisely at the random floor, a
metric saturated at the floor that read as agreement between samples, a diagnostic
counter describing an operation the code was not performing, and a fold-quality tool
that paired chains by identifier and so compared different proteins. Ten propositions
were retracted. See `docs/corrections.md`.

The rule we adopted: **if a negative control returns the number your hypothesis
predicts, check that it failed for the reason you think.**

**Ground-truth-free readouts.** Constraint satisfaction — whether the model actually
placed what it was told to place — needs no deposited structure, so it can gate an
experiment before scoring and can evaluate a supplier directly. It is what revealed that
the pocket channel is *obeyed yet degenerate* (0.91 satisfaction, wrong structure) while
the contact channel was *ignored outright* (0.00, pairs 18 Å apart when ordered to 6 Å).

---

## Scope and limits

- **The benchmark is smaller than it looks.** MGBench-88 is 40 protein-pair systems, not
  88 independent complexes, and two systems are half the rows. Row-weighted median DockQ
  is 0.508 against 0.298 system-weighted. The paired-design minimum detectable effect is
  **+0.028 DockQ**, larger than most effects reported in this area.
- **The oracle arms are oracles.** The 12.3/22 result supplies ~20 ground-truth contact
  pairs — effectively the interface. It establishes that the channel *can carry the
  deficit*, not a usable method. No supplier we have meets the residue-level requirement;
  feeding the model its own predicted interface back is worthless (0.3/22).
- **Ligand placement does not follow.** The MG metric (ligand RMSD < 2 Å) is pinned at
  4/22 in **every** conditioning arm. The interface forms; the glue does not find its seat.
- **Conditioning does not rank compounds.** A frozen model already separates true partners
  from cross-paired compounds at `ligand_iptm` AUC 0.646, and conditioning does not move
  it (+0.053, interval spanning zero). Conditioning solves the structure problem, not the
  compound problem.
- **The training axis is negative.** Five objectives over the pair representation and a
  low-rank adaptation inside the decoder all fail to clear the minimum detectable effect,
  and a three-seed replication retracts our own best number as noise. This is reported,
  not hidden — it is what motivates the conditioning thesis.

---

## Reproducing a result

The fastest meaningful check is the contact-channel escalation, which needs only a
Boltz-2 checkpoint, the MGBench inputs, and about two GPU-hours:

```bash
python src/conditioning/build_force_arm.py          # 3 GT pairs, force on
python src/conditioning/build_force_escalation.py   # 20 pairs / 8 Å / steering
python src/conditioning/build_b7.py                 # pocket + 20 pairs
bash scripts/run_frc.sh                             # runs, flattens, scores
python src/conditioning/analyse_frc.py
```

`docs/reproduce.md` covers input construction and the other experiment chains.

---

## Citation

See `CITATION.cff`. Released under the MIT License.

---

**Team e-glue** · MODULABS AI bootcamp final project with AIGEN SCIENCE, 2026.

# Reproducing

## What you need

| | |
|---|---|
| backbone | Boltz-2 (`boltz2_conf.ckpt`) plus its CCD cache (`mols/`) |
| hardware | one A100-class GPU. The steering arms use 3 particles and cost about 3× |
| structures | the deposited mmCIF files, from the RCSB PDB |
| MSAs | unpaired a3m. Pairing was measured null (EXP-01) and is not needed |

**No data is committed to this repository.** Everything below regenerates from public
sources.

## Inputs

1. **Structures.** Fetch the mmCIF for each benchmark PDB id from the RCSB PDB.
2. **MSAs.** `src/msa/make_msa.py` submits sequences to the ColabFold API in batches and
   writes one a3m per unique sequence. Roughly 8k sequences took a day of wall clock;
   there is no GPU cost.
3. **Input records.** `src/conditioning/build_cache_list.py` assembles the per-complex
   record — sequences, MSA paths, ligand SMILES, deposited structure path — that every
   later script reads. `src/conditioning/interface_filter.py` applies the interface
   quality tags.
4. **Supervision targets** (only for the training axis): `src/training/prep_targets.py`
   and `fill_gt_coords.py` write per-complex `.npz` holding token coordinates, masks and
   ligand-nearest distances.

## Inference conventions, held fixed everywhere

Templates off, 200 sampling steps, 3 recycling iterations, 2 diffusion samples, and an
**explicit `--seed`**. Passing the seed is not optional: without it, identical inputs
flip PPI on 2 of 4 complexes (EXP-17). Structure-level rates are reported over seeds 17,
7 and 8 with the spread printed.

The scorer takes the better of the two samples by DockQ, which is optimistic relative to
a true top-1 by roughly 6 points. Every arm and every baseline is scored the same way, so
comparisons hold; absolute numbers should be read with that in mind, and
`--model-index 0` gives the top-1 variant.

## The fastest meaningful check — the contact channel (EXP-22)

```bash
python src/conditioning/build_force_arm.py          # 3 GT pairs, force on
python src/conditioning/build_force_escalation.py   # 20 pairs / 8 A relaxed / steering
python src/conditioning/build_b7.py                 # pocket + 20 pairs
bash scripts/run_frc.sh                             # predict, flatten, score
python src/conditioning/analyse_frc.py
```

Expected, on the 22 residual failures over three seeds: unconstrained 1, ground-truth
pocket 0, three forced pairs 2, **pocket + 20 pairs + steering 12.3**, and the
constraint-free control 0.7.

The control matters more than the headline. If `b0p` does not sit at baseline, the
sampler is doing the work and the result does not mean what it appears to.

## Supplier requirements (EXP-23)

```bash
python src/conditioning/build_ec_arms.py
bash scripts/run_ec.sh && bash scripts/run_ec2.sh
python src/conditioning/analyse_ec.py
```

`farthest_point_sampling()` in `build_ec_arms.py` is deliberately shared between the
oracle arms and the ground-truth-free supplier, so the difference between them is the
information source and not the selection rule.

## Cofactor (EXP-21) and compound discrimination (EXP-24)

```bash
python src/conditioning/build_cofactor_arm.py && bash scripts/run_cof.sh
python src/conditioning/analyse_cof.py
python src/conditioning/switch_quality.py --seed 17

python src/conditioning/build_triage.py && bash scripts/run_tri.sh
python src/conditioning/analyse_triage.py
```

`run_cof.sh` carries an automatic gate: if the added nucleotide does not seat at the
P-loop, it stops rather than spending the remaining seeds.

## Adapting paths

Scripts carry the cluster paths the experiments actually ran on — they are a record of
what was executed. Change `--rows`, `--out`, and the checkpoint path in
`scripts/run_arm.sh` for your own layout. `run_arm.sh` selects GPUs by **free VRAM**
(`FREE_MIN_MIB`, default 45 GB) rather than by process ownership, because a shared
cluster may run other jobs under the same account.

## Two traps worth repeating

- **Pair chains by sequence, never by chain identifier**, and check the alignment
  coverage. Multi-copy depositions otherwise compare different proteins — see
  `corrections.md`.
- **Select the ligand by identity**, not by size or proximity. These depositions carry
  cofactors and crystallisation additives alongside the glue.

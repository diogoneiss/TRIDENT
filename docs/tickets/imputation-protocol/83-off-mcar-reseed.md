# 83 · E194: does E192's `kr-vs-kp` call repeat on its own gap draw under E193's seeds?

T70's follow-up (T71). The user's go: 2026-11-30 ("vamos no 1"). Pre-registered 2026-11-30 10:43 GMT-3; no cell run before
this commit.

## Why

E192 ([ticket 81](81-off-mcar-utility.md)) read, on one gap draw of `kr-vs-kp` and seeds 3141/5926/8979, that the
fill's gain over the gaps left missing is lower under MAR than under the matched control: D = −0.0068
[−0.0126, −0.0010], fragile. E193 ([ticket 82](82-off-mcar-draws.md)) read the opposite sign on three new draws and
seeds 1618/3398/8749: +0.0071 [+0.0035, +0.0108], fragile. The draw and the seeds changed together, so E192's sign
may belong to its draw or to its seeds. This study runs E192's draw on E193's seeds.

## Design and rule

- **Variants:** E192's six `kr-vs-kp` variants, `kr-vs-kp_marf_<pp>nan` and its control `kr-vs-kp_marfctl_<pp>nan`
  at 20, 40 and 60nan: the files E192 trained on (written 2026-11-03 15:18 GMT-3, before E192; sha1 below).
- **Arm and seeds:** the imputation default (arm K), seeds 1618/3398/8749 (E193's), five folds: 18 runs. By the
  store, these seeds have never run on these six variants. A seed sets the folds as well as the training, so
  "seeds" below means both.
- **Configuration:** E192's (`off_mcar_reseed_run.py --check`, run before the launch: the three controls pinned to
  their sibling's; the gate requires every finished run's hyperparameters to equal those of E192's run of the same
  variant).
- **Downstream read:** E192's, unchanged (E189's forest and seven tables, macro-F1 on the test fold, CPU, from the
  fold ledgers).
- **Primary:** E192's per-table call, unchanged. D = [F1(K) − F1(missing)] on the MAR variants minus the same on
  their controls, each side pooled over the three levels per (seed, fold): 15 replicates on the same test rows on
  both sides. Called by `report_common.verdict` with a margin of 0.01 macro-F1 on the plain 95% t interval:
  - **repeated on new seeds** when the interval lies below zero with every seed's mean below zero. Then E192's
    sign held on its draw under two disjoint sets of seeds, and with E193 the record reads: on `kr-vs-kp` the sign
    of D differs between gap draws.
  - **reversed on new seeds** when the interval lies above zero with every seed agreeing. Then E192's call did not
    survive new seeds on its own draw.
  - **not repeated: equivalent** when neither holds and the interval lies within ±0.01, and **not settled**
    otherwise. In both, the draw and the seeds stay unseparated and the record says so.
  - "Repeated" and "reversed" are marked fragile when the interval corrected for fold dependence includes zero,
    and "smaller than the margin" when the plain interval lies within ±0.01.
- **What the thresholds allow:** E192's half-width on these three pairs was 0.0058. "Repeated" then needs D below
  about −0.006 and "equivalent" needs |D| under about 0.004. An effect of E192's own size would be called little
  better than half the time, and E192's estimate was the selected one of three tables, so "not settled" is a likely
  return even if the sign is the draw's.
- **Beside, across studies, no call (decided before the first cell).** These reuse cells read before this study,
  so they carry intervals and no call of the study's:
  - E192's `kr-vs-kp` cells on its own seeds next to the new ones: other folds, so two lines side by side, no
    difference taken.
  - E192's draw minus E193's draws 2 to 4, paired by (seed, fold) on the same test rows (the reader asserts the
    fold signatures match across the two studies).
  - The four draws on these seeds, twelve pairs.
- **Beside, inside the study, no call of the study's:** each level's own D; per mechanism the seven tables'
  levels, E192's contrasts, F1(K) − F1(naive) and E189's rule for the flags; the other contrasts under MAR minus
  the control; logistic regression on the primary's contrast; the imputation side per variant.
- **Expectation, written before the first cell:** D is negative and smaller in size than E192's (between −0.0068
  and 0). Inside each study the three seeds agreed closely (E192: −0.0067, −0.0057, −0.0080; E193: +0.0065,
  +0.0079, +0.0070), which points at the draw rather than the seeds. I do not predict whether the rule calls it.
  The paired difference from draws 2 to 4 is negative.
- **What this cannot say:**
  - It is about one draw under two sets of seeds: nothing about MAR in general, other slopes or other tables.
  - "No MAR effect on `kr-vs-kp`" stays unclaimed: no margin is registered for it, and the four-draw line reuses
    cells already read.
  - "Repeated" does not say why draws differ: a draw changes the driver columns, the gap positions and the
    control at once.
  - One untuned forest.
- **What follows:** no default change and no ADR either way.
- **Read once, only with all 18 cells computed and the queues ended,** by
  `uv run --python 3.11 python -B scripts/experiments/off_mcar_reseed.py --tally`, which refuses a partial set, a
  failed gate, a cell computed before its run's last fold ledger, a pair whose test folds differ, folds that are
  not E193's, and E192's or E193's cells not giving the D their tickets record. The reader was written before the
  first cell, and its whole report but the imputation side was run on fabricated cells of the real names
  (`--selftest`: MAR lowers, raises, neither).

## Prior looks

- **E192's and E193's reads** are the reason for this study; every number of them was seen.
- **Their cells through this reader** (`off_mcar_reseed.py --prior`, 2026-11-30, before this commit): it
  reproduces the two recorded lines. Unedited:

```
- E192's draw on E192's seeds: -0.0068 [-0.0126, -0.0010] (NB [-0.0202, +0.0066]), by seed -0.0067, -0.0057, -0.0080
- draws 2 to 4 on E193's seeds: +0.0071 [+0.0035, +0.0108] (NB [-0.0013, +0.0156]), by seed +0.0065, +0.0079, +0.0070
```

- **The store was listed for the seeds already run on the six variants:** 3141, 5926 and 8979 on all six; 404, 505
  and 606 at 20 and 60nan; 13, 42, 7, 5151, 6262 and 7373 on `kr-vs-kp_marf_60nan`. None of 1618, 3398, 8749.
- **The draw's files** (sha1, `datasets/processed_datasets/kr-vs-kp/`, all written 2026-11-03 15:18 GMT-3):

```
a17288b4528983c07e1f22dd3f94e1c01c65be39  kr-vs-kp_marf_20nan.csv
ed8a688ecf571ae4626000adfaf0471b422816a9  kr-vs-kp_marf_40nan.csv
40869b21e4fad4a733d10c4915731d1ed01ab526  kr-vs-kp_marf_60nan.csv
e72df3c847d0b6f7d8bd6a6e0965f55f2d00eddd  kr-vs-kp_marfctl_20nan.csv
d72bdad8e9b2e28ec206c56871bec320b94ed70f  kr-vs-kp_marfctl_40nan.csv
d49f16ddb789f827ce2bbf1f75fda20e9c086dbe  kr-vs-kp_marfctl_60nan.csv
```

- **No model has been trained on these variants with these seeds,** and no downstream score computed on them.

## Run

- Runner `scripts/experiments/off_mcar_reseed_run.py` through `c15_queue.sh`, four queues on gorgona8 (medusa1 runs
  nothing), 2 threads a cell. State directory `/scratch2/diogoneiss/trident-2026-11-30-off-mcar-reseed`. Tracked in
  MLflow on the leader, `experiment = off-mcar-reseed-2026-11-30`. About 2 h: 18 cells dealt 5, 5, 4 and 4 at the
  measured 23 minutes a `kr-vs-kp` cell with four at once.
- The downstream cells are computed on the CPU as runs finish (`off_mcar_reseed.py --jobs`), and no F1 is looked
  at before the tally. The gate runs once, at the end, before the read and inside it.
- A cell that fails is rerun and the failure recorded here.

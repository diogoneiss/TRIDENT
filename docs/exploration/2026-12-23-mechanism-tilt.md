# B2 with a missingness model (the tilt)

Exploration (no ticket, ADR or log entry), opened by the user on 2026-12-23 after E261: under deterministic censoring B2
fell behind `bar` and TabPFN v2, while not-MIWAE, which models why a cell is missing, had the lower mean on 5 of 8 variants.
Only exploration tables are used here; E261's tables are confirmation tables and steer nothing.

**Idea.** B2 is left as trained. Its fill estimates E[x_j | rest, observed]. Under not-MIWAE's own mechanism (each column's
gaps follow a logistic of its own value) and a normal residual, the hidden value's mean is B2's fill plus `w_j v_j`: `w_j` is
the slope of a logistic regression of "is j missing" on B2's own prediction of j, `v_j` B2's squared error on observed cells
hidden from it, both on the validation rows. No truth of a gap is read, nothing is retrained, and `w_j` is near 0 under MCAR.
Code: `scripts/explore/tilt_cell.py` (`selftest` checks the formula on data drawn from the model).

**Testbed.** `spambase`, `kc2` and `electricity` under Censor at 40 and 60nan (seed 8060, `generate_censor.py`; the manifest
of the last two is `/scratch/diogoneiss/explore/tilt/manifest.json`), `probit_60nan` of `spambase` and `kc2`, and MCAR at 20
and 60nan of the three. Seed 11, five folds. `lod` is the reference told the side.

**Keep rule, fixed before any cell ran:** on the 6 Censor variants the median relative gain in `impute_score` is at least 1%
and none is more than 3% worse; on the 8 MCAR and `probit` variants the median is at most 0.5% worse and none is more than 3%
worse. If kept, it needs its own confirmation.

## Result (2026-12-24, 14 variants x 5 folds, seed 11): DROP

Change in `impute_score` against B2 (negative = better), median over variants, worst in brackets:

| arm | 6 Censor | 8 MCAR and `probit` | rule |
|---|---|---|---|
| tilt, as designed | -0.29% (+0.72%) | **+33.8% (+664%)** | fails both halves |
| gated: the shift only where `w_j` passes Wald at 0.05 / columns | -0.42% (+0.23%) | 0.00% (+0.01%) | short of the 1% gain |
| gated, `v_j` from the MAD of the residuals | -0.25% (0.00%) | 0.00% (0.00%) | short of the 1% gain |

- **The gated arms are post hoc:** written after the first cells were read, on the same pickles, with no retraining.
- **Why the tilt breaks MCAR:** `w_j` is noise there but never zero, and it multiplies a `v_j` that long tails make huge (`kc2_60nan` 0.52 to 3.99).
- **Where it helps:** `electricity` under Censor only (gated -1.1% at 40nan, -2.1% at 60nan; `dist_score` 0.77 to 0.69 and 0.86 to 0.75). `spambase` gains 0.2% to 0.6%, `kc2` nothing.
- **It never corrects `probit`:** the gate opens on about 1% of `spambase`'s columns and on none of `kc2`'s, so those fills stay B2's.
- **Room left:** told the side, `lod` gains 5.9% on `spambase_censor_40nan` and 1.0% at 60nan, so detecting the side is not the bottleneck; the size of the shift is.

Gated arms: `/scratch/diogoneiss/explore/tilt/analysis/`. Not taken to confirmation. A next attempt would need the mechanism inside training (a likelihood, as not-MIWAE), not a shift after it.

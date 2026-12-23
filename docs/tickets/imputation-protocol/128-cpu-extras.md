# CPU extras: downstream of HyperImpute and GAIN, diagnostics, HyperImpute on MIMIC (E258–E260; pre-registered 2026-12-23 GMT-3)

Written and committed before any of it ran or was read. medusa1's CPU, no training of B2. **All descriptive, no call.** They start after E252 and
GAIN's grid, or earlier only on cores those leave free. The user's go: "EXTRAS NA FILA DE CPU DA MEDUSA1 (após X36 e GAIN)".

## E258 · Downstream of HyperImpute's fills (and GAIN's, if its grid runs)

- **Units:** E238's 108 and E252's 117, the same readers, KMeans, folds and gate ([126](126-downstream-mar-mimic-low-rates.md)). HyperImpute is labelled transductive.
- The nine MIMIC `tmatch` units need E260's fills, so E260 runs first. GAIN has no MIMIC fills and is absent there.
- **Read:** B2 against each, per reader and measure, by group; joined to E238's and E252's table.

## E259 · Three diagnostics on what is already saved

- **S32:** the Block 1 variants where B2 is better than TabPFN v2 in `impute_score` (Nadeau–Bengio 1/4), by name, and the gap broken down by rows, columns, type
  (numerical, or mixed and categorical) and rate.
- **S34:** in `e237-b1-b2`'s `raw_fold_metrics.csv`, whether the loss or the score on the validation mask (`masked`) tells the variants where B2's test
  `impute_score` is above 1.0 from the rest. If the field was not recorded, the report only says so.
- **B-17:** `impute_score_classcond` of B2 on Block 1's four tables with categorical columns, from the saved ledgers.
- **Disclosure:** the scores behind all three were read in E236–E238; they explain, they do not confirm.

## E260 · HyperImpute on Block 4's transplants

- **Items (9):** `mimic-{sofa,cardio,wide}-donor_tmatch_20nan` × 3 seeds, E242's worker unchanged (package defaults, stacked, transductive, 60 minutes per fold),
  fills exported, mean/mode equal to `e236-b4-b2` at 1e-6 before the read.
- **Read:** as Block 4 in E236, B2 against it in `impute_score`, MAE, `dist_score`, `sw_score`.

## Sinkhorn, not registered yet

Its S0 comes first (package plugin, numerical tables only, stacked and transductive, four timings, `spambase_20nan` as sanity, mean/mode at 1e-6). If it is
clean, no fold exceeds 60 minutes and the 168 numerical items of Blocks 1–3 fit under 2 hours, its grid gets its own ticket before it runs. Otherwise it stops at the S0.

## Amendment 2026-12-23 03:03 GMT-3, before E259's read (agent's choices)

- **S34:** no run recorded a loss or a score on the validation mask, and the report says so. In its place it reads `impute/masked/impute_score`, in all 144 runs: observed cells of
  the test rows hidden on purpose, whose truth a user would hold. "Above 1.0" is the variant's mean over 15 folds; the measure is the AUC over the 48 variants.
- **S32:** rows and columns split at the median of the 12 tables (1,970.5 rows, 22 columns). **B-17** adds a 95% interval against 1, the class fill's own score.
- **Disclosure:** the agent that wrote the reader printed five per-fold `impute_score` values of B2 on `cmc_20nan`, seed 7001, by accident. E237 had already read that run.

## Amendment 2026-12-23 03:37 GMT-3, before any E258 unit ran and before E260's read (agent's choices)

- **E258, check of the refit:** B2 and the truth are fitted again in each unit and must equal E238's or E252's stored readings at 1e-9, the forest's PR-AUC at 1e-4. The forest adds its
  trees in thread order, so near-ties can swap: E238's own two passes differ by 8e-7 on one fold of `splice_80nan`, and no refit could match both at 1e-9.
- **E258, groups:** 20nan and 40nan pool Blocks 1 and 2, as in E252; 60nan and 80nan stay split by block, as in E238. The old t rule is printed beside. The joined table
  shows each method's mean and B2's counts at 1/4, pairing the older methods with this refit of B2.
- **E258, a unit that stops at a check:** it is looked into and named; the read waits for all 225, or for an amendment here that leaves it out.
- **E260:** RMSE and macro-F1 are printed too, with NB 1/4, NB 2/7 and the old t.

## Outcome

**E259, read once 2026-12-23 03:03 GMT-3 at `e5a5112`** ([report](../../reports/e259-diagnostics.md)), descriptive:

- **S32:** B2 is better than TabPFN v2 on `texture` 40, 60 and 80nan only (3 / 20 / 25 of 48). The gap grows with the rate, +1.5% at 20nan to +4.3% at 80nan.
- **S34:** the masked test cells' score ranks the 8 variants above 1.0 over the other 40 (AUC 1.00). MCAR only, and looked for after the fact.
- **B-17:** 9 / 4 / 3 of 16 against the class-conditional mean/mode; the three worse are `tic-tac-toe`, `cmc` and `splice` at 80nan.

**E260, read once 2026-12-23 03:38 GMT-3 at `0f11940`** ([report](../../reports/e260-hyperimpute-mimic.md)), descriptive: B2 better in `impute_score` on the three
(`mimic-sofa` −23.8%, `mimic-cardio` −18.0%, `mimic-wide` −15.1%); `sw_score` worse on `mimic-wide` (+11.9%).

**Sinkhorn, S0 of 2026-12-23 02:31 to 03:33 GMT-3** (`/scratch/diogoneiss/explore/sinkhorn-s0/s0.json`): clean (11 folds, finite fills, 500 of 500 updates, no NaN), mean/mode equal to B2's at
1e-6, `spambase_20nan` RMSE 0.938 against 0.998 for mean/mode, slowest fold 14 minutes. **The grid does not fit:** 5.0 h on 28 workers, limit 2 h. It stops here.

| variant, fold 1, one thread | seconds |
|---|---|
| `climate-model-simulation-crashes_20nan` | 23 |
| `letter_80nan` | 251 |
| `letter_40nan` | 545 |
| `texture_60nan` | 782 |

About half of the time went to the system returning and asking again for memory. With two allocator variables set (`MALLOC_MMAP_THRESHOLD_`, `MALLOC_TRIM_THRESHOLD_`) three folds gave
byte-identical fills in 245 to 270 s, which would project to 1.5 to 1.9 h, not measured under 28 workers.

An independent review confirmed the stop: the worker's fills were rebuilt from geomloss on synthetic data, and two folds run again gave byte-identical fills. The fills are sensitive to
rounding: the same synthetic data in another memory layout moved them by up to 0.18 (median 0.0014), so another CPU or library version may not reproduce them.

**Decision of the user, 2026-12-23 08:30 GMT-3:** Sinkhorn is closed at its S0; the grid is not run, with or without the allocator variables.

**E258, read once 2026-12-23 03:44 GMT-3 at `a295522`** ([report](../../reports/e258-downstream-external.md)), descriptive, 225 of 225 units, none stopped:

- **GAIN:** B2's median is better in every group and reading, and B2 is worse on at most 1 variant of a group.
- **HyperImpute:** mostly level. Medians from −0.0075 to +0.0578; B2 worse on at most 3 of 16 variants (40nan, MLP macro-F1, 5 / 8 / 3). On MNAR 2 or 3 better of 4, none worse.

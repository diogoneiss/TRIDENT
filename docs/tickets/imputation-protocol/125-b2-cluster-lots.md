# Five studies with new B2 and TabPFN v2 runs on the SLURM cluster (E247–E251; pre-registered 2026-12-23 GMT-3)

Written and committed before any cell was submitted. Every B2 run is `configs/b2.json` (`config=b2 stage=confirm`), one configuration for all tables,
seeds 7001–7003, five folds, `fold_preprocessing=fold`, read at H. Every TabPFN v2 fit exports its fills. No GPU training on medusa1.

- **The user's go (2026-12-23), verbatim excerpt:** "toda GPU vai para o SLURM", "Lotes GPU para o SLURM (todos `config=b2 stage=confirm`; todos os
  `tabpfn_cell.py` exportando fills via `TABPFN_FILLS=...`)".
- **Source of the rules:** that message, which cites `projects/trident/protocol-b2-reads.md` (S4, S5, S11). The file is not on medusa1 and was not
  consulted. What the message leaves open is marked **(agent's choice)**; the user can amend it before the read.
- **Intervals:** Nadeau–Bengio 95% over the 15 (seed, fold) pairs at 1/4 carries the calls; 2/7 and the older t rule beside, no call. **"Tally
  rule":** supported with better on at least half the variants and worse on at most 1; refuted with more worse than better; mixed otherwise.
- **Opponents, `report_common`'s names, each the best per run on its five-fold `impute_score`:** `bar` (mean/mode, kNN-5, kNN-10, HGB, LightGBM);
  `strong_live` (missForest, condexp, SoftImpute, ICE); `strong` (`strong_live`'s members and TabPFN v2, ADR 0028).

## Gate, before any held lot is released (ADR 0035)

- `e247-ref`: `vehicle_60nan` and `mimic-sofa-donor_tmatch_20nan`, seed 7001, repeated on the cluster. Their induced `impute_score` must equal
  medusa1's (`e236-b2-b2`, `e236-b4-b2`) at 1e-6 on all five folds.
- `e248-sw diabetes_60nan 7001`, E248's smoke: five folds, finite, an epoch kept by the selector, five ledgers, mean/mode equal to E237's.
- `/scratch/diogoneiss/explore/e247-lists/gate.py` checks both and prints no score. On FAIL every lot stays held and the user is told. A FAILED cell is
  not resubmitted without the user's go.

## E247 · S11 and B-15: MIMIC transplants (descriptive, no call)

- **Runs:** B2 and TabPFN v2 on `mimic-{sofa,cardio,wide}-donor_{trand,mcar}_20nan` (18 + 18); TabPFN v2 with 20% extra gaps in its context (PM) on the
  three `tmatch_20nan` (9). The `tmatch_20nan` runs of B2 and TabPFN v2 are E236's.
- **Read:** paired by fold, `tmatch − trand` (what the gaps' dependence on the row costs) and `trand − mcar` (what the blocks cost), for each method's
  `impute_score` and for B2's gap to TabPFN v2, `bar` and `strong_live`; PM beside plain TabPFN v2 and B2 on `tmatch`.

## E248 · X35: the epoch kept by `sw_score` on masked observed cells

- **Runs:** 72, Block 1's 12 tables at 60 and 80nan, B2 with `DECODE_CHECKPOINT=masked DECODE_METRIC=sw_score`. The selector uses only observed validation cells
  hidden by the fixed mask, so it is deployable. Contrast: `e237-b1-b2`, same folds, which keeps the epoch of the lowest loss.
- **Measures:** `sw_score`, `impute_score`, `dist_score`, on the test folds' induced cells by E238's code.
- **Call on `sw_score` (agent's choice, E183's shape):** supported if better on at least 12 of 24 and worse on at most 2; refuted if better on 4 or
  fewer; mixed otherwise. The cost in `impute_score` and the change in `dist_score` are tallied beside, with Wilcoxon over the 12 tables.
- No default changes from it.

## E249 · X30 (S5): is the MAR result the mechanism or the columns?

- **Runs:** B2 and TabPFN v2 on `{vehicle,biodeg,pendigits,letter}_marfctl_60nan` (12 + 12): the same columns lose the same number of cells as in `marf_60nan`,
  at uniform rows.
- **Primary quantity:** (B2 − `strong`) on `marf_60nan` minus the same on `marfctl_60nan`, fold-paired, in `impute_score`; below 0, B2's standing is
  better under MAR. Secondary: the same with `bar`. Beside: with `strong_live`, with TabPFN v2, and with the tuned bar (`baseline_budget_run.py` on the 12 controls,
  medusa1's CPU; the `marf_60nan` side is E241's).
- **Reading (agent's choice; the message gives no thresholds):** per table, below 0, above 0 or no difference by the interval; the four counts are
  reported with the tally rule's word.

### Amendment 2026-12-23 02:07 GMT-3, before any read: E249's own rule, without a "refuted"

The user gave the protocol's rule. It **replaces** the "Reading (agent's choice)" above, for (B2 − `strong`) and, as the secondary, for (B2 − `bar`), each on
`marf_60nan` minus `marfctl_60nan`. A table is "worse" when the interval of that difference lies above 0, "better" when below.

- **supported** (MAR costs B2 ground): worse on at least 2 of the 4 tables and better on none;
- **no cost detected (low power)**: worse on none; there is no "refuted";
- **mixed**: every other case.

`strong` includes TabPFN v2, as written. The user confirmed E250's tally rule, E248's rule (`sw_score` primary, `impute_score` and `dist_score` beside) and
E252's 96 units at 20 and 40nan.

## E250 · X32: MNAR at 80nan

- **Runs:** B2 and TabPFN v2 on `{vehicle,biodeg,pendigits,letter}_probit_80nan` (12 + 12). `datasets/generate_mnar.py --pct 0.8` wrote the four tables today.
- **Read (agent's choice; the message gives no thresholds):** the tally rule over the 4 tables on `impute_score`, one call per opponent: `bar`,
  `strong_live`, TabPFN v2. MAE beside.

## E251 · X31 (S4): the MNAR bias on more pairs, and the slope

- **The author's decision C, fixed before E244 is read:** the 33 B2 runs are done whatever E244 says; with them 33 TabPFN v2 fits (add-on F).
- **Runs, 11 variants × 3 seeds:** `biodeg_probit_20nan`, `vehicle_probit_20nan`, `kc2_probit_20nan`, `kc2_20nan`, `kc2_probit_60nan`, `kc2_60nan`, `spambase_probit_60nan`,
  `spambase_60nan`, `biodeg_probit0p25_60nan`, `biodeg_probit1p0_60nan`, `biodeg_probit2p0_60nan`. The classics' fills come from `classics_run.py` on medusa1's CPU.
- **Primary:** E244's signed bias shift, unit, ranking and definitions (as amended in [124](124-offline-reads-on-b2-fills.md)), on the 5 new pairs (`biodeg`, `vehicle` and `kc2` at 20nan; `kc2` and `spambase` at 60nan):
  supported if B2 is first on at least 4 and separated on at least 2; refuted if behind on at least 2; mixed otherwise.
- **Secondary:** B2 against `bar` on the 5 `probit` variants, the tally rule. Secondary: the shift along the slope on `biodeg_60nan` (0.25, 0.5, 1.0, 2.0), no call.
  B2 against TabPFN v2 is descriptive.
- **Disclosure:** `kc2` and `spambase` are exploration tables ([README](../../exploration/README.md)): B2's parts were chosen on them, with `kc2_60nan`,
  `spambase_60nan` and both `probit_60nan` in that set at seed 11. Three of the five pairs are therefore not held out. The seeds are new to them.

## Choices of the committed readers (agent's, written before any read)

- A FAILED or missing cell keeps its study unread. E247's gap is B2 minus the opponent in score units; `bar` and `strong_live` are each run's best member and may
  change between variants. E249's "no cost detected (low power)" holds whenever no table is worse, even if B2 is better on some.

## Data

- All tables exist on medusa1. Today each `probit` and `marfctl` file above was found equal to what its generator writes; the MIMIC files equal
  `datasets/external_tables.sha256`. The cluster checks every file by SHA-256 before the jobs:

| file | SHA-256 |
|---|---|
| `biodeg_marfctl_60nan.csv` | `def6b6c7796a743464d53d035403d8fac3720f8fa31ba71c14efc07a98261c94` |
| `biodeg_probit0p25_60nan.csv` | `0fd9dd5148ee399debc3872f3fabdf91e2696eca8d35f482c0af5cc7edfc3b58` |
| `biodeg_probit1p0_60nan.csv` | `a5906dcd477c93a09516d19df5d204a2179758a5730b9e3eacf9ec22ef4746b3` |
| `biodeg_probit2p0_60nan.csv` | `1f038421be1e655e1c107ecea28b858eab030d7c16495e19b7310ffc053dda5d` |
| `biodeg_probit_20nan.csv` | `7506c3910c2fe6dbf3d0c673a2bc548fceccd7f7e530ad82bbb519d3de1013ac` |
| `biodeg_probit_80nan.csv` | `059c1f9314209517a35da81c16c6170d62f987ffbcc3e4a0c76a0439c1f89abe` |
| `kc2_00nan.csv` | `0221ce7b2c89423930276593d10e35d16e6194189a99c4da425ba39b1aa09346` |
| `kc2_20nan.csv` | `ded2fdbcb9abfe8c19d73bcafa3e6a639120828b7d9b55f04efac072613f06dc` |
| `kc2_60nan.csv` | `edee8d17feea3e80084d16c744ca79459537056034a0e2fc14b8fe2567b80feb` |
| `kc2_probit_20nan.csv` | `73a1450c03d104c86bfecde80f28038e9df7ef81f419732610c6631d2a51b333` |
| `kc2_probit_60nan.csv` | `74fee24f11f0b172b1c8a3f9f42a54fbe4e26edf28bd03bee468143514ca81d2` |
| `letter_marfctl_60nan.csv` | `ffe0d90d8a01b7f4d4176c9fcc95508d2caff622dc3b9c249f833c295a64b3de` |
| `letter_probit_80nan.csv` | `24f69951f7ae3de335eb7696b99c8ee25e6d6a313a8884ac23a1b2be1032eb3b` |
| `pendigits_marfctl_60nan.csv` | `a602dd9a8544153b7bba6e0ddd957a0f4146bfd97abd41c44d72ebde233a7ba0` |
| `pendigits_probit_80nan.csv` | `22e3ba86fcb69a7c3af5cbf4a1499834260a655767c6a792d7600ed4ca41bdd3` |
| `spambase_00nan.csv` | `13f687be386c157c6bfa9b7367279c0fafb7bafc24799fe7a782835ba7d58850` |
| `spambase_60nan.csv` | `0a8aa85504961cf17b98e512ef1be45bf4824acb67380444ae7298fc774572ab` |
| `spambase_probit_60nan.csv` | `f8dc5e20af671686234f9e3bf36084b0be06f48905631e1cc541be1cbb7ecc0d` |
| `vehicle_marfctl_60nan.csv` | `09c630fa1abab363377de9306651852672629dae6098bc365d249ec4f3897817` |
| `vehicle_probit_20nan.csv` | `9a9f4123850bd5b4cdf9f2252464cc2576415bf5d902863d8f0a817c5ae90ba8` |
| `vehicle_probit_80nan.csv` | `8157360fdec8e238ffe85471a691dbffa3929a8790c1eb78a77e8b6022cc2ce5` |
| `mimic-wide-donor_trand_20nan.csv` | `40daba2d7803fb8eb0f50c11ed7457f796b0fac81ff09b46a41653eb45d4da4d` |
| `mimic-wide-donor_mcar_20nan.csv` | `963b2aeeb20eab0430136bd13c55925c085fe19bed1749d9e6bfb04bc5d23e18` |
| `mimic-cardio-donor_trand_20nan.csv` | `410ea745c107ecdf99edf0742b2b9df1c3ee18f04360aad275f962db9b2557f6` |
| `mimic-cardio-donor_mcar_20nan.csv` | `a8813d2c6a00316844f4fe1c7f61bff5dd2387c5d9a4e7b583220385d91cb46a` |
| `mimic-sofa-donor_trand_20nan.csv` | `6dc3fd108631bb8f1fbb1cb08b22524a1198996fbd0f7b66a00dd6e1d34693f8` |
| `mimic-sofa-donor_mcar_20nan.csv` | `b5078e3283c2f5f767f215ace63e890918c80b741ea94395a46a3b72e6e0774a` |

The other OpenML files the lots read (62 in all) are in `/scratch/diogoneiss/explore/e247-lists/openml.sha256`, the MIMIC ones in `mimic.sha256` beside it.

## Outcome

**E247, read once 2026-12-23 06:38 GMT-3 at `9864f25`** ([report](../../reports/e247-mimic-transplants.md)), descriptive. `impute_score`, mean fold difference:

| table | blocks (`trand − mcar`): B2 | blocks: TabPFN v2 | B2 − TabPFN v2: mcar, trand, tmatch |
|---|---|---|---|
| `mimic-sofa` | −0.002, none | +0.004, none | +0.029, +0.024, +0.032 |
| `mimic-cardio` | +0.053 | +0.129 | +0.048, −0.029, −0.053 |
| `mimic-wide` | +0.193 | +0.244 | −0.001, −0.053, −0.054 |

- **Dependence on the row (`tmatch − trand`):** nothing for B2 on the three tables; +0.025 for TabPFN v2 on `mimic-cardio` only.
- **TabPFN v2 PM on `tmatch`:** level with B2 on `mimic-cardio` (+0.003), behind on `mimic-wide` (+0.026), none on `mimic-sofa` (−0.021).

**E248, read once 2026-12-23 06:41 GMT-3 at `7a13aa4`** ([report](../../reports/e248-epoch-by-sw-score.md)): **supported**, exactly at the threshold.

| measure | better / none / worse, NB 1/4 | NB 2/7 | median gap |
|---|---|---|---|
| `sw_score` (the call) | 12 / 12 / 0 of 24 | 10 / 14 / 0 | −15.1% |
| `dist_score` | 12 / 12 / 0 | 11 / 13 / 0 | −19.3% |
| `impute_score` | 1 / 20 / 3 | 1 / 20 / 3 | +0.3% |

- `impute_score` is worse on `climate-model-simulation-crashes_80nan` (+15.4%), `churn_60nan` (+6.7%) and `churn_80nan` (+8.9%).
- The kept epoch is later: median 361 against 134 for the lowest validation loss. No default changes.

**E248, addendum of 2026-12-23 08:33 GMT-3 at `43f8fbb`** (the user's request, after E242, E243 and E248 had been read; post hoc, descriptive, no call; [end of the report](../../reports/e248-epoch-by-sw-score.md)).
Does the epoch by `sw_score` close B2's gap on distribution? Both epochs against the same fills on E248's 24 variants; median gap (negative, B2 ahead) and better / none / worse at NB 1/4:

| B2 against | `sw_score`: H | by `sw_score` | `dist_score`: H | by `sw_score` | `impute_score`: H | by `sw_score` |
|---|---|---|---|---|---|---|
| best strong classic, picked on the score read | +15.6%, 7/7/10 | −9.7%, 11/7/6 | +17.8%, 7/7/10 | −9.9%, 11/8/5 | −0.9%, 7/9/8 | +1.2%, 6/7/11 |
| HyperImpute (transductive) | +10.4%, 5/9/10 | −8.4%, 9/14/1 | +22.1%, 5/9/10 | −12.6%, 10/12/2 | −4.7%, 14/8/2 | −2.2%, 9/12/3 |
| TabPFN v2 | −13.9%, 11/12/1 | −28.0%, 21/2/1 | −13.4%, 10/14/0 | −34.6%, 22/2/0 | +3.3%, 2/6/16 | +5.8%, 3/3/18 |
| MaCoDE | +7.7%, 10/2/12 | −11.7%, 12/8/4 | +13.2%, 8/4/12 | −12.4%, 12/8/4 | −11.1%, 20/4/0 | −9.1%, 18/6/0 |

- The sign of the median turns on both distribution scores against the three rivals B2 trailed. Wilcoxon over the 12 tables with the epoch by `sw_score`, p not adjusted: best classic 0.30 (`sw_score`)
  and 0.47 (`dist_score`); HyperImpute 0.034 and 0.077; MaCoDE 0.15 and 0.20; TabPFN v2 0.0005 on both. So the deficit closes; a lead is not shown, except over TabPFN v2.
- NB 2/7 moves none of the counts with the epoch by `sw_score` by more than one variant.
- The means repeat E242's, E243's and E248's reports on these variants. `impute_score` pays: the margin over HyperImpute halves and the one behind TabPFN v2 grows.

**E249, read once 2026-12-23 08:06 GMT-3 at `64bf246`** ([report](../../reports/e249-mar-against-its-control.md)): **no cost detected (low power)** against `strong`; `bar` beside it: **mixed**. Quantity: B2 − opponent on `marf_60nan` minus the same on `marfctl_60nan`; above 0, MAR costs B2 ground.

| opponent | pendigits | letter | vehicle | biodeg | tables worse / none / better |
|---|---|---|---|---|---|
| `strong` (TabPFN v2 on every seed) | −0.0093, better | +0.0033 | −0.0384 | +0.0047 | 0 / 3 / 1 |
| `bar` | −0.0020 | +0.0082, worse | +0.0201 | +0.0105 | 1 / 3 / 0 |

- The one cost is on `letter` against the boosted trees, small next to B2's lead there (0.516 against 0.539 under MAR); the tuned bars repeat it (+0.0078).
- NB 2/7 gives the same counts. Four tables and wide intervals on `vehicle` and `biodeg`: this is an absence of evidence, not evidence of no cost.

**E250, read once 2026-12-23 08:19 GMT-3 at `578d5a0`** ([report](../../reports/e250-mnar-at-80nan.md)): against TabPFN v2 **supported**, against `strong_live` **supported**, against `bar` **mixed**. `impute_score`, B2 − opponent:

| opponent | pendigits | letter | vehicle | biodeg | better / none / worse | median gap |
|---|---|---|---|---|---|---|
| TabPFN v2 | −0.035, better | −0.012, better | −0.009 | −0.001 | 2 / 2 / 0 | −1.2% |
| `strong_live` | −0.113, better | −0.097, better | +0.014 | +0.006 | 2 / 2 / 0 | −4.8% |
| `bar` | −0.022, better | +0.010, worse | −0.015 | +0.001 | 1 / 2 / 1 | −0.9% |

- MAE beside: 1 / 2 / 1 against TabPFN v2 (worse on `biodeg`, +0.052), 2 / 2 / 0 against `bar` and `strong_live`. NB 2/7 keeps every `impute_score` count.
- Every method is near the mean/mode fill here: B2 scores 0.745 to 0.975, and on `biodeg` no method reads below 0.969.

**E251, read once 2026-12-23 11:38 GMT-3 at `d6d50f4`** ([report](../../reports/e251-mnar-bias-more-pairs.md)): the bias shift is **mixed** (first on 4 of 5 pairs, separated on 0, behind on 0; the rule asks for 2 separated); B2 against `bar` on `impute_score` is **mixed** (2 / 3 / 0; the rule asks for 3 better). Shift MNAR − MCAR, in training-row SD:

| pair | B2's rank of 10 | B2 | best classic | B2 − best, NB 1/4 |
|---|---|---|---|---|
| `biodeg` 20nan | 2 | 0.056 | ICE 0.055 | +0.002 [−0.037, +0.041] |
| `vehicle` 20nan | 1 | 0.055 | LightGBM 0.066 | −0.010 [−0.047, +0.026] |
| `kc2` 20nan | 1 | 0.041 | missForest 0.067 | −0.026 [−0.111, +0.059] |
| `kc2` 60nan | 1 | 0.100 | kNN-5 0.103 | −0.003 [−0.065, +0.059] |
| `spambase` 60nan | 1 | 0.164 | HGB 0.181 | −0.016 [−0.033, +0.000] |

- Three of the five pairs are on exploration tables (`kc2`, `spambase`). In the older unit B2 is first on 3 of 5 (4th on `spambase`).
- With TabPFN v2 in the ranking, B2 is first on 3 and behind it on `spambase` (0.164 against 0.122). TabPFN v2 is already low there under MCAR (−0.145 against B2's −0.030), so its bias under MNAR is still the larger one (−0.266 against −0.194).
- Slope on `biodeg_60nan` (0.25, 0.5, 1, 2): B2's shift grows −0.13, −0.21, −0.33, −0.52; rank among the classics 2, 1, 1, 1, separated from the second only at slope 1. TabPFN v2 shifts slightly less at every slope, no interval excluding 0.
- `impute_score`: against `bar` better on `kc2` 60nan (−16.4%) and `spambase` (−1.9%), no difference on the three 20nan variants; against TabPFN v2 (no call) better on the same two (−8.6%, −3.6%), 2 / 3 / 0. NB 2/7 keeps every count.
- Gate: 0 excluded; 37 kNN items flagged for drifts of 1e-6 to 9e-4 against the frozen records, kept by the gate.

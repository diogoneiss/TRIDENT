# Does the default decoder at H, the deployable readout, beat the bar, tuned or not, on the twelve new OpenML tables? (E216; pre-registered 2026-12-09 15:39 GMT-3)

This ticket was written and committed before the first tuned-bar file of the study. It trains nothing: the runs are
E201's, finished on 2026-12-02; the only new computation is the tuned bar on their seeds, on the CPU.

- **Why:** the default's standing on the twelve OpenML tables nothing was developed on was read three times, each on
  K or KC, the oracle readouts: E197 ([86](86-new-tables-confirmation.md)) refuted, 2 wins, 4 neither and 6 losses
  of 12; E198 ([87](87-new-tables-second-set.md)) supported at the threshold, 7 / 5 / 0 of 12; E200
  ([89](89-new-tables-remaining.md)) mixed, 16 / 3 / 5 of 24. A deployed model has neither the oracle epoch nor
  the oracle calibration. E201 ([90](90-new-tables-hybrid.md)) trained H, the loss checkpoint with no calibration,
  on all 48 variants and three seeds of its own, and read it only as one side of the hybrid.
- **The user's go (2026-12-09):** "quero replicar os experimentos relevantes anteriores em H para ter suas metricas
  comparativas", then "concordo com tudo, va" to the plan
  [2026-12-09-h-replication](../../plans/2026-12-09-h-replication.md), whose step 0c this is.
- **Task:** T86.
- **Code:** `scripts/experiments/new_tables_h_report.py` (new; `--selftest` passes, mypy clean). It reuses
  `new_tables_report`'s block, outcome and study functions unchanged. No training code and no store write.

## What this study is and is not (disclosures)

- **The runs are E201's and their headline is H.** 144 run directories under
  `/scratch/diogoneiss/trident-2026-12-01-new-tables-hybrid/results`, seeds 7311 (trained on gorgona8), 8039 and
  7969 (trained on medusa1). `--checks`, run before this ticket and printing no score: 48 variants by 3 seeds, one
  finished run each, five folds, `DECODE_CHECKPOINT = loss` and `DECODE_CALIBRATION = none` in every
  `hyperparameters.json`, every other resolved hyperparameter equal to the K study's run of the
  variant, a bar and a strong tier in every fold file; 12, 12 and 24 variants in the tables of E197,
  E198 and E200.
- **Half of every outcome is already seen.** Ticket 90 printed, beside and with no call, H minus the untuned bar over
  the 48 variants: lower on 31, equivalent on 0, no call on 4, higher on 13, with some variants' lines (`cmc`,
  `climate-model-simulation-crashes`, `tic-tac-toe` among them). Under the rule below a loss is "worse than either"
  and a win is "better than both", so over the 48 variants there are at most 31 wins and at least 13 losses before
  the tuned bar is computed. Counted by script from ticket 90's committed lines, by table set (better / no call /
  worse): tables of E197 4 / 1 / 7, of E198 9 / 2 / 1, of E200 18 / 1 / 5. **So two things are forced before any
  tuned-bar file exists:** the block of E197's tables is "refuted" (7 losses, the rule needs 4), and the block of
  E200's tables cannot be "supported" (5 losses, the rule allows 3). Only E198's block is fully open. E213 ([100](100-hybrid-pick-diagnostic.md))
  read E201's cells against TabPFN, not against the bar. **Not seen:** any tuned-bar number on these seeds; the
  tuned-bar files do not exist yet.
- **Also seen: the K studies' whole outcomes** on other seeds (E197, E198, E200 above, with every per-variant line).
  **Never pooled with them and never differenced against them** (E197, E198, E200 and E201 stay separate); K and H
  here come from different runs on different seeds, so H minus K is not read.
- **The tuned bar is tuned with an oracle, H is not.** `baseline_budget_run.py`'s `tuned_bar` takes each family's
  setting chosen on the validation rows' own gaps against the complete table (ADR 0022), the signal K uses. The rule
  below keeps it because it is E197's rule; it is the harder opponent for a deployable readout. Beside, with no
  call: H against the same weak tier tuned on the fixed validation mask (`<family>_tuned_masked`, best member by
  the file's mean), whose settings a deployed model could tune; its best member is still picked by the test folds'
  mean, as the bar's is.
- **Confirmation tables** (ADR 0026): nothing is tuned or chosen on them here; no setting follows from this read.
- **Three blocks, three calls, never one.** The tables of E197, of E198 and of E200 are read as separate blocks,
  each with the thresholds its K study used (12, 12 and 24 variants). The count over the 48 is printed beside with
  no call: I write no threshold for 48.
- **MCAR only, one seed set, the default configuration as E201 resolved it.** GBDT baselines are members of the bar
  as in every run; the study makes no statement about them by name.
- **The rule is E197's**, unchanged but for the readout. Applying it to E201's runs is my choice, written before
  the first tuned-bar file.
- **Expectation, written before the first file:** tables of E197: refuted, forced. Tables of E198: mixed about 55,
  supported about 25, refuted about 20. Tables of E200: mixed about 65, refuted about 35. I expect H to lose wins to the tuned bar on the small tables and to keep them on `texture`
  and `mfeat-zernike`.

## Design and rule (fixed before the first tuned-bar file)

- **Runs:** E201's 144, as they are. No rerun.
- **Tuned bar:** `baseline_budget_run.py`, unchanged, default families (kNN, HGB, LightGBM), four threads a
  process, one file per variant and seed: 144 files. As in E200, a seed's files are computed on the machine its
  runs trained on: seed 7311 on gorgona8 (48 files, six lanes), seeds 8039 and 7969 on medusa1 (96 files, six
  lanes). State `/scratch2/diogoneiss/trident-2026-12-09-new-tables-h` and
  `/scratch/diogoneiss/trident-2026-12-09-new-tables-h`; medusa1's files are copied into gorgona8's `tuned_bar`
  before the read. Each file is checked to be on its run's folds and mask by the mean fill's scores (within 1e-6).
- **Readout:** induced cells, `impute_score`, the run's headline, which is H. Per variant, H minus the bar's best
  baseline by run and H minus the tuned bar, 15 fold pairs each, `report_common.verdict`, margin 1% of the
  opponent's mean.
- **Per variant (E44's and E197's):** a **win** is "better" against both; a **loss** is "worse" against either;
  otherwise **neither**.
- **Per block (the thresholds of its K study, `new_tables_report.study`):**
  - 12 variants (tables of E197; tables of E198): **supported** with at least 7 wins and at most 1 loss;
    **refuted** with at least 4 losses or at most 3 wins; **mixed** otherwise.
  - 24 variants (tables of E200): **supported** with at least 13 wins and at most 3 losses; **refuted** with at
    least 8 losses or at most 6 wins; **mixed** otherwise.
- **What each call would mean, written now:** supported, on those tables the deployable decoder is ahead of the
  simple imputers even when they are tuned with an oracle; refuted, it is not (nothing here says why: H and K come
  from different runs and seeds); mixed, no reading for the block. Whatever the calls, the thesis
  sentence on the new tables (T75) is the user's.
- **Beside, no call:** H against the strong tier's best by run; H against the weak tier tuned on the validation
  mask; the means of every baseline as `new_tables_report.block` prints them; the count over the 48 variants.
- **Checks before the read, no score:** `--checks` (the list above, with 144 of 144 tuned-bar files on their runs'
  folds); the lanes' progress logs with no `FAILED`; medusa1's files copied and counted. Read once.

## Cost

No GPU. E200's 72 tuned-bar files took about 3.5 h on eleven lanes over the two machines. Here 144 files on twelve
lanes, with E215's trainings on the same machines: about 4 h on gorgona8 and 6 to 8 h on medusa1.

## Notes
- **2026-12-09 17:13 GMT-3, launched (no score).** Lanes started 17:12:55 GMT-3 from the same `lane.sh` (sha256 `0fc6389a8952`,
  in each state directory) over the 48 variants, largest tables first: gorgona8 seed 7311 on **five** lanes, medusa1
  seeds 8039 and 7969 on six. **Deviation from the ticket's "six lanes" on gorgona8:** five, because the machine has
  32 cores and E215's two cells hold up to 30 threads; lanes change the wall time, not any file. medusa1's checkout
  is at f028729, before this ticket's commit: it runs only `baseline_budget_run.py`, which no commit since 43c1a31
  touched, and `src/` stays frozen there for E215. The launch came 93 minutes after the pre-registration commit
  (5169571, 15:39 GMT-3): my session was interrupted in between; no file existed before 17:12.
- **2026-12-09 23:27 GMT-3, tuned bar complete, checks passed (no score).** Both machines' lanes ended by 23:24: gorgona8
  48 files (seed 7311), medusa1 96 (seeds 8039 and 7969), 0 failed on either. medusa1's `tuned_bar/{csv,choices}` copied
  to gorgona8's `tuned_bar` with `rsync --ignore-existing` (no seed overlaps); the 96 copied csv files equal medusa1's by
  md5. `new_tables_h_report.py --checks` exit 0, stderr empty: "checks passed: 48 variants by 3 seeds, one finished run
  each, five folds, loss checkpoint and no calibration in every run, every other resolved hyperparameter equal to the K
  study's run of the variant, a bar and a strong tier in every run; variants by set {'E197': 12, 'E198': 12, 'E200':
  24}; tuned-bar files on the runs' folds: 144 of 144". The read waits for the morning, after the advisor.

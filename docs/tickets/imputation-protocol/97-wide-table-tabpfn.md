# On the wide development table `gas-drift`, where does the imputation default stand against TabPFN v2? (E210, T67/T68 follow-up; pre-registered 2026-12-06 12:46 GMT-3)

This ticket was written and committed before the study's first cell and first TabPFN pair. The one smoke fold below ran
on seed 999, a seed outside the study. Its clock and GPU memory are recorded here. The pass also computed TabPFN's
scores on that fold. Whether anyone looked at them: no one: the smoke script (a scratch copy that times `tabpfn_run._scorer`) printed only clocks and GPU memory; the scores were held in memory and discarded, never printed or written.

- **Why:** E190 ([79](79-wide-table-standing.md)) found the default better than the bar's best baseline on `gas-drift`
  at all four levels, and better than the strong tier the runs log at 40 to 80nan, but left out TabPFN v2, ADR 0028's
  offline member of the strong tier. So on the wide table, "the strong tier" so far means only missForest, ICE, the
  conditional expectation and SoftImpute. This study adds TabPFN on E190's cells.
- **Not a study past TabPFN's context.** E190's ticket says the table "is over its 10,000-row limit". That is true
  of the whole table (13,895 rows) but **not of what TabPFN sees**. Each fold trains on 9,726 rows (a fifth of the table
  is the test fold and a tenth the validation split), and `CONTEXT_ROWS = 10_000` caps the observed training rows **per column**. At 20nan a
  column has at most about 7,861 observed training rows, and fewer at higher levels. So **the cap never binds here**:
  TabPFN's context is every observed training row of each column, and the subsample never runs. Ticket 79 is not
  edited; this paragraph is the correction. E176/E177 (`mimic-wide`) remain the only studies past the context.
- **The user's go (2026-12-06):** "vamos fazer 1, 3 e 4 nas duas maquinas" (this is proposal 4); then, told that the
  cap does not bind on `gas-drift` and that the pairs sit on gorgona8, "so gas drift, mas use a medusa1 tb": `gas-drift`
  only, not `nomao`, and medusa1 takes seed 13 whole.
- **Code (new, nothing existing edited):**
  - `scripts/experiments/wide_tabpfn_run.py` wraps `tabpfn_run._scorer` and `recompute_folds`.
    - Each finished fold goes to `<out>/<variant>_s<seed>.fold<k>.json`, and a relaunch resumes from these files.
    - The CSV, in `tabpfn_run`'s format, is written only when all five folds exist.
    - Each launch appends one entry to the sidecar `<variant>_s<seed>.env.json`. The entry records host, GPU name,
      torch and tabpfn versions, the thread variables, the commit, and the folds resumed and computed.
    - The wrapper refuses a pair on the wrong machine, without CUDA, or with any of OMP/MKL/OPENBLAS unset. It also
      refuses a second process on a pair (an `flock` on `<variant>_s<seed>.lock`), so a relaunch beside a hung lane
      cannot put two passes of up to 23.4 GB each on one card.
    - Each fold also scores the mean/mode fill on the same cells (`baseline/mean_mode/rmse_num_z`), so the reader can
      check the pass's own cells.
    - It also runs seed 13's default cells: E190's `wide_table_run.py` with its tag and seeds rebound at run time.
  - `scripts/experiments/wide_tabpfn_report.py` does the read, with `--check` (no score) and `--selftest`. Both
    scripts pass their self-tests on fabricated data and the strict mypy gate.

## Design (fixed before the first cell)

- **Table and variants:** `gas-drift` as committed in `d5ab8ee` (13,895 rows, 128 numerical columns), a development
  table (ADR 0026). Variants `gas-drift_20nan`, `_40nan`, `_60nan`, `_80nan` (MCAR), the four of E190.
- **Seeds:** 42, 7, 13. Five folds. TabPFN runs on the folds and cells `recompute_folds` rebuilds (EVAL_MASK_RATE 0.2,
  no extra rates), which should be E190's runs' own cells. The cell-identity check below verifies this per pair in two
  ways. A `naive_only` recompute on gorgona8 must reproduce the run's mean/mode `rmse_num_z`. The mean/mode column that
  the TabPFN pass logs on its own cells, on its own machine, must equal the run's too.
- **The decoder:** the default's output, arm `K` with no other flag, on the induced cells. That is the run's headline
  `impute/induced/impute_score`: `KC` at 40 to 80nan (ADR 0027), `K` (uncalibrated) at 20nan.
- **TabPFN v2:** `src/training/tabpfn_baseline.py` as ADR 0028 pins it: v2 checkpoints, 8 estimators,
  `random_state` 0, column-wise, on the GPU. It is offline, and nothing goes to the store.
- **Which runs pair with which (ADR 0035, each pair whole on one machine):**
  - **Seeds 42 and 7:** E190's runs (state `/scratch2/diogoneiss/trident-2026-11-25-wide-standing`, all
    `host = gorgona8`) against a TabPFN pass on gorgona8.
  - **Seed 13 moves whole to medusa1** (`hostname` `medusa`). The default's four `gas-drift` cells are rerun there
    with E190's runner and configuration: new runs, tag `experiment = wide-table-tabpfn-2026-12-06`, arm `K`, new
    state directory. TabPFN for seed 13 also runs on medusa1.
  - **E190's four seed-13 runs (gorgona8) are not used.** Their `hyperparameters.json` is read only as the reference
    for seed 13's configuration.

## Measures and rule, fixed now (`wide_tabpfn_report.py`)

- **Primary, per variant:** the 15 (seed, fold) differences decoder − TabPFN on the induced `impute_score` (lower is
  better). The readout is asserted equal to the run's headline column. Read by `report_common.verdict`, the project's
  rule: **better** (or **worse**) when the plain 95% t interval of the pooled differences lies below (above) zero and
  every seed's mean agrees in sign. **Equivalent** when neither holds and the interval lies within ±1% of TabPFN's
  mean score (E176's margin, [mimic/14](../mimic/14-wide-table.md) "Measures and rule"). Otherwise no difference.
- **Study call, over the four variants:**
  - **decoder ahead**: "better" on at least 3 of 4 and "worse" on none;
  - **TabPFN ahead**: "worse" on at least 3 and "better" on none;
  - **mixed** otherwise.
- **Beside, no call:**
  - decoder − TabPFN on `rmse_num_z` and `mae_num_z`, same rule, margin 1% of TabPFN's mean;
  - the decoder − the strong tier with TabPFN in it (ADR 0028, `opponent(frame, "strong")`);
  - TabPFN − the strong tier the runs log (`strong_live`, ADR 0028 decision 4);
  - TabPFN's fit seconds a fold, by seed. Two GPUs are involved, so this is descriptive only.
- **Meaning, fixed now:**
  - *Decoder ahead:* on `gas-drift` (MCAR) the default's lead over the logged strong tier extends to TabPFN v2. A
    sentence names one development table, MCAR, seeds 42/7/13 on two machines, and the levels called better.
  - *TabPFN ahead:* TabPFN v2 is ahead of the default on this wide table. Any sentence on E190's standing against
    "the strong tier" must then say it excluded TabPFN.
  - *Mixed:* the per-variant calls are reported as they are, and no table-level sentence is made.
  - In every case: no default change, no ADR, and nothing on `nomao`.
- **Read once,** on gorgona8, only after every check below passes, into
  `/scratch2/diogoneiss/trident-2026-12-06-wide-tabpfn/e210_read.txt`. The report refuses to read with any check
  failing.

## What it cannot say

- **Seen before this ticket:**
  - E190's whole outcome: the decoder's and every logged baseline's scores on all 12 runs, including the seed-42 and
    seed-7 runs read here. **The decoder's half of two seeds of every primary pair is already known.** Only TabPFN's
    side, and seed 13's new medusa1 runs, are unseen.
  - E190's prior look on seed 3131 at 40nan.
  - E176/E177 on `mimic-wide`: the decoder better than TabPFN on real gap patterns, and level with it under MCAR,
    where it was called better by −0.0044, under that study's margin.
  - TabPFN has never been scored on `gas-drift` on a study seed. The seed-999 smoke fold computed TabPFN's scores
    on one 20nan fold. Whether anyone looked at them: no one: the smoke script (a scratch copy that times `tabpfn_run._scorer`) printed only clocks and GPU memory; the scores were held in memory and discarded, never printed or written. They are not part of this record.
- **Not past the context** (above). This study says nothing about TabPFN where the cap binds.
- **One development table, MCAR only, three seeds.** `nomao` is left out by the user's choice, and no claim about
  wide tables follows.
- **Two machines.** Each pair is on one machine, but seed 13's decoder runs are new runs on a 5090 while seeds 42/7
  are E190's on the 3090 Ti. E205's notes found TabPFN's fills differ between these machines fold by fold without a
  shift. For seed 13, a machine effect cannot be separated from the seed; the rule's seed-agreement clause sees it
  only as one seed among three.
  - Seed 13's cells also differ from E190's in CPU threads: 8 on medusa1, against 2 per process in E190's queue
    (ticket 79). BLAS threads change fits (E206), so the CPU-fitted baselines the runs log (missForest, ICE, the
    conditional expectation, SoftImpute, and so `strong_live`) can move with the threads as well as the machine.
    The primary does not read them. The beside readings against the strong tier do.
  - TabPFN's lanes also differ in threads (4 on gorgona8, 8 on medusa1). The sidecars record them.
- **Power:** E190's intervals against the logged strong tier had half-widths of 0.004 to 0.009, wider than a 1%
  margin at these levels. "Equivalent" is therefore unlikely, and "no difference" does not mean equal.
- **Two checkouts in time.** Seed 13's cells train on today's checkout, while seeds 42 and 7 are E190's runs of
  2026-11-25. The configuration check covers `hyperparameters.json` only, so a code change since then that no
  hyperparameter names would not be seen. The cell-identity check covers the cells, not the model.
- TabPFN v2 only, as ADR 0028 pins it, not the package's v2.5 configuration.

## Machines and lanes

| machine | what | lanes | threads |
|---|---|---|---|
| gorgona8 (3090 Ti, 24 GB, 32 cores) | TabPFN, seeds 42 and 7, 8 pairs, 20nan first | one lane (a fold peaked at 23.4 GB in the smoke) | OMP/MKL/OPENBLAS 4 |
| medusa1 (two 5090, 32 GB each, 64 cores) | seed 13's four default cells, then TabPFN seed 13, 4 pairs | cells: two queues, one per card; then one TabPFN lane per card, each after its card's queue completes | OMP/MKL/OPENBLAS 8 for both |

`wide_tabpfn_run.py --units` prints the lanes:

```
gorgona8 TabPFN lane 1: gas-drift_20nan s42, gas-drift_20nan s7, gas-drift_40nan s42, gas-drift_40nan s7, gas-drift_60nan s42, gas-drift_60nan s7, gas-drift_80nan s42, gas-drift_80nan s7
medusa TabPFN lane 1: gas-drift_20nan s13, gas-drift_60nan s13
medusa TabPFN lane 2: gas-drift_40nan s13, gas-drift_80nan s13
medusa default cells (c15_queue.sh, two queues): gas-drift_20nan s13, gas-drift_40nan s13, gas-drift_60nan s13, gas-drift_80nan s13
```

(queue 1 runs 20nan then 60nan, queue 2 runs 40nan then 80nan.)

- **Before launch:**
  - On each machine, just before each launch, `nvidia-smi` and `uptime` must show the cards it uses and the CPU free.
    medusa1's GPUs are shared (the user's rule of 2026-12-05), E207 stalled there, and gorgona8's GPU was down on
    2026-12-05. The reading goes into a dated note.
  - The two new scripts reach medusa1 through GitHub (commit and push on gorgona8, `git pull` on medusa1, whose
    checkout was at 5cdd9ea).
  - On medusa1, `curl -s http://127.0.0.1:47731/health` must answer (it answered `OK` on 2026-12-06 from a
    non-interactive ssh shell, which also had `uv` on its PATH and `MLFLOW_TRACKING_URI=http://127.0.0.1:47731`). medusa1 follows: its cells log to the leader's
    store through `MLFLOW_TRACKING_URI`, which `~/.bashrc` exports before its interactive guard, and the runner
    refuses to train without it. The runs carry `host = medusa`.
  - Both machines hold the same `gas-drift` files (sha256 checked 2026-12-06), `tabpfn` 9.2.0 in `.venv`, and the v2
    weights: gorgona8 in `/scratch2/diogoneiss/tabpfn-weights`, medusa1 in `~/.cache/tabpfn`, where
    `TABPFN_MODEL_CACHE_DIR` is **not** set.
- **gorgona8, TabPFN (one lane):**

  ```
  cd /scratch2/diogoneiss/TRIDENT && S=/scratch2/diogoneiss/trident-2026-12-06-wide-tabpfn && mkdir -p $S && \
  TZ=America/Sao_Paulo CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  TABPFN_MODEL_CACHE_DIR=/scratch2/diogoneiss/tabpfn-weights \
  setsid nohup .venv/bin/python -B scripts/experiments/wide_tabpfn_run.py run $S/tabpfn 1 > $S/tabpfn-lane1.log 2>&1 < /dev/null &
  ```

- **medusa1, seed 13's default cells (two queues, one per card, E190's runner through the wrapper):**

  ```
  timeout 60 ssh medusa1 'cd /scratch/diogoneiss/TRIDENT && export TZ=America/Sao_Paulo \
    QUEUE_STATE=/scratch/diogoneiss/trident-2026-12-06-wide-tabpfn \
    QUEUE_RUNNER=scripts/experiments/wide_tabpfn_run.py QUEUE_THREADS=8 && mkdir -p $QUEUE_STATE && \
    for q in 1 2; do CUDA_VISIBLE_DEVICES=$((q-1)) setsid nohup bash scripts/experiments/c15_queue.sh $q 2 > /dev/null 2>&1 < /dev/null & done'
  ```

  `c15_queue.sh` exports `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=$QUEUE_THREADS` and logs to
  `$QUEUE_STATE/progress.log`.
- **medusa1, TabPFN seed 13 (one lane per card, each waiting for its card's queue):**

  ```
  timeout 60 ssh medusa1 'cd /scratch/diogoneiss/TRIDENT && S=/scratch/diogoneiss/trident-2026-12-06-wide-tabpfn && \
    for q in 1 2; do TZ=America/Sao_Paulo CUDA_VISIBLE_DEVICES=$((q-1)) OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
    setsid nohup bash -c "until grep -q \"queue $q: queue complete\" $S/progress.log 2>/dev/null; do sleep 300; done; \
    if grep -q \"queue $q: cell FAILED\" $S/progress.log; then echo \"queue $q had a FAILED cell: lane $q not started\"; exit 1; fi; \
    exec .venv/bin/python -B scripts/experiments/wide_tabpfn_run.py run $S/tabpfn $q" > $S/tabpfn-lane$q.log 2>&1 < /dev/null & done'
  ```

  - `c15_queue.sh` writes `queue complete` even after a cell failed. So the wait also looks for that queue's
    `cell FAILED` line, and if it finds one the card's TabPFN lane does not start (see Fallback).

  - **medusa1's cards are shared with E208** ([95](95-hybrid-utility-prauc.md)), which runs its H cells and TabPFN
    refits there. A seed-13 TabPFN lane starts on a card only when no E208 GPU stage runs on that card: the waiting
    command above is launched for a card only once E208's GPU stages on it have ended, or, if they are still running
    when the card's queue completes, it waits. This is cost-only; each start gets a dated note with `nvidia-smi`.
  - Running a TabPFN lane beside a cell on the same card would need TRIDENT's peak on the 5090 measured first: about
    11 GB per cell on the 3090 Ti, plus up to 23.4 GB for TabPFN, against 32 GB.
  - That overlap is a cost-only change, allowed with a dated note.
- **Copy back by hash,** after both medusa1 lanes print `LANE <q> on medusa complete`:
  - on medusa1, `cd $S && find results tabpfn -type f ! -name '*.partial' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS`;
  - on gorgona8, `rsync -a medusa1:/scratch/diogoneiss/trident-2026-12-06-wide-tabpfn/{SHA256SUMS,results,tabpfn} /scratch2/diogoneiss/trident-2026-12-06-wide-tabpfn/medusa1/`,
    then `sha256sum -c --quiet SHA256SUMS` there.
  - `--check` verifies the hash again for every medusa1 file it reads.

## Cost and its basis

- **TabPFN:** the smoke fold (below) took 1101 s to fit and 1829 s to predict and score, 2933 s wall, for one
  `gas-drift_20nan` fold, alone on the 3090 Ti (the CPU was shared with self-tests and mypy runs of this study's
  code).
  - A 20nan pair is five such folds, about 4.1 h.
  - Higher levels give TabPFN fewer observed rows per column but more cells to predict; neither was measured. Scaling
    by context rows times (context + asked rows), an estimate: 40nan about 0.62, 60nan about 0.34, 80nan about 0.13 of
    20nan's pace, so about 8.5 h per seed for the four levels.
  - gorgona8's eight pairs (seeds 42 and 7) on one lane: about 17 h; at 20nan's pace throughout (an upper bound),
    32.6 h.
  - medusa1's four seed-13 pairs on two lanes: about 4 to 5 h at the 3090 Ti's pace; the 5090's pace is unmeasured.
- **Seed 13's cells on medusa1:**
  - E190's cells took 3.48 to 5.22 h each on gorgona8, two sharing the 3090 Ti at 2 threads each. medusa1 has not run
    `gas-drift`, and its baseline cache is keyed by host, so the baselines are computed there.
  - Taking E190's upper end, two rounds of two cells take about 10.5 h. The TabPFN lanes follow, for roughly 15 h on medusa1.
- **gorgona8** carries only TabPFN, about 17 h (32.6 h at most), so the two machines should end
  within a few hours of each other.

## Smoke (smoke of 2026-12-06)

- One fold of `gas-drift_20nan` at seed 999 (outside the study), on gorgona8's 3090 Ti, alone on the GPU (the CPU was shared with self-tests and mypy runs of this study's code): fit 1101 s, predict and
  score 1829 s, 2933 s wall (11:28 to 12:17 GMT-3). GPU memory used, sampled every 5 s by `nvidia-smi`, peaked at
  23.4 GB of the card's 24.5 GB (torch's peak allocation 10.9 GiB), hence one TabPFN lane on the 3090 Ti. Its score is
  not part of this record.
- The wrapper itself has not run on real data. Its self-test runs the whole `run_pair` and `run_lane` path, through
  the real `recompute_folds`, on a fabricated table with a fake scorer. It covers:
  - a kill after fold 2, with the resume computing folds 3 to 5 only into the same CSV;
  - the mean/mode column;
  - each refusal: a resume on another host, a second process on a pair, no CUDA, a thread variable unset, a lane the
    machine does not have, and default cells on the wrong machine or seed.
- `wide_tabpfn_report.py --check` ran on gorgona8 on 2026-12-06 at 12:38 GMT-3, before any launch, and printed no
  score. All 16 cell-identity lines for seeds 42 and 7 passed, and so did their readout, configuration and store
  checks. The 17 problems it listed are the files and runs not yet made: the manifest, eight TabPFN files, and seed
  13's four runs and four store parents.

## Checks before the read (`wide_tabpfn_report.py --check`, no score printed)

- One finished run per (variant, seed) with five folds. Seeds 42/7 come from E190's state, seed 13 from
  `STATE/medusa1`.
- The readout is `K` at 20nan and `KC` at 40 to 80nan, and it equals the run's headline column. Each run's
  `hyperparameters.json` has `DECODE_CHECKPOINT` `induced`, and `DECODE_CALIBRATION` `none` at 20nan and `gaps` above.
- **Store** (read-only, `mlflow.db` on gorgona8, the leader): exactly one `FINISHED` non-mirror arm-`K` parent per
  pair. Seeds 42/7 come under E190's tag with `host = gorgona8`, seed 13 under `wide-table-tabpfn-2026-12-06` with
  `host = medusa`.
- **Cell identity:** `recompute_folds(naive_only=True)` reproduces each run's mean/mode `rmse_num_z` on both
  populations within 1e-9, and prints one line per pair and population when it does. It fits the mean/mode fill
  only and needs no TabPFN file, so `--check` should be run before the launch: for seeds 42/7 it shows the cells are
  E190's before the GPU hours are spent (the other lines report files not yet there).
- **The TabPFN pass's own cells:** its CSV's mean/mode `rmse_num_z` on both populations equals the run's within 1e-9.
- One TabPFN CSV per pair with folds 1 to 5 and finite `impute_score`. Its sidecar names only the pair's machine
  (`gorgona8` for 42/7, `medusa` for 13) and a GPU, never `cpu`. One tabpfn version runs throughout.
- Every medusa1 file read is in `SHA256SUMS` with its hash. An empty manifest fails every file.
- Seed 13's `hyperparameters.json` equals E190's seed-13 run's on every key both carry. Keys added since are printed
  and are not a failure.
- A failed check stops the read until it is fixed or explained in a dated note.

## Fallback

- **A TabPFN lane dies:** relaunch the same command. It resumes from the fold files, and the sidecar records the new
  session. If the old process is still alive (hung), the relaunch refuses on the pair's lock: stop the old process
  first. A fold that fails for GPU memory is rerun alone, with a dated note.
- **A default cell fails:** that card's TabPFN lane does not start, because its wait sees the `cell FAILED` line.
  - Relaunch the queue. Finished cells are skipped, the failed run stays `FAILED` in the store, and a dated note
    records it.
  - Start the card's TabPFN lane by hand only once the queue reports `queue complete` again, never beside a running
    cell. Use the same command without the wait.
- **medusa1 stops before seed 13 is whole:**
  - Seed 13 moves whole to gorgona8: E190's seed-13 runs, already there with this configuration, and a TabPFN pass
    for seed 13 on gorgona8.
  - medusa1's partial files are set aside unread.
  - In code this is one line, `MACHINE[13] = "gorgona8"` in `wide_tabpfn_run.py`: the report then reads seed 13 from
    E190's state and `STATE/tabpfn` and no longer asks for `SHA256SUMS`. The runner's self-test asserts the medusa1
    lanes and must be updated in the same commit. It is recorded in a dated note before the read.
- **gorgona8's GPU fails** (as on 2026-12-05): seeds 42/7 wait. They cannot move to medusa1 without rerunning their
  cells there, which needs the user's go.

## Read once

```
cd /scratch2/diogoneiss/TRIDENT && S=/scratch2/diogoneiss/trident-2026-12-06-wide-tabpfn && \
uv run --python 3.11 python -B scripts/experiments/wide_tabpfn_report.py --check > $S/check.out 2>&1 && \
uv run --python 3.11 python -B scripts/experiments/wide_tabpfn_report.py > $S/e210_read.txt 2>&1
```

The printout goes into the Outcome unedited.

## Note (2026-12-06 13:34 GMT-3): launch readings

- 12:46 GMT-3, gorgona8: GPU 1 MiB, 0%; load 1.67. TabPFN lane 1 launched at 12:46:52 (seeds 42 and 7).
- 12:46 GMT-3, medusa1: both cards 2 MiB, 0%; load 0.13; the leader's `/health` answered OK from medusa1;
  `MLFLOW_TRACKING_URI` set; hostname `medusa`. `--todo 1 2` and `--todo 2 2` listed two cells each. The two queues
  started at 12:47:08. At about 12:50 the leader's store held two RUNNING non-mirror parents, host `medusa`, under the
  new tag.
- E208's smoke ran on both medusa1 cards beside seed 13's cells from 12:47 to 13:22 (cost only). E209's smoke and lanes
  share gorgona8's CPU with lane 1.

## Note (2026-12-06 18:05 GMT-3): seed 13's cells done; TabPFN waiter

- medusa1: `gas-drift_40nan` s13 done 15:22, `20nan` 15:39, `80nan` 17:21, `60nan` 17:55 GMT-3; both queues logged
  `queue complete` and no `cell FAILED`.
- E208 started on both cards at 17:55. By the card-sharing rule above, the seed-13 TabPFN lanes wait: a script,
  `/scratch/diogoneiss/trident-2026-12-06-wide-tabpfn/tabpfn_wait.sh`, replaces the ticket's wait command. It waits
  for E208's `repro: ended`, `chain halted` or `CHAIN DONE`, records `nvidia-smi` in `tabpfn-wait.log`, then starts
  each card's lane only if its queue completed without a FAILED cell, with the registered threads (8) and device.
- gorgona8: `gas-drift_20nan` s42 done in 15,287 s (5 folds, none resumed), against 4.1 h projected.

## Note (2026-12-07 07:54 GMT-3): all lanes done; checks before the read (no score)

- medusa1: the waiter started both seed-13 TabPFN lanes at 21:51 GMT-3 on 2026-12-06, once E208's GPU stages had
  ended (both cards 2 MiB, 0%). Lane 2 complete 23:46 (40nan 5216 s, 80nan 1681 s), lane 1 complete 00:53 on
  2026-12-07 (20nan 7854 s, 60nan 2966 s). No FAILED line, no traceback.
- gorgona8: lane 1 complete 07:49 GMT-3 on 2026-12-07, eight pairs, none resumed: 20nan 15287 / 15210 s, 40nan
  9950 / 9907 s, 60nan 5740 / 5689 s, 80nan 3167 / 3141 s (s42 / s7). The 5090 ran each level about 1.9 times faster.
- Copy back by hash at 00:55 on 2026-12-07: `SHA256SUMS` on medusa1 lists 104 files (no `.partial`), rsync to
  `$S/medusa1/`, `sha256sum -c --quiet` exit 0.
- The gorgona8 sidecars record the checkout's HEAD at each pair's start (861a2d6, a871abe, 885ce69, fcf2fed): the
  lane process ran from 861a2d6 throughout, and `git diff --stat 861a2d6 HEAD -- scripts/ src/` is empty, so only
  docs changed in between.
- `wide_tabpfn_report.py --check`, exit 0, stderr empty, stdout in `$S/check.out` (65 lines; summarised here, the file kept unedited:
  every pair's masked and induced cells are the run's within 1e-9 for the run and for TabPFN's CSV; readouts K at
  20nan and KC above; seed 13's configuration equal to E190's on 33 keys, none added or gone; folds 1 to 5 on every
  pair; seeds 42/7 TabPFN on the 3090 Ti, threads 4; seed 13 on the 5090, threads 8; tabpfn 9.2.0 throughout). Last
  line: `CHECKS: 0 problem(s)`.

## Outcome (2026-12-07 07:57 GMT-3): decoder ahead (4 of 4 better, none worse)

- Read once, 2026-12-07 07:56 to 07:57 GMT-3, on gorgona8 (`wide_tabpfn_report.py`, exit 0, stderr empty, into
  `/scratch2/diogoneiss/trident-2026-12-06-wide-tabpfn/e210_read.txt`); its checks repeat `--check` with 0 problems.
- **Primary, decoder − TabPFN v2 on the induced `impute_score` (lower is better), 15 fold pairs each:** better at all
  four levels, every seed's mean negative on every variant, seed 13 included:
  20nan −0.0417 [−0.0514, −0.0320], 40nan −0.0400 [−0.0516, −0.0284], 60nan −0.0421 [−0.0489, −0.0354],
  80nan −0.0530 [−0.0571, −0.0489].
- **Study call: decoder ahead** (better 4, no difference 0, worse 0). The study-level rule ("better" on at least 3 of
  4 and "worse" on none) was chosen by me, the agent, at pre-registration, not by the user.
- **Meaning as registered:** on `gas-drift` (MCAR), the default's lead over the logged strong tier extends to TabPFN
  v2: one development table (ADR 0026, so not confirmation), MCAR, seeds 42/7/13 on two machines, better at 20, 40,
  60 and 80nan. **At 20nan there is no lead over the strong tier to extend** (E190 put the default ahead of it at 40
  to 80nan only, and the beside reading here is no difference at 20nan): there it is only better than TabPFN. And
  TabPFN is itself behind the logged strong tier at 20 to 60nan, so at those levels it is not the hardest opponent on
  this table.
- **Beside, no call:**
  - `rmse_num_z` repeats the primary on all four levels.
  - **`mae_num_z` does not:** the decoder is worse than TabPFN by `mae_num_z` at 20nan (+0.0131), 40nan (+0.0123)
    and 60nan (+0.0083), better at 80nan (−0.0069), beside and no call. The primary tracks `rmse_num_z` on this
    all-numerical table.
  - Against the strong tier with TabPFN in it (ADR 0028): no difference at 20nan (−0.0080 [−0.0161, +0.0001], the
    best by run ICE or missForest), better at 40 to 80nan. TabPFN against the strong tier the runs log: worse at 20 to
    60nan, better at 80nan. Both strong-tier readings mix thread settings (CPU-fitted baselines at 2 threads in E190's
    runs, 8 in seed 13's), as the ticket says.
  - TabPFN's fit seconds a fold, descriptive: 1241 / 1225 / 793 at 20nan down to 150 / 146 / 117 at 80nan
    (s42 / s7 on the 3090 Ti, s13 on the 5090).
- **What it cannot say** (restated): the decoder's half of seeds 42 and 7 was known from E190; seed 13 differs in
  seed, machine, threads and checkout date at once (here its sign agrees with the other two on every variant, so
  nothing rests on it alone); the row cap never binds on `gas-drift`, so nothing is said about TabPFN past its
  context; TabPFN v2 only; nothing on `nomao`. No number here is set against E176, E177 or E190, and E190's call
  against the bar is untouched.
- **Conclusion:** on `gas-drift` under MCAR, the default's induced `impute_score` is better than TabPFN v2's at all
  four levels (at 20nan without a lead over the strong tier); the decoder is worse than TabPFN by `mae_num_z` at 20
  to 60nan (beside, no call). No default and no ADR change. Whether the study
  counts as complete is the user's call.

Printout, unedited (`e210_read.txt` whole):

```
gas-drift_20nan s42: masked cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_20nan s42: induced cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_20nan s42: TabPFN's masked cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_20nan s42: TabPFN's induced cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_20nan s42: run 20261125_133629, readout K; TabPFN on gorgona8 NVIDIA GeForce RTX 3090 Ti torch 2.11.0+cu128 tabpfn 9.2.0 {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'CUDA_VISIBLE_DEVICES': '0', 'TABPFN_MODEL_CACHE_DIR': '/scratch2/diogoneiss/tabpfn-weights', 'TZ': 'America/Sao_Paulo'} commit 861a2d6 folds [1, 2, 3, 4, 5]
gas-drift_20nan s7: masked cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_20nan s7: induced cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_20nan s7: TabPFN's masked cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_20nan s7: TabPFN's induced cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_20nan s7: run 20261126_075244, readout K; TabPFN on gorgona8 NVIDIA GeForce RTX 3090 Ti torch 2.11.0+cu128 tabpfn 9.2.0 {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'CUDA_VISIBLE_DEVICES': '0', 'TABPFN_MODEL_CACHE_DIR': '/scratch2/diogoneiss/tabpfn-weights', 'TZ': 'America/Sao_Paulo'} commit a871abe folds [1, 2, 3, 4, 5]
gas-drift_20nan s13: configuration equal to E190's on 33 keys; added since: []; gone: []
gas-drift_20nan s13: masked cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_20nan s13: induced cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_20nan s13: TabPFN's masked cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_20nan s13: TabPFN's induced cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_20nan s13: run 20261206_124711, readout K; TabPFN on medusa NVIDIA GeForce RTX 5090 torch 2.11.0+cu128 tabpfn 9.2.0 {'OMP_NUM_THREADS': '8', 'MKL_NUM_THREADS': '8', 'OPENBLAS_NUM_THREADS': '8', 'CUDA_VISIBLE_DEVICES': '0', 'TABPFN_MODEL_CACHE_DIR': None, 'TZ': 'America/Sao_Paulo'} commit 861a2d6 folds [1, 2, 3, 4, 5]
gas-drift_40nan s42: masked cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_40nan s42: induced cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_40nan s42: TabPFN's masked cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_40nan s42: TabPFN's induced cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_40nan s42: run 20261125_184932, readout KC; TabPFN on gorgona8 NVIDIA GeForce RTX 3090 Ti torch 2.11.0+cu128 tabpfn 9.2.0 {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'CUDA_VISIBLE_DEVICES': '0', 'TABPFN_MODEL_CACHE_DIR': '/scratch2/diogoneiss/tabpfn-weights', 'TZ': 'America/Sao_Paulo'} commit 885ce69 folds [1, 2, 3, 4, 5]
gas-drift_40nan s7: masked cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_40nan s7: induced cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_40nan s7: TabPFN's masked cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_40nan s7: TabPFN's induced cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_40nan s7: run 20261126_075244, readout KC; TabPFN on gorgona8 NVIDIA GeForce RTX 3090 Ti torch 2.11.0+cu128 tabpfn 9.2.0 {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'CUDA_VISIBLE_DEVICES': '0', 'TABPFN_MODEL_CACHE_DIR': '/scratch2/diogoneiss/tabpfn-weights', 'TZ': 'America/Sao_Paulo'} commit fcf2fed folds [1, 2, 3, 4, 5]
gas-drift_40nan s13: configuration equal to E190's on 33 keys; added since: []; gone: []
gas-drift_40nan s13: masked cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_40nan s13: induced cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_40nan s13: TabPFN's masked cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_40nan s13: TabPFN's induced cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_40nan s13: run 20261206_124711, readout KC; TabPFN on medusa NVIDIA GeForce RTX 5090 torch 2.11.0+cu128 tabpfn 9.2.0 {'OMP_NUM_THREADS': '8', 'MKL_NUM_THREADS': '8', 'OPENBLAS_NUM_THREADS': '8', 'CUDA_VISIBLE_DEVICES': '1', 'TABPFN_MODEL_CACHE_DIR': None, 'TZ': 'America/Sao_Paulo'} commit 861a2d6 folds [1, 2, 3, 4, 5]
gas-drift_60nan s42: masked cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_60nan s42: induced cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_60nan s42: TabPFN's masked cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_60nan s42: TabPFN's induced cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_60nan s42: run 20261125_231831, readout KC; TabPFN on gorgona8 NVIDIA GeForce RTX 3090 Ti torch 2.11.0+cu128 tabpfn 9.2.0 {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'CUDA_VISIBLE_DEVICES': '0', 'TABPFN_MODEL_CACHE_DIR': '/scratch2/diogoneiss/tabpfn-weights', 'TZ': 'America/Sao_Paulo'} commit fcf2fed folds [1, 2, 3, 4, 5]
gas-drift_60nan s7: masked cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_60nan s7: induced cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_60nan s7: TabPFN's masked cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_60nan s7: TabPFN's induced cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_60nan s7: run 20261126_124600, readout KC; TabPFN on gorgona8 NVIDIA GeForce RTX 3090 Ti torch 2.11.0+cu128 tabpfn 9.2.0 {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'CUDA_VISIBLE_DEVICES': '0', 'TABPFN_MODEL_CACHE_DIR': '/scratch2/diogoneiss/tabpfn-weights', 'TZ': 'America/Sao_Paulo'} commit fcf2fed folds [1, 2, 3, 4, 5]
gas-drift_60nan s13: configuration equal to E190's on 33 keys; added since: []; gone: []
gas-drift_60nan s13: masked cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_60nan s13: induced cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_60nan s13: TabPFN's masked cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_60nan s13: TabPFN's induced cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_60nan s13: run 20261206_153959, readout KC; TabPFN on medusa NVIDIA GeForce RTX 5090 torch 2.11.0+cu128 tabpfn 9.2.0 {'OMP_NUM_THREADS': '8', 'MKL_NUM_THREADS': '8', 'OPENBLAS_NUM_THREADS': '8', 'CUDA_VISIBLE_DEVICES': '0', 'TABPFN_MODEL_CACHE_DIR': None, 'TZ': 'America/Sao_Paulo'} commit 861a2d6 folds [1, 2, 3, 4, 5]
gas-drift_80nan s42: masked cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_80nan s42: induced cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_80nan s42: TabPFN's masked cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_80nan s42: TabPFN's induced cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_80nan s42: run 20261126_032828, readout KC; TabPFN on gorgona8 NVIDIA GeForce RTX 3090 Ti torch 2.11.0+cu128 tabpfn 9.2.0 {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'CUDA_VISIBLE_DEVICES': '0', 'TABPFN_MODEL_CACHE_DIR': '/scratch2/diogoneiss/tabpfn-weights', 'TZ': 'America/Sao_Paulo'} commit fcf2fed folds [1, 2, 3, 4, 5]
gas-drift_80nan s7: masked cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_80nan s7: induced cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_80nan s7: TabPFN's masked cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_80nan s7: TabPFN's induced cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_80nan s7: run 20261126_123541, readout KC; TabPFN on gorgona8 NVIDIA GeForce RTX 3090 Ti torch 2.11.0+cu128 tabpfn 9.2.0 {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'CUDA_VISIBLE_DEVICES': '0', 'TABPFN_MODEL_CACHE_DIR': '/scratch2/diogoneiss/tabpfn-weights', 'TZ': 'America/Sao_Paulo'} commit fcf2fed folds [1, 2, 3, 4, 5]
gas-drift_80nan s13: configuration equal to E190's on 33 keys; added since: []; gone: []
gas-drift_80nan s13: masked cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_80nan s13: induced cells are the run's (mean/mode rmse_num_z within 1e-09 on 5 folds)
gas-drift_80nan s13: TabPFN's masked cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_80nan s13: TabPFN's induced cells are the run's (mean/mode rmse_num_z within 1e-09)
gas-drift_80nan s13: run 20261206_152235, readout KC; TabPFN on medusa NVIDIA GeForce RTX 5090 torch 2.11.0+cu128 tabpfn 9.2.0 {'OMP_NUM_THREADS': '8', 'MKL_NUM_THREADS': '8', 'OPENBLAS_NUM_THREADS': '8', 'CUDA_VISIBLE_DEVICES': '1', 'TABPFN_MODEL_CACHE_DIR': None, 'TZ': 'America/Sao_Paulo'} commit 861a2d6 folds [1, 2, 3, 4, 5]
CHECKS: 0 problem(s)
gas-drift_20nan: decoder (K) 0.1396, TabPFN 0.1813, 15 fold pairs
  PRIMARY decoder - TabPFN, impute_score (margin 0.0018): -0.0417 [-0.0514, -0.0320], by seed -0.0390, -0.0455, -0.0406 -> better
  beside, decoder - TabPFN, rmse_num_z: -0.0419 [-0.0517, -0.0321], by seed -0.0393, -0.0456, -0.0408 -> better
  beside, decoder - TabPFN, mae_num_z: +0.0131 [+0.0117, +0.0145], by seed +0.0138, +0.0128, +0.0127 -> worse
  beside, decoder - strong tier with TabPFN (ADR 0028), best by run ['ice', 'missforest']: -0.0080 [-0.0161, +0.0001], by seed -0.0041, -0.0093, -0.0105 -> none
  beside, TabPFN - strong_live, best by run ['ice', 'missforest']: +0.0337 [+0.0246, +0.0429], by seed +0.0350, +0.0361, +0.0301 -> worse
  TabPFN fit seconds a fold, by seed: s42 (gorgona8) 1241, s7 (gorgona8) 1225, s13 (medusa) 793
gas-drift_40nan: decoder (KC) 0.1582, TabPFN 0.1982, 15 fold pairs
  PRIMARY decoder - TabPFN, impute_score (margin 0.0020): -0.0400 [-0.0516, -0.0284], by seed -0.0404, -0.0430, -0.0366 -> better
  beside, decoder - TabPFN, rmse_num_z: -0.0404 [-0.0523, -0.0285], by seed -0.0409, -0.0433, -0.0370 -> better
  beside, decoder - TabPFN, mae_num_z: +0.0123 [+0.0094, +0.0152], by seed +0.0132, +0.0108, +0.0131 -> worse
  beside, decoder - strong tier with TabPFN (ADR 0028), best by run ['missforest']: -0.0117 [-0.0203, -0.0031], by seed -0.0076, -0.0175, -0.0099 -> better
  beside, TabPFN - strong_live, best by run ['missforest']: +0.0283 [+0.0200, +0.0366], by seed +0.0327, +0.0255, +0.0267 -> worse
  TabPFN fit seconds a fold, by seed: s42 (gorgona8) 719, s7 (gorgona8) 710, s13 (medusa) 504
gas-drift_60nan: decoder (KC) 0.1650, TabPFN 0.2072, 15 fold pairs
  PRIMARY decoder - TabPFN, impute_score (margin 0.0021): -0.0421 [-0.0489, -0.0354], by seed -0.0421, -0.0470, -0.0373 -> better
  beside, decoder - TabPFN, rmse_num_z: -0.0423 [-0.0492, -0.0353], by seed -0.0423, -0.0471, -0.0375 -> better
  beside, decoder - TabPFN, mae_num_z: +0.0083 [+0.0059, +0.0107], by seed +0.0074, +0.0068, +0.0107 -> worse
  beside, decoder - strong tier with TabPFN (ADR 0028), best by run ['missforest']: -0.0351 [-0.0415, -0.0286], by seed -0.0340, -0.0396, -0.0315 -> better
  beside, TabPFN - strong_live, best by run ['missforest']: +0.0071 [+0.0010, +0.0131], by seed +0.0081, +0.0073, +0.0059 -> worse
  TabPFN fit seconds a fold, by seed: s42 (gorgona8) 324, s7 (gorgona8) 314, s13 (medusa) 231
gas-drift_80nan: decoder (KC) 0.2465, TabPFN 0.2995, 15 fold pairs
  PRIMARY decoder - TabPFN, impute_score (margin 0.0030): -0.0530 [-0.0571, -0.0489], by seed -0.0536, -0.0539, -0.0515 -> better
  beside, decoder - TabPFN, rmse_num_z: -0.0531 [-0.0575, -0.0487], by seed -0.0537, -0.0539, -0.0516 -> better
  beside, decoder - TabPFN, mae_num_z: -0.0069 [-0.0079, -0.0059], by seed -0.0066, -0.0083, -0.0058 -> better
  beside, decoder - strong tier with TabPFN (ADR 0028), best by run ['tabpfn']: -0.0530 [-0.0571, -0.0489], by seed -0.0536, -0.0539, -0.0515 -> better
  beside, TabPFN - strong_live, best by run ['condexp']: -0.0986 [-0.1029, -0.0942], by seed -0.0980, -0.0984, -0.0992 -> better
  TabPFN fit seconds a fold, by seed: s42 (gorgona8) 150, s7 (gorgona8) 146, s13 (medusa) 117
STUDY, decoder against TabPFN v2 over 4 variants: better 4 / no difference 0 / worse 0 (fold-pair t, seed agreement) -> decoder ahead (margin 1% of TabPFN's mean)
```

## Decision (2026-12-07 21:24 GMT-3)

The user classes E210 complete ("Completo"): for `gas-drift` under MCAR, the question asked; T68's row-cap question stays open.

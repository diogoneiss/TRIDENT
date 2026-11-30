# ADR 0026: The confirmation protocol and its splits

- **Status:** **accepted on 2026-11-30, 18:15 GMT-3** by the user: "escreva o 3", the third of the open calls the agent had listed
  that day, which was to write this ADR (an open item of the amendment of
  [ticket 04](../tickets/imputation-protocol/04-confirmation.md)).
  - It records three decisions already taken, on the dates given below, and adds none.
  - A sentence marked *reading* is the agent's, not the user's.
- **Builds on:**
  - E44 and its ticket, [imputation-protocol/04](../tickets/imputation-protocol/04-confirmation.md), where this
    rule lived until now;
  - the [plan of 2026-10-17](../plans/2026-10-17-experiment-improvements.md), which reserved this number and
    proposed its option A (D13);
  - ADRs 0013 to 0015 and 0019, the configuration E44 froze;
  - the wide tables' roles, recorded in `datasets/build_wide_tables.py`.
- **It changes no code, no default and no recorded read.**
- **Corrected on 2026-11-30 18:17 GMT-3, before the user read it:** decision 1 is scoped to E44 (it had been written as a rule
  for every confirmation); the Context says which defaults the 21 variants decided and how ADR 0027 was reached.

## Context

- **Development.** The defaults E44 froze were chosen on 21 variants of nine tables
  (`DEVELOPMENT` in `scripts/experiments/thesis_table.py`), on seeds 42/7/13, 101/202/303 and 404/505/606:
  - `kr-vs-kp`, `spambase` and `credit-g` at 20, 40, 60 and 80nan;
  - `vehicle`, `biodeg` and `kc2` at 20 and 60nan;
  - `pendigits`, `letter` and `electricity` at 20nan.
- **Confirmation, as E44 ran it (2026-10-17).** The 15 variants on disk that no decision had used
  (`VARIANTS` in `scripts/experiments/confirmation_report.py`), on seeds 707/808/909:
  - `pendigits`, `letter` and `electricity` at 40, 60 and 80nan;
  - `vehicle`, `biodeg` and `kc2` at 40 and 80nan.
  - Its ticket stated the limit in advance: new draws and levels of 6 of the 9 development tables, not new
    tables.
- **How a run is split** (`build_folds` in `src/training/data.py`):
  - the test folds are `StratifiedKFold` with 5 folds, shuffled by the run's seed, on the table's rows and
    labels;
  - the validation rows are a stratified tenth of the table, taken from each fold's training part by the same
    seed;
  - the scored cells are the gaps induced on a fold's rows at `EVAL_MASK_RATE` 0.2;
  - the variants of one table hold the same rows and labels in the same order, and differ in the gap mask
    only. Each level's mask is drawn on its own (`datasets/generate_splits.py`, seed 42 plus the level).
- **So what crosses from one side to the other is selection, not weights.** No model passes between runs: each
  run trains on its own folds. A default chosen on `biodeg_20nan` was chosen on the rows and labels that
  `biodeg_40nan` is scored on.
- **The 15 variants are no longer unused.** By script from the store on 2026-11-30, imputation runs under 23
  other `experiment` tags read them after E44. Three decisions are verified to rest on them:
  - ADR 0027 (the calibration at 40% missing and above) was decided after E44's read, on E40, E43 and E44; E44
    moved its threshold from 60 to 40%;
  - ADR 0036 (the large batch) was tested on `pendigits`, `letter` and `electricity` at 20 to 80nan;
  - ADR 0037 (the bigger encoder) was adopted on `pendigits` and `letter` at 40 and 60nan.
  - The other tags were not audited one by one.

## Decision

1. **E44 was run under this protocol** (the design its ticket fixed before launch, 2026-10-17, as the plan
   recommended in D11 to D14):
   - a configuration frozen before the first cell, named by its ADRs, each cell's resolved configuration
     printed;
   - seeds no run in the store has used;
   - the measure, the rule and its thresholds written before the first cell, and one read;
   - the same splits as the development set (the plan's option A): `StratifiedKFold` with 5 folds, no
     grouped splits. A row whose complete feature vector also appears in its training fold is not removed;
     the twin and no-twin scores are read beside the primary.
   - *Reading:* this is the model for a later confirmation, not a rule the user set for all of them. E191, the
     confirmation on `nomao`, kept the frozen configuration, the rule before the first cell and the one read,
     and ran seeds 42/7/13, new to that table but not to the store.
2. **Among the wide tables, `gas-drift` is the development table and `nomao` the confirmation table** (the
   user, 2026-11-25): options are developed on `gas-drift` and confirmed on `nomao`; nothing is tuned or
   chosen on `nomao`.
3. **Levels of one table on both sides still leak, so `biodeg` is a confirmation table, whole** (the user,
   2026-11-30: "mova alguma tabela pra ficar 100% em confirmação, niveis diferentes de missingness ainda
   cosntitui vazamento"). From that date nothing is tuned, chosen or developed on `biodeg`.
   - *Reading:* `biodeg` was the agent's pick, left to it by the user. `kc2` was offered as the alternative
     and neither taken nor refused.
   - *Reading:* "100%" covers every variant of the table (the five MCAR levels and the 26 MAR, MNAR and
     redrawn files) and both tasks, since the classification runs use the same rows and labels.

## Not decided

- Whether the thesis's development table drops `biodeg`'s two rows (`biodeg_20nan`, `biodeg_60nan`).
- Whether `kc2` replaces `biodeg`: it is the less used of the two and has half the rows, with a third of its
  scored cells twins (the ticket's correction of 2026-11-30).
- Whether a table never run joins the confirmation side.
- The role from now on of E44's 13 variants that are not `biodeg`'s. They stay what the ticket called them,
  new draws and levels of development tables, and later decisions have read them.
- The tables with no role under this ADR: the MIMIC tables and `synthblock`.
- The thesis's wording of E44's result.

## Consequences

- **Two tables are held out as tables, and they are not equally clean.**
  - `nomao` was never developed on.
  - `biodeg` is held out from 2026-11-30 only. Its 20 and 60nan levels are among the 21 development variants
    behind the frozen defaults, the store holds 469 imputation and 221 classification parent runs on it, and
    `biodeg_60nan` was a screening variant of E37 (the architecture screening). A result on `biodeg` is a
    confirmation on a table the defaults have seen.
- **Development loses `biodeg`'s mechanism files:** the MNAR slopes and most of its 26 files off MCAR. A
  mechanism study develops on the other tables' families.
- **E44 stands as recorded,** with the limit its ticket stated: it tested new draws and levels.
- **Nothing in the code enforces this.** `DEVELOPMENT` and `VARIANTS` keep their lists, because they
  reproduce recorded reads; a study that reads `biodeg` or `nomao` to choose something breaks this ADR
  without any test failing.

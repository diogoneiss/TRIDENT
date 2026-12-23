# B2 one component at a time on Block 2 (E239), and B2 on gas-drift (E240); pre-registered 2026-12-22 GMT-3

Written and committed before any cell of either study ran. Follows [119](119-b2-follow-up.md) and
[120](120-baselines-and-downstream.md); changes nothing in their Outcomes. B2 is [`configs/b2.json`](../../../configs/b2.json).

- **The user's go (2026-12-22), verbatim excerpts:** "gosto da ideia de fazer o 1 e 2 [Huber, ablation], assim como rodar em
  outras tabelas que nao rodamos ... nomao ou gas drift, escolha uma delas para rodar tb"; "quero rodar em paralelo na
  medusa (aqui) e no slurm". The choice of gas-drift, the arms and the rules below are the agent's.
- Both use E236's folds and protocol: 5 folds, seeds 7001–7003, `EVAL_MASK_RATE` 0.2, `FOLD_PREPROCESSING fold`,
  `stage=confirm`, Nadeau–Bengio per-variant intervals on `impute_score`.
- **Tally rule** (E236's, `tally_call`), over n variants for A against B: supported if A is better on ≥ n/2 and worse on
  ≤ 1; refuted if worse on more than better; mixed otherwise.
- A FAILED cell is reported and not rerun without the user's go. Each study is read once, when all its cells are done,
  with a reader committed with its selftest before that read.

## E239 · Ablation of B2, on the SLURM cluster

E236's Block 2 ablation moved several components at once (v1+row to B2 changed PLE, GELU, pre-training and the decode
length together). Here each arm is B2 with one key changed:

| experiment | change to `config=b2` | question |
|---|---|---|
| `e239-norow` | `MASK_RULE=dynamic` | per-row mask rates |
| `e239-nople` | `NUMERICAL_EMBEDDING=linear` | piecewise-linear embedding |
| `e239-nogelu` | `ACTIVATION=relu` | GELU |
| `e239-pre` | `EPOCHS_PRE=300` | adding pre-training back, same 750 decode epochs |

- **Grid:** `pendigits`, `letter`, `vehicle`, `biodeg` × MCAR 20/40/60/80nan × 3 seeds: 48 cells an arm, 192 in all.
- **B2 itself is reused** from `e236-b2-b2` (medusa1), gated by two reference cells on the cluster, `e239-ref`
  `vehicle_60nan` and `pendigits_60nan`, seed 7001. If every score column of both equals medusa1's, B2 is reused; if not, B2's
  48 cells also run on the cluster (`e239-b2`) and are the ones compared.
- **Calls, one per arm, tally rule over the 16 variants with A = B2, B = the arm.** Supported: the component helps (for
  `e239-pre`: leaving pre-training out helps). Refuted: B2 is better without that choice. Mixed: no detectable effect.
- **Beside, no call:** the same tallies by rate; MAE, `dist_score`, training seconds; `e239-pre` against v2
  (`e236-b2-v2`), which differ only in decode epochs (750 against 450).
- **Not held out:** B2 was chosen on Block 2 and every table here has been read. The study explains B2; it chooses
  nothing. One change at a time does not measure interactions.

## E240 · B2 on gas-drift, on medusa1

A wide, all-numerical table (13,895 rows, 128 columns), wider than any table B2 has run on.

- **Grid:** `gas-drift` MCAR 20/40/60/80nan × 3 seeds: 12 B2 cells (`e240-b2`, `config=b2`).
- **Opponents, same folds:** the live baselines of the run (every classic, the bar, `strong_live`); TabPFN v2; MaCoDE and
  ReMasker (paper re-mask), each 12 offline items under fold preprocessing, with fills, in
  `/scratch/diogoneiss/explore/e240-offline/`. Mean/mode must equal the runs' own (rtol 1e-6) or the CSV is excluded.
- **Calls, tally rule over the 4 variants, A = B2:** against the bar, missForest, `strong_live`, TabPFN v2, MaCoDE,
  ReMasker. MAE, RMSE, `dist_score` and the single classics beside, no call.
- **Two reads:** B2, live baselines and TabPFN v2 once those are complete; MaCoDE and ReMasker once theirs are. No call is
  redone in the second.
- **Disclosures:** the older decoder had already beaten TabPFN v2 (E210, E222) and the bar (E222) on this table, on seeds
  42, 7 and 13, and the table was used for development, so this is not a fresh table and a win was expected when it was
  chosen. `nomao` was the alternative; it was left out because eight anomalous rows dominate its squared error at 60 and
  80nan (E191). Four variants of one table say nothing about other wide tables.

- **Amendment 2026-12-22 01:23 GMT-3, before any MaCoDE or ReMasker item ran:** on the user's word ("acho que faz sentido
  rodar macode e remasker na gas drift no slurm tambem"), those 24 items run on the SLURM cluster, not medusa1. State goes to
  `/scratch/diogoneiss/explore/e240-slurm/{macode,remasker}/` instead of `e240-offline/`; same commit (`82837bd`), runners
  and flags. Two reference items (`vehicle_60nan` 7001, one per method) must equal `e238-offline`'s, apart from seconds.
  Everything else in E240 stays on medusa1.

- **Amendment 2026-12-22 02:27 GMT-3, no E239 cell finished and no score read:** the four E239 jobs (started 01:30 to 01:36,
  8 CPUs each) trained fold 1 and then stalled in the live baselines. LightGBM and missForest open 8 threads per cell, 32
  on 8 CPUs, and OpenMP's idle threads spin. Reproduced on medusa1: four fits pinned to 8 cores did not end in 90 s; with
  `OMP_WAIT_POLICY=PASSIVE` they took 19 s, and the fills were identical to an unpinned run's. The jobs are to be cancelled
  and the same lists resubmitted whole, with that variable; commit, configurations and rules do not change.
- **Reference items of `e240-slurm`:** both equal `e238-offline`'s in every column but seconds, and all ten fills files
  byte for byte.

- **Amendment 2026-12-22 12:30 GMT-3, no score of E240 read:** medusa1's card 0 dropped off the bus at about 12:23
  ("Unable to determine the device handle for GPU0"), as on 2026-12-20, and no new process can open CUDA on either card. The
  12 B2 cells had finished at 11:03. Of the 12 TabPFN v2 items, `gas-drift_20nan` 7001 died after two folds with a CUDA error, ten failed
  at start (TabPFN refuses to run on the CPU, so none left a CSV), and `gas-drift_40nan` 7001 was already running on card 1
  and is left to finish there. The 11 lost items wait for the user's word: the SLURM cluster (lists
  `/scratch/diogoneiss/explore/e240-lists/tabpfn-{7001,7002,7003}.txt`, output `e240-slurm/tabpfn/`, commit `82837bd`) or a
  rebooted medusa1. If they run on the cluster, the two fills files that `gas-drift_20nan` 7001 left in `e240-offline/tabpfn/fills` are the
  reference: the cluster's must equal them. The first read still waits for all 12 items.
- **`e239-ref`:** both cells equal `e236-b2-b2`'s in every column but seconds, so B2 is reused and `e239-b2` does not run.

- **Amendment 2026-12-22 15:50 GMT-3, no score of E239 or E240 read:** on the user's word, the 11 lost TabPFN v2 items run on
  the SLURM cluster (`e240-slurm/tabpfn/`, started 13:31 to 13:37). The cluster's fills of `gas-drift_20nan` 7001 folds 1 and 2
  equal medusa1's byte for byte, and `gas-drift_40nan` 7001 had finished on medusa1 at 12:29, so that item is read from
  `e240-offline/tabpfn/` and the other 11 from `e240-slurm/tabpfn/`.
- **Reader, committed with its selftest before either study's read:** `scripts/explore/e239_e240_read.py` (`ablation`;
  `gas-drift 1`; `gas-drift 2`). It prints coverage only while a cell or item is open, FAILED or failing a check, so a FAILED cell or a
  mismatching CSV stops the read until the user decides. The two gas-drift reads do not depend on each other's items.

- **Amendment 2026-12-22 16:44 GMT-3, no score of E239 or E240 read, no cell of these two arms finished anywhere:** the user
  asked to speed the queue up ("eu quero acelerar a fila! veja o que podemos adiantar"). The two arms still waiting on the cluster,
  `e239-nogelu` and `e239-pre`, run on medusa1 (rebooted at 15:51, both cards back) as `e239-nogelu-medusa1` and
  `e239-pre-medusa1`: same commit (`82837bd`, the snapshot E240 ran from), configurations, grid and seeds, 4 cells a card,
  `OMP_WAIT_POLICY=PASSIVE`. `e239-ref` showed both machines give identical scores. The reader takes these two arms from the
  new names only; anything the cluster's copies (103316, 103317) may write is not read. If a card drops again the workers stop,
  and the unfinished cells go back to the user.

- **Amendment 2026-12-22 16:56 GMT-3, no cell of `e239-pre` started on medusa1, no score read:** on the user's word, that arm is split
  to end sooner. Its 12 20nan cells stay on medusa1 (`e239-pre-medusa1`); the 36 at 40, 60 and 80nan go to the SLURM cluster as
  `e239-pre-slurm`, in three jobs. `vehicle_20nan` 7001 also runs there as `e239-ref-pre`, because `e239-ref` had no pre-training stage
  to compare: its difference from medusa1's cell is reported, and if any score column differs, the arm's machine split is a caveat of
  its call. The reader joins both directories and refuses a cell finished in both.

## Outcome

**E240, second registered read (2026-12-22 17:30 GMT-3; MaCoDE and ReMasker; taken before the TabPFN v2 read, which still waits for
its items).** All 12 cells and 24 items in, every check passed. Full tables:
[`docs/reports/e240-gas-drift-macode-remasker.md`](../../reports/e240-gas-drift-macode-remasker.md).

- **B2 against MaCoDE: supported (B2 ahead)**, better / none / worse 4 / 0 / 0 of 4; median `impute_score` gap −32.0%.
- **B2 against ReMasker: supported (B2 ahead)**, 3 / 1 / 0 of 4; median gap −20.3%, shrinking with the rate: −55.9% at 20nan, −30.1% at
  40nan, −10.4% at 60nan, +4.2% (no detectable difference) at 80nan, where ReMasker's MAE is better (B2 +14.1%, worse).
- MAE against MaCoDE is close: median −4.2%, 2 / 2 / 0.

**E240, first registered read (2026-12-22 19:12 GMT-3; live baselines and TabPFN v2).** All 12 TabPFN v2 items in, every check
passed. Full tables: [`docs/reports/e240-gas-drift-tabpfn-classics.md`](../../reports/e240-gas-drift-tabpfn-classics.md). E240 is closed.

| B2 against | call | better / none / worse | median `impute_score` gap | median MAE gap (better / none / worse) |
|---|---|---|---|---|
| the bar | supported | 4 / 0 / 0 | −26.3% | −7.7% (2 / 2 / 0) |
| missForest | supported | 2 / 2 / 0 | −9.8% | +27.1% (1 / 1 / 2) |
| `strong_live` | supported | 2 / 2 / 0 | −9.8% | +27.1% (1 / 1 / 2) |
| TabPFN v2 | supported | 4 / 0 / 0 | −17.7% | +22.4% (0 / 1 / 3) |

- **The win is on squared error, not on absolute error:** B2's MAE is worse than TabPFN v2's at 20, 40 and 60nan (+43.9%, +28.3%,
  +16.5%) and level at 80nan; worse than missForest's at 20 and 40nan. `dist_score` against TabPFN v2: +9.8%, 0 / 3 / 1.
- Against missForest B2 is level at 20 and 40nan and ahead at 60 and 80nan (−14.1%, −39.6%).

(E239: pending)

**E239, the registered read (2026-12-22 21:07 GMT-3), after all 192 cells were in with no FAILED cell in the arms read.** Reader as
committed; full tables: [`docs/reports/e239-ablation.md`](../../reports/e239-ablation.md). A = B2, better / none / worse of 16 variants:

| B2 against | component | call | tally | median `impute_score` gap |
|---|---|---|---|---|
| `e239-norow` | per-row mask rates | mixed | 5 / 7 / 4 | −1.2% |
| `e239-nople` | piecewise-linear embedding | mixed | 4 / 12 / 0 | −0.0% |
| `e239-nogelu` | GELU | mixed | 0 / 16 / 0 | −0.0% |
| `e239-pre` | no pre-training | mixed | 1 / 15 / 0 | −0.0% |

- **By the rule, no component earns a call on its own.** The row mask is a trade, not a null: worse on 4 of the 8 variants at 20 and
  40nan (`pendigits`, `letter`), better on all 4 at 80nan. PLE is better on `pendigits` and `letter` at 20 and 40nan and never worse. GELU
  shows no detectable effect on any variant. Leaving pre-training out costs nothing detectable (1 / 15 / 0) at −41.4% training
  seconds (indicative, shared cards).
- **Decode length, no call:** `e239-pre` against v2 (750 against 450 epochs, both pre-trained) 4 / 12 / 0, median −0.4%.
- **The split arm's reference:** `e239-ref-pre` (`vehicle_20nan` 7001, cluster) equals `e239-pre-medusa1`'s in every column but seconds.
- Nothing is chosen from this (ticket); a mixed call is no evidence that a component does nothing.

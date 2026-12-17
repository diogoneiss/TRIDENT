# TabImpute as an offline baseline: smoke test, dropped (2026-12-17, 19:10–19:40 GMT-3)

The user asked for a timeboxed smoke test of TabImpute (Feitelberg et al., arXiv:2510.02625) as a black-box offline
baseline on the 8 numerical-only Block 1 tables of E236 (ReMasker's subset), and dropped it on the result ("Encerre o
TabImpute aqui (não rode o subconjunto parcial nem crie chunking customizado)"). Nothing of E236 changed.

- **Software:** `jacobf18/tabular` at commit `2cf54ac` (package `tabimpute`, `mcpfn/`), `ImputePFN(device="cuda")`
  defaults: the entry-wise MCPFN model, `precision_mode="full_bfloat16"`, `max_num_rows=None` (no chunking).
  Checkpoint `Tabimpute/TabImpute` `tabimpute_001.ckpt`, sha256
  `b8bacc5f1b8274d2b5f98ef1e2e2ee6771a018dbb72849d9b3a4abaa807a9bb1`. torch 2.11.0+cu128, in a venv outside the
  checkout (`/scratch/diogoneiss/venv-tabimpute`), one RTX 5090 (32 GB) shared with the E236 queue; the process was
  capped at 35% of the card (11 GiB, `torch.cuda.set_per_process_memory_fraction`) so it could not crowd neighbours.
- **Measured** (`ImputePFN.impute` on a random normal matrix with 30% NaN, peak `torch.cuda.max_memory_allocated`,
  wall time with synchronisation, model already loaded):

  | rows × columns | cells | peak VRAM | time |
  |---|---|---|---|
  | 115 × 30 | 3,450 | 1.05 GiB | 13.2 s |
  | 250 × 30 | 7,500 | 4.22 GiB | 21.3 s |
  | 500 × 30 | 15,000 | out of memory at the 11 GiB cap | — |

  `wdbc_20nan` fold 1 as `[X_train; X_test]` (569 × 30 = 17,070 cells) also ran out of memory at the cap, through the
  bridge on the run's own folds.
- **Reading:** memory grows about with the square of the cell count (2.2× the cells, 4× the memory): attention runs
  between cells. Extrapolated from 7,500 cells: `wdbc` whole ≈ 22 GiB; `texture_20nan` as `[X_train; X_test]`
  (5,500 × 40 = 220,000 cells) ≈ 3.6 TB, and its test fold alone (1,100 × 40) ≈ 145 GiB. Of the 8 tables only
  `diabetes` (≈ 3 GiB) and `climate-model-simulation-crashes` (≈ 7 GiB) would fit whole; `segment`,
  `steel-plates-fault`, `mfeat-zernike`, `wall-robot-navigation` and `texture` cannot fit on a 32 GB card.
- **Context:** the model's context is the observed cells of the matrix it is given, so the fair mode is
  `[X_train; X_test]` normalised by the training fold's means and stds, the mode that does not fit. `X_test` alone with
  the training statistics leaves the training rows out of the context. The library's `max_num_rows` chunking cuts
  contiguous row windows, so most test rows would lose the training rows; fitting would need a custom chunking (test
  rows plus a training sample per chunk), a different method from the published one. Not done.
- **Folds:** the bridge's recomputed mean/mode equalled the runs' own on 30 values per table (5 folds × RMSE z, MAE z,
  `impute_score` × 2 populations; max relative difference 2e-16), `wdbc_20nan` and `texture_20nan` at seed 6391
  against the runs of `trident-2026-12-10-new-tables-k-seeds-h` (table preprocessing; no confirmation seed was read).

# Cross-row axial attention over training rows (from 2026-12-20)

Running notes, newest last. Exploration mode (CLAUDE.md, "Two modes"): no ticket, ADR or pre-registration.
Branch `feat/row-attention`, from `feat/imputation-task` 8b376ee. Not merged.

## 2026-12-20 — The flag, built and tested on the CPU; nothing run on a GPU yet

**What it does.** `ROW_ATTENTION=axial_context` (default `none`) lets a row read other rows of the training fold,
column by column, in one place in the network:
1. `layers[0]` runs, with the same weights, on the query batch and on a batch of context rows. The context rows
   are training rows with nothing hidden on purpose; their real gaps are shown as the stage shows them (`[MASK]` under B2).
2. `CrossRowAttention` (`src/transformer.py`) works per token position t ([CLS], then every column). Query
   position t cross-attends to context position t along the row axis, with one set of d×d weights shared by
   every position. One `F.scaled_dot_product_attention` call covers every position at once.
   - A context row that does not observe column j is not a key at j. A column that no context row observes
     reads nothing there: only the residual passes.
   - The layer is pre-norm. Both the attention and its FFN (width DIM, the encoder's activation) sit behind
     a tanh(alpha) gate initialised at 0, so at initialisation the model is B2, bit for bit.
3. `layers[1:]`, `final_norm` and the heads then run on the query rows only.

**Where the context rows come from.** It is strictly inductive:
- In training, each batch reads `min(ROW_CONTEXT_SIZE, N_train - |batch|)` training rows drawn outside the batch.
  They come from their own generator, `default_rng([seed, fold, 0])`.
- Validation, test, every scored population and the gap fills read one fixed bank of
  `min(ROW_CONTEXT_SIZE, N_train)` training rows, drawn from `default_rng([seed, fold, 1])`. Its first-layer
  states are cached per weight state.
- Query rows never read each other. The exception is `--export_gap_fills` on training rows, where a training
  row can meet itself in the bank. Its own gaps are blocked keys there, so no truth is read.

**Refused:**
- `EPOCHS_PRE > 0`.
- `ENCODER_MODE != full`.
- Classification.
- A batch that covers the whole training fold, which would leave no context. Lower `BATCH` or set `MIN_STEPS_PER_EPOCH=2`.

`DECODER_MODE` exists only on the unmerged `feat/decoder-null-query`, so its refusal is still to be added.

**How to run it** (B2 plus the flag; `ROW_CONTEXT_SIZE` defaults to 512):

    uv run --python 3.11 python -B scripts/explore/cell.py rowattn <variant> <seed> config=b2 ROW_ATTENTION=axial_context

**Checks (CPU):**
- `none` is bit-identical to 8b376ee. The check was a seeded B2 dump on credit-g_20nan (3 epochs, 2 folds): losses,
  112 metrics per fold, 10,708 scored cells, 8,000 gap fills and every weight. It was single-threaded, because the
  base itself is not bit-reproducible with 32 CPU threads.
- The credit-g_20nan fixture passes.
- `tests/unit/test_row_attention.py` has 23 tests:
  - a query row never moves another row's output;
  - a hidden truth never moves a prediction;
  - training contexts are disjoint from their batch;
  - nothing shown at a context gap is read;
  - mutation checks for each of these;
  - finiteness with empty context columns, fully hidden query rows and 80% missing;
  - an end-to-end B2 run;
  - evaluation in chunks of `ROW_CHUNK` rows (equal to 1e-6, not bitwise: BLAS rounds by batch shape).

**Smoke** (diabetes_20nan, B2, 5 decode epochs, 2 folds, CPU). Each fold has 307 training rows, so the BATCH=256
batches read contexts of 51 and 256 rows, and the evaluation bank is all 307 rows:
- Decode speed was about 0.13 s/epoch, against 0.055 s/epoch under `none` (about 2.4×).
- Induced impute_score was 0.995 (axial) and 1.015 (none) after 5 epochs. That says nothing about quality.

**Next:** the exploration set on the GPU, B2 vs B2 + axial_context, 1–2 seeds. Small tables need
`MIN_STEPS_PER_EPOCH=2`. Below about 768 training rows, the training context (`N_train - BATCH`) is smaller than the
evaluation bank.

## 2026-12-21 — The smoke on the GPU: DROP, and the gates never opened

`f1-ra` (B2 + `ROW_ATTENTION=axial_context`, context 512) against `f1-b2` (B2), the 18 exploration variants, seed 11,
medusa1, code 4a918ed, 19:31–22:00 GMT-3, 36 of 36 cells, no failure. No variant needed `MIN_STEPS_PER_EPOCH=2`. Peak
VRAM about 2.4 GB for spambase (57 columns). Read with `scripts/explore/f1_smoke_read.py`; the output is
`/scratch/diogoneiss/explore/f1-gates-diag/f1_full_read.md`.

Median gap (f1-ra − f1-b2) / f1-b2, Wilcoxon over variants, Nadeau–Bengio better / none / worse:

| measure | median | p | NB |
|---|---|---|---|
| impute_score | +0.06% | 0.80 | 0 / 17 / 1 (kr-vs-kp_20nan +2.9%) |
| RMSE (z) | +0.10% | 0.76 | 0 / 15 / 0 |
| MAE (z) | +0.00% | 0.98 | 0 / 15 / 0 |
| macro-F1 (higher better) | +1.55% | 0.28 | 0 / 10 / 0 |
| dist_score | −0.16% | 0.83 | 0 / 18 / 0 |
| sw_score | −0.18% | 0.58 | 0 / 18 / 0 |
| training time | +34% | 8e-06 | 0 / 9 / 9 (474.5 against 363.8 min in total, 1.30×; 3–4 cells per card) |

- **Keep rule: DROP.** The median impute_score gain is absent (needs ≤ −1%) and kc2_20nan is +8.3% (limit +3%).
- **Against TabPFN v2 seed 11** (mean/mode equal on all 18): impute_score +0.23% (f1-ra) and −0.50% (f1-b2), both NB
  3 / 12 / 3; MAE +5.2% and +5.6%, NB 0 / 6 / 9 and 0 / 7 / 8.
- **The gates stayed at 0.** Two cells rerun with `save_model` (`f1-gates-diag`, MLflow off), kept checkpoint of each fold:

| fold | spambase_60nan attention | spambase_60nan FFN | kc2_60nan attention | kc2_60nan FFN |
|---|---|---|---|---|
| 1 | +0.0025 | +0.0046 | +0.0011 | +0.0073 |
| 2 | −0.0037 | −0.0065 | −0.0021 | −0.0062 |
| 3 | +0.0018 | +0.0040 | −0.0002 | +0.0056 |
| 4 | +0.0043 | −0.0013 | −0.0018 | −0.0039 |
| 5 | +0.0040 | −0.0046 | +0.0002 | +0.0067 |

  (tanh of each gate.) The sign changes between folds. LR_DECODE is 1e-3 and the mean validation loss bottoms near epoch
  450 (spambase) and 273 (kc2), so AdamW had thousands and hundreds of steps: room to open them, had the gradient kept
  one direction. So the smoke shows that training found no use for the layer as built; it does not test what an open
  gate would do.
- **`axial_context` is not reproducible on the GPU; `none` is** (`f1-b2` equals `b1-ple` string for string on the 7
  variants checked). The rerun of kc2_60nan differs from the queue's by about 1e-7, that of spambase_60nan by −0.08%
  in induced impute_score, −1.6% in induced MAE and −1.1% in masked impute_score. Cause not looked for. The gates above
  are therefore the rerun's, not the queue cells' own.

## 2026-12-22 — Without gates: DROP again; F1 closed

`f1-ra-ungated` (B2 + `ROW_ATTENTION=axial_context_ungated`: the same layer, plain residuals, Xavier weights, no gate)
against the same `f1-b2`, 18 variants, seed 11, medusa1, code 9cade24, 2026-12-21 23:31 to 2026-12-22 01:11 GMT-3, 18
of 18 cells. Read with `scripts/explore/f1_smoke_read.py`; outputs `read_vs_b2.md` and `read_vs_gated.md` in
`/scratch/diogoneiss/explore/f1u-queue/`.

Median gap (ungated − B2) / B2, Wilcoxon over variants, Nadeau–Bengio better / none / worse:

| measure | median | p | NB |
|---|---|---|---|
| impute_score | −0.23% | 0.58 | 0 / 18 / 0 |
| RMSE (z) | −0.19% | 0.33 | 0 / 15 / 0 |
| MAE (z) | +0.26% | 1.00 | 0 / 15 / 0 |
| macro-F1 (higher better) | +0.29% | 0.56 | 0 / 10 / 0 |
| dist_score | +1.38% | 0.90 | 0 / 18 / 0 |
| sw_score | −0.03% | 0.61 | 0 / 18 / 0 |
| training time | +82% | 8e-06 | 0 / 7 / 11 (549.7 against 363.8 min in total, 1.51×; card load differed, indicative) |

- **Keep rule: DROP**, on all four conditions: impute_score −0.23% (needs ≤ −1%), kc2_20nan +5.4% (limit +3%), MAE
  +0.26% and dist_score +1.38% (both must be ≤ 0).
- **Where it moves is kc2 alone** (522 rows): −9.5% at 60nan, −4.7% at 80nan, +5.4% at 20nan, none separated by
  Nadeau–Bengio. One seed on the smallest table; not read as a gain.
- **Against TabPFN v2 seed 11:** impute_score −0.67% (B2 −0.50%), NB 4 / 12 / 2; MAE +5.9% (B2 +5.6%), NB 0 / 6 / 9.
- **What the pair of runs says:** the first smoke left open whether the layer would help with its gates open. Forced open
  it still does not, so the closed gates were not what hid a gain. One seed, one context size (512), one position
  (between layers 1 and 2).
- **Launch notes.** 17 cells were first started from the wrong checkout and refused before training (`wrong-cwd/`). The
  18 runs were logged to this worktree's own `mlflow.db`, not to the leader's store (the queue line lacked
  `MLFLOW_TRACKING_URI`); the reads use the files under `explore/`, so no number depends on it.

**F1 is closed**; the branch is not merged.

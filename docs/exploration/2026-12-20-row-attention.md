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

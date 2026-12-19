# Exploration notes (CLAUDE.md, "Two modes: exploration and confirmation")

One running file per line of work, `<date>-<topic>.md`: a few lines per batch (what changed, where, the numbers,
what next). No ticket, ADR, log entry or pre-registration; runs carry `stage=explore` and `experiment=<short name>`.

## The split (the user's "ok concordo", 2026-12-15)

- **Exploration set (6 tables):** `kc2` (small numerical), `electricity` (large numerical), `spambase` (medium
  numerical), `kr-vs-kp` (categorical), `credit-g` (mixed), `mimic-sofa` (clinical, natural gaps). Any rate, 1–2
  seeds.
- **Confirmation, primary:** the 12 OpenML tables of E197, E198 and E200, on seeds 7001–7003, which no run has used
  (the user's choice, 2026-12-15). (Amended 2026-12-19: no longer unused. E236 and E237 ran these seeds from
  2026-12-17 to 2026-12-19, and E238 runs them again; no untouched confirmation seed set remains.) Disclosed: their
  earlier runs (E197–E201, E211, E216, E221) were read, but no default or v2 choice was made on them.
- **Confirmation, secondary (seen by earlier decisions, stated as such):** `pendigits`, `letter`, `vehicle`, `biodeg`
  and `mimic-cardio`.
- The exploration never runs a confirmation table, and a confirmation table never steers a v2 choice.

## Protocol v2 (approved by the user, 2026-12-15)

- **Base:** one configuration for every table (during exploration `configs/v2.json` held only the next three keys; since
  2026-12-17 that base is `configs/v1.json` and `configs/v2.json` is the frozen TRIDENT v2, ticket
  imputation-protocol/118), over the imputation task defaults (H readout:
  `DECODE_CHECKPOINT loss`, `DECODE_CALIBRATION none`; `FOLD_PREPROCESSING fold`). `scripts/explore/cell.py` passes it
  as the override mapping, so no variant's file under `datasets/hiperparams/` is read; `KEY=value` overrides it,
  `flag=value` sets a training flag. No per-table or per-rate file; a simple N/D rule only if one configuration
  fails on the large tables.
- **Mini-benchmark:** the 18 variants of `/scratch/diogoneiss/explore/v2-ref/list.txt`, seed 11 (seed 12 for
  candidates). Compare with `scripts/explore/report.py <batch> --against v2-ref`.
- **Keep a change when** the median relative gain in `impute_score` is at least 1% and no variant is more than 3%
  worse, and MAE and `dist_score` do not get worse (no gain by shrinking to the mean).
- **MIMIC clipping:** rebuild mimic-sofa, mimic-wide and mimic-cardio from raw MIMIC with fixed physiological
  bounds instead of cohort percentiles (gorgona8, before the confirmation); the exploration runs on the current
  tables meanwhile.
- **Confirmation:** Nadeau–Bengio per table plus Wilcoxon across tables, full panel (RMSE, MAE, macro-F1/acc,
  `dist_score`), read once; one ADR for the v2 bundle.

# DECODER_MODE=null_query: exploration, closed (2026-12-18/19 GMT-3)

- **Idea (the user's, 2026-12-18):** real gaps enter the encoder as `[NULL]_j` keys; cells hidden in training are
  dropped as keys in the encoder and in one light cross-attention layer where a learned `[QUERY]_j` per column reads every
  other position (diagonal mask); at evaluation every gap is a `[NULL]` key and all are asked at once. Single stage, on B2.
- **Code:** branch `feat/decoder-null-query`, commit `58f430c` (pushed, **not merged**, on the user's word). Standard mode
  bit-identical on the CPU; perturbation leak tests and mutation checks; two independent reviews.
- **Smoke test (SLURM, medusa5, seed 11, `stage=explore`, 2026-12-18):** experiments `nq-smoke-b2` (B2:
  `config=v2 EPOCHS_PRE=0 EPOCHS_DECODE=750`) and `nq-smoke-nq` (plus `DECODE_GAP_TOKEN='"null"' DECODER_MODE=null_query`;
  a bare `null` reaches `cell.py` as JSON `None`). 8 variants: `kc2`, `spambase` at `60nan` and `probit_60nan`,
  `credit-g_60nan`, `kr-vs-kp_80nan`, `mimic-sofa_natural`, `mimic-sofa-donor_tmatch_20nan`. The cluster's B2 equals
  medusa1's `b1-ple` on `kc2_60nan` and `mimic-sofa_natural` to every digit.
- **Numbers** (`scripts/explore/report.py nq-smoke-nq --against nq-smoke-b2`): null_query worse than B2 on `impute_score`
  in 8 / 8 variants, median +2.1% (Wilcoxon p = 0.008); MAE +3.9% (6 / 7 worse), RMSE +1.6%, macro-F1 −4.9%. On MNAR
  (`probit_60nan`) +0.1% and +1.6%: no gain where the idea aimed. No single variant's NB interval excludes zero (one seed).
- **Closed 2026-12-19 on the user's word:** discarded; no further SLURM run, no merge. Hiding training targets as
  `[NULL]` instead would remove the `[NULL]`/`[MASK]` separation the idea rests on.

# B2 (v2 without pre-training) on E236's Blocks 1 and 3 (E237; pre-registered 2026-12-18 GMT-3)

Written and committed before any cell of this study ran. A follow-up of [118](118-trident-v2-confirmation.md) (E236),
motivated by its Block 2 ablation; it changes nothing in E236's rules or its recorded Outcome.

- **The user's go (2026-12-18), verbatim excerpt:** "como a ablação do Bloco 2 mostrou `B2` melhor que `v2` por 5/11/0
  (zero pioras contra `v1+row`), quero avaliar o braço congelado **`B2`** ... também nos **Blocos 1 (144 células) e 3
  (24 células)**, nas exatas mesmas dobras e seeds `7001–7003` ... Registre isso de forma totalmente transparente como
  um seguimento separado (**E237**, motivado pela ablação do Bloco 2 — sem alterar o Outcome já gravado do E236 nem
  chamar o Bloco 1 de holdout virgem para o `B2`), com as mesmas regras de comparação". The decision rules below are
  E236's, applied to B2 as written there; the handling of two calls is the agent's.
- **Arm:** B2 = [`configs/v2.json`](../../../configs/v2.json) with `EPOCHS_PRE` 0 and `EPOCHS_DECODE` 750, exactly
  Block 2's ablation row: `scripts/explore/cell.py e237-<block>-b2 <variant> <seed> config=v2 EPOCHS_PRE=0
  EPOCHS_DECODE=750 stage=confirm`. MLflow tags `stage=confirm`, `experiment=e237-b1-b2` / `e237-b3-b2`.
- **Opponents, all reused from E236 on the same folds:** v1 and v2 (E236's runs), the live baselines (the per-fold
  baseline cache), TabPFN v2 and, on Block 1's 8 numerical tables, ReMasker (E236's offline CSVs). No new offline run.
- **Grid:** Block 1, the 12 tables × MCAR 20/40/60/80nan × seeds 7001–7003 (144 runs); Block 3, `pendigits`,
  `letter`, `vehicle`, `biodeg` × `marf_60nan`, `probit_60nan` × the same seeds (24 runs). Queued after E236's Block 4.

## Disclosures

- **Not a held-out test for B2.** Blocks 1 and 3 of E236 were read on 2026-12-18 (v1, v2 and every opponent), and B2
  was picked after reading Block 2's ablation (B2 against v1 + row 5 / 11 / 0, v2 against B2 0 / 11 / 5). B2's
  configuration is fixed as Block 2 ran it; nothing is tuned on Blocks 1 or 3. A result here is read as a replication
  on tables whose other arms were already seen, not as a confirmation on held-out data.
- B2 differs from v2 in two things at once, no pre-training and 750 decode epochs instead of 450, so B2 against v2
  measures the pair, not pre-training alone.

- **Held 2026-12-18 11:09 GMT-3, on the user's word, before any E237 cell ran** ("quando acabar esse bloco 4 pode dar
  uma pausa na fila pra deixar o lucas rodar"; then "não dispare E237 nem `timing.txt` ... sem o meu ok explícito"): the 168
  cells were taken out of the queue into `/scratch/diogoneiss/explore/queue/held-e237.txt`, unchanged; they run only on the
  user's go.

- **Resumed 2026-12-19 00:34 GMT-3, on the user's go, before any E237 cell ran** ("Encadeie o E237 ... para começar
  automaticamente assim que o `timing.txt` terminar, usando as duas placas"): E236's timing pass started on card 0 at
  00:34 GMT-3 (both cards free); the 168 held cells, unchanged, return to the queue under its lock when that pass's lane
  ends (`/scratch/diogoneiss/explore/e236-offline/e237_after_timing.sh`), on the same `src/` as E236. The user also asked
  that the read include B2 against each classical baseline of Block 1, descriptive and without a call, as E236's
  addendum: `scripts/explore/e236_baselines.py --e237`, its selftest committed before the read.

## Measures and decision rule (fixed before the read)

- E236's unit, Nadeau–Bengio per-variant intervals, per-table relative gaps, Wilcoxon over tables and panel, unchanged.
- **Block 1, two calls, each with E236's primary rule** (supported if p < 0.05 with B2 ahead, MAE and `dist_score` not
  significantly worse, worse on ≤ 3 of 48; refuted if p < 0.05 with the other arm ahead or worse on > 12 of 48; mixed
  otherwise): **B2 against v1** and **B2 against v2**. Holm over these two p values (the smaller must be < 0.025, the
  other < 0.05); "supported" or "refuted" needs the Holm-adjusted p.
- **Block 1, opponents:** B2 against the bar, missForest, `strong_live`, TabPFN v2 (12 tables) and ReMasker (8),
  Holm over the five, "ahead / behind / no call" as in E236.
- **Block 3:** E236's tally rule on the 8 variants pooled (MAR and MNAR, each family beside), for B2 against v1, v2 and
  the four opponents.
- **Read once,** after all 168 runs have finished, with `scripts/explore/e236_read.py` extended to take B2 as the
  first arm, its selftest committed before the read. A FAILED cell is reported to the user and not rerun without
  their go.

## Outcome

- **Read once 2026-12-19 06:46 GMT-3**, after all 168 runs finished (`e236_read.py 1 --e237` and `3 --e237`, reader as
  committed in `eca4973`; reports [Block 1](../../reports/e237-block1.md), [Block 3](../../reports/e237-block3.md),
  [baselines](../../reports/e237-block1-baselines.md)). Coverage complete: B2 144 / 144 and 24 / 24, no FAILED; TabPFN
  v2 and ReMasker CSVs complete, TabPFN's mean/mode equal to every run's own. Summed fold hours, Block 1 (shared cards,
  indicative): B2 11.4, v1 14.3, v2 28.9; Block 3: 4.0, 5.0, 5.6.
- **Block 1, B2 against v1: mixed.** `impute_score` median gap −0.1%, Wilcoxon p = 0.85, Holm p over the two calls
  0.939; variants 6 better / 37 none / 5 worse of 48; MAE gate p = 0.922 (v1 ahead, passes), `dist_score` p = 0.034
  (B2 ahead).
- **Block 1, B2 against v2: mixed.** Median gap +0.3%, Wilcoxon p = 0.47, Holm p 0.939; 1 / 46 / 1; MAE p = 0.322 (v2
  ahead, passes), `dist_score` p = 0.0005 (B2 ahead).
- **Block 1, opponents (Holm over five):** B2 ahead of the bar (−5.2%, Holm p = 0.024; 29 / 13 / 6), missForest
  (−7.0%, 0.048; 26 / 17 / 5) and ReMasker (8 tables, −12.0%, 0.031; 27 / 4 / 1); no call against `strong_live`
  (−0.7%, 0.266; 17 / 18 / 13) and TabPFN v2 (+2.5%, 0.054; 3 / 20 / 25; MAE +7.0%, 2 / 8 / 30, panel only). Against
  TabPFN v2 the gap widens with the rate (+1.5% at 20nan, +4.3% at 80nan, 1 / 1 / 10). Against every single baseline
  (descriptive): from −4.0% (ICE) to −21.1% (mean_mode), worse on at most 7 of 48 (condexp).
- **Block 3 (tallies over 8 variants pooled):** B2 against v1 mixed (1 / 7 / 0), against v2 mixed (3 / 5 / 0; MAR
  2 / 2 / 0), against the bar supported (6 / 2 / 0), against missForest and `strong_live` mixed (5 / 1 / 2 each), against
  TabPFN v2 mixed (2 / 4 / 2; MAR 0 / 2 / 2, MNAR 2 / 2 / 0).
- **Reading:** B2 neither beats nor loses to v1 or v2 on accuracy on Blocks 1 and 3, as v2 against v1 in E236; it is
  the cheapest of the three and the best on `dist_score`. Not a held-out test for B2 (Disclosures).


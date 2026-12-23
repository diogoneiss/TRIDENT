# Four offline reads on fills that already exist (E243–E246; X28, X26/S1, X27/S2, J, K, D17; pre-registered 2026-12-23 GMT-3)

Written and committed before any of these reads. Nothing is trained: B2's fills are the ledgers of `e237-b1-b2` (Block 1), `e236-b2-b2` (Block 2) and
`e237-b3-b2` (Block 3); the opponents' are E238's exported fills. Seeds 7001–7003, five folds, `fold_preprocessing=fold`, B2 at H.

- **The user's go (2026-12-23), verbatim excerpt:** "Pré-registrar no git [...] TODAS as frentes abaixo antes de qualquer leitura ou disparo",
  "Leituras offline sem treino (CPU na medusa1; leitor + selftest commitados antes da leitura)".
- **Source of the rules:** that message, which cites `projects/trident/protocol-b2-reads.md` (S1, S2). The file is not on medusa1 and was not
  consulted. What the message leaves open is marked **(agent's choice)**; the user can amend it before the read.
- **Intervals, everywhere:** Nadeau–Bengio 95% over the 15 (seed, fold) pairs at test/train 1/4 carries the calls; 2/7 and the older t rule are
  printed beside, without a call.
- **Gate, everywhere:** each fill is matched cell by cell with B2's ledger and rescored against its frozen record, as E238's panel does.
- Each reader is committed with its selftest before its read; each study is read once.

## E243 · X28: B2 against the best strong classic, on distribution

- **Question:** does B2 beat the best strong classic on `dist_score` and `sw_score`?
- **Opponent, per run (variant, seed) and per score:** of `missForest`, `condexp`, `SoftImpute` and `ICE`, the one with the lowest five-fold mean **of
  the score being read**. It is picked on the test folds, which favours the opponent. The one picked by `impute_score` is beside, no call.
- **Call, Block 1:** two-sided Wilcoxon over the 12 tables (each table the mean over 4 rates of B2's relative gap), one test per score,
  Holm over the two scores, p < 0.05. The better / none / worse tallies per variant are beside; Blocks 2 and 3 are tallied apart, no call.
- **Beside:** the shuffled-truth control of E182/E238, on both scores; and B2's `impute_score` tallies on Block 2 against `bar` and
  `strong_live`.
- **Already seen:** E238's panel printed B2 against each of the four on both scores. Block 1 Wilcoxon, `dist_score` / `sw_score`: missForest
  p 0.97 / 0.47, ICE 0.57 / 0.57, SoftImpute 0.20 / 0.09, condexp 0.005 / 0.003 (B2 ahead). The best of four per run cannot be easier than the
  hardest of them, so "B2 ahead" is unlikely. E237 and E236 printed Block 2 against `bar` and `strong_live`.

## E244 · X26 (S1): signed bias shift under MNAR

- **Question:** how far do the fills fall below the truth when large values go missing, and does B2's fall least?
- **Quantity:** per fold, the signed bias (fill minus truth, averaged within a column, then over the numerical columns) in `probit_60nan` minus the
  same in `60nan`, on `biodeg`, `vehicle`, `pendigits`, `letter`.
- **Unit, primary:** each column divided by the standard deviation of the complete `_00nan` table **over the fold's training rows only**, the same
  in both variants. Beside: the older unit, each variant's own fold scaler (E45, E46).
- **Primary ranking:** B2 and the nine classics (`mean_mode`, `knn5`, `knn10`, `hgb`, `lgbm`, `missforest`, `ice`, `softimpute`, `condexp`) by the absolute
  value of the mean shift; first moves least.
- **"Separated" and "behind" (agent's choice):** on the fold-paired difference of absolute shifts, B2 minus the best-ranked classic. Separated: the
  interval lies below 0. Behind: it lies above 0.
- **Call, 4 tables:** supported if B2 is first on at least 3 and separated on at least 2; refuted if behind on at least 2; mixed otherwise.
- **Beside, no call:** a second ranking that adds TabPFN v2, ReMasker and MaCoDE; the share of columns filled below the truth.

### Amendment 2026-12-23 02:07 GMT-3, before the read, no value seen: E244's exact rule (also E251's)

The user gave the protocol's formula. It **replaces** the paragraph "Separated" and "behind" above. No absolute value is taken fold by fold.

- **Rank** the 10 methods (B2 and the nine classics) by |mean Δ|, Δ being the shift and the mean over the 15 (seed, fold) values.
- **Orient** each method's fold values by the sign of its **own** mean: sign(mean Δ) × Δ of the fold; their mean is |mean Δ|.
- **Difference per fold:** classic − B2 of the oriented values, with the Nadeau–Bengio interval. Above 0, B2 is closer to zero.
- **Separated:** B2 is first and the interval against the **second-ranked** method lies above 0.
- **Behind:** **some** of the nine classics has a smaller |mean Δ| than B2 and an interval that lies below 0.
- The thresholds of the calls do not change (E244: first on ≥ 3 of 4 and separated on ≥ 2; E251: first on ≥ 4 of 5 and separated on ≥ 2; refuted when behind on
  ≥ 2, in both).

## E245 · X27 (S2): dispersion of the fills, and an equal-weight mixture, against TabPFN v2

- **Quantity:** r, the spread of the fills over the spread of the truth: per numerical column the ratio of standard deviations over the scored cells,
  averaged over columns (ADR 0025's dispersion). The measure is |r − 1|, B2 minus TabPFN v2; below 0, B2's spread is closer to the truth's.
- **Primary, Block 1's 10 tables with numerical columns** (`tic-tac-toe` and `splice` have none): two-sided Wilcoxon over tables of the mean difference
  over 4 rates, p < 0.05.
- **Secondary, Blocks 2 and 3, each:** supported with better on at least half the variants and worse on at most 1; refuted with more worse than
  better; mixed otherwise.
- **Secondary, the mixture:** on the 40 Block 1 variants, the mean of the two fills on numerical cells and B2's category on categorical ones (E60's
  blend). A variant counts when the mixture's `impute_score` is better than both. Complementary with 13 or more of 40; not complementary with
  3 or fewer; in between, no call.
- **Beside, no call:** the mean over columns of |r − 1|, and the per-column 1-Wasserstein distance.
- **Already seen:** E238 gave TabPFN v2 the better `impute_score` (Block 1 3/20/25) and B2 the better `sw_score` (p 0.007).

## E246 · Descriptives J, K and D17 (no call)

- **J, the relative cost of MNAR:** (`probit_60nan` − `60nan`) / `60nan` in `impute_score`, per method and table, fold-paired.
- **K, a check of the MAR files:** per column of each `*_marf_60nan`, the mean of the hidden values minus the mean of the observed ones, in the
  complete table's standard deviations; the uniform control `*_marfctl_60nan` beside.
- **D17, the interval's ratio:** every per-variant better / none / worse verdict of E236, E237 and E238 recounted at 2/7 beside 1/4: how many
  change, which, and which block-level calls would change with them. The recorded outcomes are not rewritten.

## Disclosures

- No table or seed is fresh: B2 was chosen after E236's Block 2 ablation, and every score behind these fills has been read. The bias shift (E244) and
  the dispersion ratio and mixture (E245) have not been computed for B2.

## Choices of the committed readers (agent's, written 2026-12-23 02:49 GMT-3, before any of these reads)

The ticket left these open; the readers of commit `8977b5b` fix them.

- **E243:** the gap of the call is E238's, the mean over the 15 folds of (B2 − opponent) / opponent; the ratio of the means is beside, without a call.
- **E244 (and E251):** when the conditions of supported and refuted both hold, the call is refuted. A tie in |mean Δ| is not first. A classic whose fill fails the
  gate loses that seed only and is ranked on its remaining folds; if B2's own ledger fails, nothing is read.
- **E245:** |r − 1| is taken per fold and paired by fold. Supported means B2 closer to 1 with p < 0.05, refuted TabPFN v2 closer with p < 0.05, mixed otherwise.
- **E246 (added 02:49 GMT-3, before its read):** D17 recounts the fidelity verdicts of 17 published reports of E236–E238; the downstream verdicts (F1, PR-AUC, ARI) are
  left out, and the old t rule is not repeated there. K covers Block 3's four tables; the other `marf` files belong to exploration tables. J is the mean of the 15
  per-fold ratios. If one of the 17 reports is not reproduced at 1/4, nothing is printed.
- **The reads run from a clean worktree at the commit,** because other files of the main checkout are being edited; every report names its commit.

## Outcome

**E243 (X28), read once 2026-12-23 02:51 GMT-3 at `e76d6b8`** ([report](../../reports/e243-distribution-vs-strong-classics.md)): **no call** on `dist_score` (median table gap
+21.7%, Holm p 0.185, 12 / 13 / 23) nor on `sw_score` (+10.3%, p 0.47, 14 / 13 / 21), the opponent being picked per run on the score read. Picked on `impute_score`, no call by
design: −13.2% and −15.1%, 29 / 16 / 3 and 27 / 16 / 5. Block 2 `impute_score`: 14 / 2 / 0 against `bar`, 8 / 7 / 1 against `strong_live`.

**E244 (S1), read once 2026-12-23 02:51 GMT-3 at `e76d6b8`** ([report](../../reports/e244-mnar-bias-shift.md)): **supported**. First on 4 of 4, separated on 2
(`pendigits`, `letter`), behind on 0. Same counts in the older unit. With the three neural methods added: first on 3, separated on 2, behind on 0.

**E245 (S2), read once 2026-12-23 02:51 GMT-3 at `e76d6b8`** ([report](../../reports/e245-dispersion-and-mixture.md)): dispersion **supported** on Block 1 (p 0.00391, 21 / 18 / 1),
Block 2 (16 / 0 / 0) and Block 3 (7 / 1 / 0). Mixture: **no call**, better than both on 9 of 40.

**E246 (J, K, D17), read once 2026-12-23 02:51 GMT-3 at `e76d6b8`** ([report](../../reports/e246-descriptives-j-k-d17.md)), no call:

- **D17:** the 17 reports came out line for line at 1/4. At 2/7, 93 of 8,096 distinct verdicts move to none (47 better, 46 worse) and 2 of 35 block calls change, both on E237's
  Block 3: B2 against missForest and against `strong_live`, mixed (5 / 1 / 2) to supported (5 / 2 / 1). The recorded calls stay.
- **J:** B2 −8.3% (`pendigits`), −2.5% (`letter`), −7.3% (`vehicle`), +16.6% (`biodeg`), relative to mean/mode's own loss.
- **K:** the `marf` files shift the hidden values (median 0.12 to 0.35 standard deviations per table); the controls do not (0.01 to 0.05).

A first attempt at 02:49 stopped before printing anything, because the clean worktree lacked the datasets; no score was seen.

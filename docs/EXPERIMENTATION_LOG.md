# Experimentation log

One entry per hypothesis-driven experiment on this project (Optuna studies, ablations, sweeps,
cross-machine checks), oldest first. Each entry summarises its ticket, ADR or review section and
links to it; that source stays the contract and holds the full numbers. Scores are
`impute_score` unless stated (lower is better, 1.0 = the mean/mode fill); intervals are 95%.

Entries E01–E23 were written on 2026-09-29 (GMT-3) from the existing records; from E24 on, each entry is
opened when the experiment is pre-registered and closed when it ends (see `CLAUDE.md`).

## Template

```
### Enn · <short title> (<start date>[ – <end date>])

- **Status:** in progress | done | stopped early
- **Hypothesis:** what was expected, or the question asked, and why
- **Scenarios:** arms, variants, seeds, budgets, what was held fixed
- **Measures and decision rule:** primary and secondary measures; the verdict rule, if pre-registered
- **Amendment <date>:** (only if the design changed mid-run) what changed and why
- **Results:** headline numbers with intervals
- **Conclusion:** what the source concluded, and what was decided or changed because of it
- **Sources:** repo paths with sections, commits, MLflow tags or run names
```

Every entry also has one row in the Index below, in id order, written in the same commit as the entry:

```
| Enn | <short title> | <start date>[ – <end date>] | in progress | |
```

When the experiment ends, the row's status becomes `done` or the verdict and its last cell the headline.
Tools read new and finished experiments from these rows alone; `tests/unit/test_experimentation_log_index.py`
fails when an entry has no row or a row no entry.

## Index

| ID | experiment | dates | status | headline |
|---|---|---|---|---|
| E01 | `[MASK]` vs `[NULL]` token path for induced cells | 2026-09-10; re-checked 2026-09-11 | done | `[MASK]` won 8 of 8 folds; credit-g rows scored the wrong cells, fixed and re-measured 2026-09-30: 8 of 8 again |
| E02 | Reduced Optuna search: six studies under cosine | 2026-09-11 | done | `LR_DECODE` leads the importances in 5 of 6; both kr-vs-kp winners tie-broken |
| E03 | Promoted configuration vs defaults, cosine, seed 42 | 2026-09-11 – 2026-09-12 | done | the reduced search did not beat the defaults; no interval separates |
| E04 | Does the pre-training loss drop mean learning? | critique probe, 2026-09-11 | done | the loss drop is norm-matching; the encoder is worse than a per-column constant |
| E05 | Pre-training epochs 300 vs 2 | critique ablation, 2026-09-11 | done | no detectable induced difference between 300 and 2 epochs |
| E06 | Decode checkpoint criterion vs ranking metric | critique probe, 2026-09-11 | done | the two criteria disagree (ρ 0.605) but cost ~0.005 on test |
| E07 | Plateau halvings driven by pre-training's re-rolled validation mask | critique read, 2026-09-11 | done | `plateau` froze spambase pre-training on mask noise |
| E08 | Resolution and fidelity of the masked search objective | critique reads, 2026-09-11 | done | masked objective coarse (ties on kr-vs-kp) and loosely tied to the induced headline |
| E09 | Plateau replication of the six reduced studies | 2026-09-12 | done | the learning-rate finding half-replicates under plateau |
| E10 | Tuned vs defaults under plateau, and plateau vs cosine | 2026-09-12 – 2026-09-13 | done | tuning helps no more under plateau; the objective is a poor proxy for the benchmark |
| E11 | Does the search objective rank trials? Twelve-study re-analysis | 2026-09-15 | done | the objective is "an effective filter and a useless ranker" |
| E12 | Seed noise floor of a five-fold imputation run | 2026-09-17 – 2026-09-18 | done | seed SD 0.007–0.014; every tuned-vs-default gap sits inside it |
| E13 | Full-profile vs reduced studies | 2026-09-17 – 2026-09-18 | done | `full` and `reduced` are disjoint; the comparison measures the epoch budget |
| E14 | Second-seed reduced studies and the cost of mis-selection | 2026-09-17 – 2026-09-18 | done | selection quality is a lottery; median cost 0.036, an upper bound |
| E15 | Re-selecting trials on other validation statistics | 2026-09-17 – 2026-09-18 | done | no validation-only statistic selects better |
| E16 | Replicating the one separation: credit-g_40nan under plateau | 2026-09-17 – 2026-09-18 | done | the one plateau separation did not replicate |
| E17 | Committed promoted files vs defaults across seeds | 2026-09-17 – 2026-09-18 | done | credit-g_20nan's promoted file is worse than the defaults (paired p ≈ 0.008) |
| E18 | Control: the best-induced trial scored five-fold | 2026-09-18 | done | about four fifths of the mis-selection gap was selection bias |
| E19 | Decoder vs baseline imputers on the decoder's own cells | 2026-09-24 – 2026-09-28 | done | below the best baseline on 6 of 21 induced variants, never clearly |
| E20 | Sensitivity of the KNN bar to k | 2026-09-24/25 – 2026-09-27 | done | k = 5 is the weaker KNN bar at high missingness |
| E21 | Overnight full-profile Optuna studies against the baseline bar | 2026-09-28 | done | the tuned model beats the bar nowhere on induced cells |
| E22 | Induced validation objective on credit-g_80nan | 2026-09-28 | done | induced objective beats the masked winner on 5 of 5 folds; level with the defaults |
| E23 | Induced validation objective on the other six variants | 2026-09-28 – 2026-09-29 | stopped early | better on 2 of 6, level on 2, worse on 2; never beats the best baseline |
| E24 | What pre-training contributes to imputation | 2026-09-29 – 2026-09-30 | done | never helps vs none; hurts on pendigits, where C beats the best baseline; A better than C on kr-vs-kp |
| E25 | Value and normalised-embedding pre-training objectives | 2026-09-30 | done | N never worse than A, better on 2/4 and better than no pre-training on 3/4; V helps only on pendigits |
| E26 | Normalised-target pre-training with a long decode stage | 2026-09-30 | done | never worse than C or N; beats C on kr-vs-kp, matches C on pendigits (both clear knn10) |
| E27 | Stopping the decode stage on a validation plateau | 2026-09-30 | done | same scores with 61–107 of 450 epochs on three tables (kr-vs-kp 18.5 → 4.9 min); pendigits loses 0.006 |
| E28 | Batch 1024 with a scaled learning rate | 2026-09-30 | done | helps only pendigits (x4: −0.011, best yet); hurts credit-g_20nan (x4) and kr-vs-kp (x2) |
| E29 | Batched decoder heads against per-column | 2026-09-30 – 2026-10-01 | done | no detectable difference on all four (pendigits +0.0008, lower bound at zero) |
| E30 | The candidate configuration on all 21 imputation variants | 2026-10-01 | done | M better than A on 9 of 21, worse on none; P loses on 2 (kr-vs-kp_40nan, spambase_40nan); M recommended, 1.65x A's time |
| E31 | The induced gaps asked one column at a time, the rest as `[NULL]` | 2026-10-01 – 2026-10-02 | done | supported: column-wise better on 5 of the 9 variants at ≥60nan, mask on none; the effect grows with the missing level (+0.004 at 20nan, −0.022 at 60nan); mask wins on 6 light variants by ≤0.013 |
| E32 | Training the decode stage with the gaps shown as `[MASK]` | 2026-10-02 | done | supported: G better than M on 11 of 21 (5 of the 9 heavy), worse on none; gains at every missing level; beats column-wise scoring on 12; G qualifies as the default |
| E33 | The gaps-as-mask default on fresh seeds | 2026-10-03 | done | replicated: G better on 13 of 21 (6 of 9 heavy), worse on none, on seeds 101/202/303; larger gains than E32 at every level; ADR 0014 stands |
| E34 | Checkpoint by the validation gaps, and calibration on them | 2026-10-03 | done | K (checkpoint by validation gaps) qualifies: better on 3 (all 80nan), worse on none; C better on 13 but worse on spambase_20nan, so it fails; KC loses to K there too |
| E35 | The gap-chosen checkpoint on E32's seeds | 2026-10-04 | done | replicated: K better on 6 of 21 (2 of E34's 3), worse on none, on seeds 42/7/13; pooled six seeds 6/0; ADR 0015 stands; calibration fails on spambase_20nan again |
| E36 | Showing the gaps as `[MASK]` to pre-training too | 2026-10-05 | done | no gain: PG better on none, worse on electricity_20nan (+0.011); means 0.7450 vs 0.7446; keep `null` |
| E37 | Architecture screening: deeper, wider or normed encoder | 2026-10-05 – 2026-10-06 | done | ALL (4 layers + FF 256 + final LN) better on 3 of 5, worse on none (credit-g_20nan a near miss); F256 better on 1; L4 and LN worse on 1 each; ALL advances, 1.82x the time |
| E38 | The bigger encoder by table size, on fresh seeds | 2026-10-06 – 2026-10-07 | done | supported: large −3.0% (pendigits −3.8%, letter −5.6%, electricity +0.3% n.s.); medium −0.2% (1 better); small +1.9% (4 worse); paused for ADR 0017, then completed |
| E39 | Re-tuning the promoted files under today's defaults | 2026-10-15 – 2026-10-16 | done | stale files hurt: no file beats them on 3 of 5 (kr-vs-kp_40nan −4.8%, credit-g_40nan −4.7%, spambase_40nan −0.5%); the re-tuned winners beat the defaults nowhere; rule: promote T on 2, remove the file on 1, keep 2 |
| E40 | Calibration at 40% missing and above, on fresh seeds | 2026-10-16 | done | supported: KC better on 6 of 6 named (7 of 12), K better on none; gain grows with missingness (40nan −0.0009, 60nan −0.0037, 80nan −0.0059), none at 40nan earns a verdict |
| E41 | Linear baselines (condexp, SoftImpute, ICE) and the missing per-fold baselines, on the decoder's cells | 2026-10-16 – 2026-10-17 | done | condexp beats the weak bar on 2–4 variants per seed set (spambase_60nan and credit-g_60nan in all); an arm beats K only on credit-g_80nan; the kc2_20nan flip does not hold; K vs the strong tier 13/7/1 on 101/202/303 (16/3/2 vs the weak bar) |
| E42 | An equal, validation-only tuning budget for the baselines | 2026-10-16 – 2026-10-18 | done | the tuned bar beats the untuned one on 17 of 21 and 9 of 12 (1–3%, at most 5.7%); K vs tuned bar 13/5/3 and 7/2/1/2; verdicts change on kr-vs-kp 20/60/80 and spambase_80; a tuned missForest moves K vs the strong tier on 2 of 48 readings |
| E43 | A deployable decode checkpoint (M, the validation mask's score) against K and H | 2026-10-16 – 2026-10-17 | done | reading 3: H is the deployable headline; M equals H on numerical tables by construction and is worse on kr-vs-kp_60nan; K better than M on 4 of 9; the 80nan wins over the mean/mode fill are oracle-only; KC better on E40's six again |
| E44 | Confirmation of the frozen configuration on the 15 unused variants | 2026-10-17 | done | mixed: better than both bars on 9 of 15, worse on 3 (electricity_40/60nan, letter_80nan by 0.2%); large tables and 40nan generalise, 80nan mostly ties; H nearly matches K; KC better on 8, threshold 40 supported |
| E45 | MNAR smoke family: value-dependent missingness at the MCAR counts | 2026-10-17 | done | go for the full family: 36 of 36 cells, integrity exact; the lead over the bar survives MNAR on all 3 tables, shrinks only on biodeg; K − H unchanged; t2's control weak (Mx gains only on biodeg) |
| E46 | The full MNAR family: spambase, the 20nan rung and biodeg's tilt dial | 2026-10-17 | done | supported: H beats the weak bar under MNAR on 4 of 4 new pairs; dial dose-response no (flat 0.25–0.5, then rising; H loses to the bar at slope 2.0); Mx beats G only at slope 2.0 |
| E47 | A deployable calibration: fitted on the validation mask, read with H | 2026-10-18 – 2026-10-19 | done | supported by the rule (HC_m better than H on 4 of 6 named, worse on none) but small: at most 0.4% of H, keeping 3–29% of the oracle calibration's gain; kr-vs-kp unchanged |
| E48 | MaCoDE as an external deep baseline (vendored, inductive, the paper's settings) | 2026-10-19 | done | TRIDENT beats MaCoDE on 20/21 (development) and 14/15 (confirmation), never worse; MaCoDE beats the strong tier on 4 of 15 confirmation variants, so an external deep baseline only; strong on large or categorical tables, weak on small ones |
| E49 | D1 of T28: the decode curves, pre-trained against not, from the store | 2026-10-19 | done | washout on pendigits (+58% head start erased by epoch ~185 of 450), real transfer on kr-vs-kp (M − C +2.5% at the minima), no clear effect on credit-g |
| E50 | The decode stage's levers against washing out the encoder (freeze, encoder LR) | 2026-10-19 – 10-20 | done | refuted: F100 +3.4% and L10 +11.6% worse on pendigits; L10 also worse on kr-vs-kp; no pre-training is 1.2% worse on pendigits, equivalent on kr-vs-kp |
| E51 | Today's default on fresh seeds at 20nan, the stalest variants | 2026-10-20 | done | holds: K − bar better 7 / none 1 / worse 1 (electricity), no reversal; K − strong 6 / 3 / 0; KC better than K on letter and pendigits at 20nan (−2 to −3%) |
| E52 | T28's D3: a frozen encoder, pre-trained against random | 2026-10-20 | done | mixed: frozen FN beats random on pendigits (−53%) and kr-vs-kp (−16%), not on credit-g; the full decode overtakes it (+10 to +21%) and C0 ≈ G |
| E53 | T28's D2: collapse and linear probes on pre-training, and the encoder's drift | 2026-10-20 | done | no collapse under N (0 of 3); value information present (pendigits +36%, kr-vs-kp +7.5%, credit-g none); BATCH 64 moves credit-g's probe; the decode keeps 40–60% CKA |
| E54 | T29's test: is the boosters' lead on electricity carried by `date` as a key? | 2026-10-20 | done | supported: with the row's date K − bar is worse (+0.025, +0.033 at 20/60nan); without it no worse (−0.034 better, −0.002); `day`'s +0.13 lead vanishes without the date |
| E55 | TabPFN v2 as an external foundation-model baseline | 2026-10-21 | done | TabPFN beats the strong tier on 11/15 confirmation variants (rule: propose it for the strong tier); K − TabPFN 6/4/5 (confirmation), 8/6/7 (development); TabPFN wins at 80nan |
| E56 | ADR 0025's panel on K against TabPFN, confirmation set | 2026-10-21 | done | RMSE agrees everywhere; MAE disagrees on biodeg_40nan and pendigits_40nan (K's wins); K keeps the spread better on 14 of 15 (TabPFN's 80nan wins come with shrunk fills) |
| E57 | The default output against TabPFN: KC and H | 2026-10-21 | done | KC − TabPFN 6/4/1 equivalent/4 on confirmation (all 4 losses at 80nan); only letter_80nan changes (worse → equivalent); H − TabPFN 5/5/5 |
| E58 | The strong tier with TabPFN on the seed sets E55 did not cover | 2026-10-21 | done | K − strong: 42/7/13 8/7/1 → 3/9/4, 404/505/606 6/4/2 → 3/2/7, E51 6/3/0 → 1/7/1; MNAR: H − TabPFN 6/4/0, TabPFN gains no ground under MNAR |
| E59 | ADR 0018's bigger encoder on the large tables at 40–80nan | 2026-10-21 – 2026-10-22 | done | mixed: ALL − G on K better 3/6 (both at 40nan, pendigits_60nan), worse on letter_80nan (+0.4%, inside the SESOI); on KC 4/0; gain fades with the rate; the 80nan gap to TabPFN does not close |
| E60 | Are TRIDENT's and TabPFN's errors complementary? A blend of their fills | 2026-10-21 | done | complementary: the blend beats both on 10/15 (8/9 at 40–60nan; at 80nan only pendigits and letter); blend − K 14/1/0, blend − TabPFN 11/1/3 equivalent/0 |
| E61 | Where does K lose to TabPFN on kr-vs-kp and credit-g? A per-column read | 2026-10-22 | done | no target: no column stuck at the marginal on any of 6; K learns every column TabPFN learns, a few points less (gain correlation +0.76 to +0.94); T10's weighting half closes |
| E62 | Fresh MCAR draws: is a result tied to one missingness pattern? | 2026-10-22 | done | holds: no reversal on K − bar or K − strong across 3 draws of 4 variants; drifts on credit-g_60nan K − bar and pendigits_20nan KC − strong; the draw moves a contrast about as much as the fold-and-seed interval (biodeg_80nan about twice) |
| E63 | A MAR smoke against matched MCAR controls | 2026-10-22 | done | loses ground: (H − strong) MAR minus control worse on biodeg and kr-vs-kp, better on kc2; (H − bar) never worse; unlike MNAR, TabPFN gains under MAR on 2 of 4 |
| E64 | The MAR family: does MAR cost the model ground against the strong tier? | 2026-10-22 – 2026-10-23 | done | refuted: (H − strong) MAR minus control worse on 1 of 12 (biodeg_60nan, replicating the smoke); (H − bar) worse on 3 (the small numerical tables at 60nan); the smoke's "loses ground" does not survive |
| E65 | Do decode masks that follow the missingness help under MAR? | 2026-10-22 – 2026-10-23 | done | refuted: P − G on H better on 0 of 12 under MAR, worse on 6; worse on 5 under the control; the interaction is null on 11; the flag stays off |
| E66 | Does E60's complementarity hold on other tables and seeds? | 2026-10-23 | done | complementary at the floor: the blend beats both on 3 of 9 (spambase_80nan, vehicle_60nan, biodeg_60nan); where one method dominates it lands near the better one; on credit-g it cannot reach TabPFN (categorical cells) |
| E67 | The gaps as `[NULL]` in the decode stage, alone: does the token help under MNAR? | 2026-10-23 | refuted | the interaction on H is better on 1 of 8 pairs and worse on 2; on biodeg's dial `[NULL]` alone costs more as the tilt steepens, so Mx's signal came from its other two changes |
| E68 | The tuned bar on the MAR folds: D4 under MAR | 2026-10-23 | mixed | (H − tuned bar) MAR minus control worse on 3 of 12 (biodeg/kc2/vehicle at 60nan), better on 2; the model is never behind the tuned bar on E64's family; D4 not lower under MAR |
| E69 | Per-column weights for the K + TabPFN blend, cross-fitted | 2026-10-23 – 2026-10-24 | mixed | weighted − TabPFN better on 3 of 10 hard variants (the 80nan ties), worse on 1 (kr-vs-kp_60nan, +0.0016); beats both on 13 of 21 (equal blend 10); categorical tables reach TabPFN, not past it |
| E70 | Classification step zero, Stage 0: does HEAD on gorgona8 reproduce the old sweep's folds? | 2026-10-23 | does not reproduce | fold differences up to 0.026 (vehicle) and 0.076 (kc2) macro-F1, against a 0.009 duplicate spread; the regression test passes; Stage 2 reruns arm A on gorgona8 |
| E71 | Classification step zero, Stage 2: what does pre-training buy classification under the fork's defaults? | 2026-10-23 – 2026-10-24 | no gain detected | B − A and C − A no verdict at every level (means −0.005 to +0.004 macro-F1), seeds 42 and 7; the paper's +1.7 points is outside the intervals at 0–60nan |
| E72 | An imputer that models the mechanism: does not-MIWAE shrink the MNAR bias? | 2026-10-24 | mixed | interaction better on 3 of 10 (vehicle at 60 and 20nan, biodeg slope 2.0), worse on none; not-MIWAE's fills fail on biodeg and spambase (impute_score 1.7–9.4); on vehicle it matches the model and its bias moves least of 12 |
| E73 | not-MIWAE with a mean-based fill on biodeg and spambase | 2026-10-24 | supported by the count, one informative pair | interaction better on 3 of 6, worse on none; 2 of the 3 are flagged (fill not below the mean fill); the mean fill removes E72's failure but both VAEs sit near the mean fill on these tables |
| E74 | The per-column KC + TabPFN hybrid as an output, on fresh seeds | 2026-10-24 | mixed | better than KC on 7 of 10 (rule needed 8), worse than TabPFN on 2 (kr-vs-kp 40/60nan, ≤0.005); beats both on E69's same three numerical 80nan variants; TabPFN alone beats KC on 8 |
| E75 | A test-time re-masking ensemble: averaged passes and their spread | 2026-10-24 – 2026-10-25 | mixed (accuracy); spread meets the uncertainty bar | remask − single better 4 / worse 4 (K), 6 / 4 (H), worse on pendigits and letter 40/60nan; gains at 80nan are shrinkage (dispersion lower 15/15; calibrated worse than KC on 8); numerical spread ranks errors on 12/15 under K and H, coverage90 0.17–0.66 |
| E76 | Does the re-masking spread rank cells on the development variants? | 2026-10-25 – 2026-10-26 | supported | within-column signal on 14 of 15 up to 60nan under K and H, none against (credit-g_60nan the exception); categorical: single-pass confidence beats the vote share 9/9; K reproduced the thesis-table runs exactly |
| E77 | Does the re-masking spread make intervals narrower at the same coverage? | 2026-10-25 | refuted | spread interval wider than a per-column constant one on 15 of 15 (K) at the same 90% coverage; +9% to +144% at 40nan; the spread ranks but cannot adapt a width |
| E78 | Which columns does the decoder fill each column from? An occlusion map | 2026-10-26 – 2026-10-27 | supported | faithful on 9 of 9 real tables at 40nan (D +0.04 to +0.41); synthetic blocks recovered, AUROC 0.979 (|Spearman| 0.847) |
| E79 | Does the occlusion map hold at 60nan? | 2026-10-27 | supported (at the bar) | faithful on 7 of 9 at 60nan (kc2, credit-g inconclusive), none against; synthetic AUROC 0.914; every D 29–74% smaller than at 40nan |
| E80 | Does the spread grow when a cell's top sources are missing? | 2026-10-27 | mixed | specific on 7 of 16, against on 6; the spread falls as a row's gaps grow (16 of 16) while error rises with missing top sources (16 of 16) |
| E81 | Does a decoder that can tell a real gap from its own masks read the gap pattern under MNAR? | 2026-10-27 | mixed | null arm reads the pattern at slopes 0.25–1.0 (S +0.02 to +0.07) and on vehicle/kc2 MNAR, not at MCAR, but only +0.005 at slope 2.0; less accurate than mask on 11 of 11 |
| E82 | Can the hybrid's weights be chosen without the complete table? | 2026-10-27 | refuted | better than H on 10/10 and than KC on 7/10 (never worse), but worse than TabPFN on 5 and than the oracle weights on 6; the loss is the selection (small and categorical tables) |
| E83 | TabPFN v2's classifier against TRIDENT's classification, on E71's folds | 2026-10-27 | done | TabPFN ahead at every level by +0.017 to +0.024 macro-F1; TRIDENT leads only on credit-g and electricity, through its class-weighted loss (post hoc) |
| E84 | Does the re-masking spread still rank errors under MNAR and MAR? | 2026-10-27 – 2026-10-28 | supported (full scope) | signal on 12 of 12 under K and H, none against (lowest bound +0.084); on biodeg the ranking weakens steadily with the MNAR tilt; 11 cells under torch 2.11.0 |
| E85 | Does the occlusion map hold at 20nan and 80nan? | 2026-10-27 – 2026-10-28 | 20nan supported, 80nan refuted | 20nan: faithful on 8 of 9 (kc2 inconclusive), synthetic AUROC 0.994; 80nan: faithful on 4 of 9, not faithful on biodeg/kc2/spambase/credit-g; the map holds from 20 to 60nan |
| E86 | Do gorgona8 and medusa1 give the same fold scores for the same cell? | 2026-10-28 | done | no verdict on either task; per-fold differences up to 0.164 (imputation) and 0.074 (classification): a study stays on one machine |
| E87 | Does pre-training help classification with ten folds and five seeds? | 2026-10-28 – 2026-10-29 | refuted | B − A equivalent (inside ±0.01) at all five levels, −0.0035 to +0.0022; the paper's +1.7-point gain is excluded |
| E88 | Does the occlusion map hold under MNAR and MAR? | 2026-10-28 | supported | faithful on 11 of 12 (kc2_probit inconclusive); self-masking weakens D with the slope, MAR strengthens it |
| E89 | Can fewer or better-fed choices close the deployable hybrid's gap to TabPFN? | 2026-10-28 | supported (development) | `shrunk` better than H 10/10, behind TabPFN on 2 (kr-vs-kp); `table` behind TabPFN on none; fresh seeds to confirm |
| E90 | Does the deployable hybrid's `table` rule hold on fresh seeds? | 2026-10-28 – 2026-10-29 | supported | better than H on 9/10, worse than TabPFN on none (fresh seeds); `shrunk` mixed (4 behind) |
| E91 | Does the deployable hybrid cost anything where it is not needed? | 2026-10-28 – 2026-10-29 | supported | worse than H on none of 7, worse than TabPFN on none (better on 6) |
| E92 | Does TabPFN v2's classification lead hold on ten folds, and does class balancing close credit-g and electricity? | 2026-10-28 – 2026-10-29 | supported (both arms) | balanced TabPFN − TRIDENT +0.018 to +0.037 macro-F1, ahead at 5 of 5 levels; balancing closes credit-g and electricity |
| E93 | Does the deployable `table` hybrid hold under MNAR and MAR? | 2026-10-29 | mixed | better than H on 6/12 (rule 8), worse on spambase_probit; worse than TabPFN on credit-g_marf only; H already leads TabPFN off MCAR |
| E94 | Is the machine's shift inside the SESOI? | 2026-10-29 | classification equivalent; imputation no verdict | macro-F1 +0.0009 [−0.0056, +0.0073]; imputation +0.54% [−0.06%, +1.13%]: split by seed allowed for classification only |
| E95 | Does the deployable `table` hybrid hold at 20nan? | 2026-10-29 | supported | worse than H or TabPFN on none of 9; better than both on 6 |
| E96 | Is the imputation shift inside the SESOI once kc2 is left out? | 2026-10-29 | equivalent | +0.04% [−0.30%, +0.38%]: imputation on credit-g/vehicle/biodeg may split by seed |
| E97 | Step zero Stage 1: the CPU bar on the sweep's folds | 2026-10-29 | done (descriptive) | untuned native HGB leads TRIDENT by +0.015 to +0.033 macro-F1 at 20–80nan; best arm missForest+ind+HGB at 20–60nan |
| E98 | Step zero proper (H1c): does TRIDENT's classification lead survive a fair rerun? | 2026-10-29 – 2026-10-30 | refuted | the tuned GBDT bar beats tuned TRIDENT at every level, by 0.024–0.032 macro-F1 at 40–80nan; tuning does not move TRIDENT off the fork budget |
| E99 | Does TRIDENT generally beat MLP, SAINT and TabNet on classification at 40–80nan? | 2026-10-31 – 2026-11-01 | supported | leads all three; over MLP +0.013/+0.008 at 40/60nan and a tie at 80nan; SAINT +0.03–0.04; TabNet +0.09–0.11 (a weak TabNet) |
| E100 | Does a steps-aware training batch help the small tables? (T14) | 2026-10-30 | refuted | S8 better on 0 of 16, worse on 4 (credit-g 40/60nan, biodeg 20/60nan); T14 closed |
| E101 | Does pendigits still gain from batch 1024 with the learning rates x4, and from a longer decode? (T11) | 2026-10-30 | supported | P600 better on 3 of 4 (−5.4%, −4.3%, −1.2% at 20–60nan), equivalent at 80nan; a fresh-seed confirmation next |
| E102 | Does E101's pendigits gain replicate on fresh seeds? | 2026-10-30 – 2026-10-31 | not replicated | better on 3 (−5.8%, −4.2%, −1.2% at 20–60nan, as in E101), worse at 80nan (+0.42%, under the SESOI); the rule asked for worse on none |
| E103 | Does the large batch and longer decode help letter and electricity? | 2026-10-31 | letter mixed; electricity refuted | letter −2.9%/−1.5% at 20/40nan, worse +0.2% at 80nan; electricity better on none |
| E104 | Does the large batch hold on pendigits and letter at 20–40nan, on fresh seeds? | 2026-10-31 | replicated | better on 4 of 4: pendigits −5.9%/−4.1%, letter −3.3%/−1.5%; an ADR proposal for the user |
| E105 | Does the re-masking spread still rank errors under MNAR and MAR at 40nan? | 2026-10-31 | supported | a signal on 12 of 12 under K and H, none against; weakens on biodeg with the tilt, as at 60nan |
| E106 | Was E99's TabNet undertrained? Its configuration with a bigger budget | 2026-11-01 | holds | TRIDENT still leads TabNet-B by +0.08 to +0.10; the budget adds +0.008 to +0.016 to TabNet |
| E107 | The deep baselines at 00 and 20nan (descriptive) | 2026-11-01 | done (descriptive) | TRIDENT ahead of SAINT and TabNet at both; MLP ahead at 00nan (−0.012), TRIDENT ahead at 20nan (+0.009) |
| E108 | The thesis tables' cells ADR 0036 changed, rerun on today's default | 2026-11-01 – 2026-11-02 | done | only the five ADR 0036 variants moved, all toward TRIDENT; pendigits_20nan now beats TabPFN on both development sets |
| E109 | Does the large batch help pendigits_60nan on fresh seeds? | 2026-11-01 | supported | −1.34%, every seed below zero; the third time (E101, E102); adding it to ADR 0036 is the user's call |
| E110 | Does the re-masking spread still rank errors under MNAR and MAR at 20nan? | 2026-11-01 – 2026-11-02 | supported | a signal on 12 of 12 under K and H, none against; no weakening with the tilt at 20nan |
| E111 | E99 on fresh seeds: does TRIDENT still lead MLP and SAINT at 40–80nan? | 2026-11-02 | replicated | MLP +0.009/+0.007/tie, SAINT +0.035/+0.035/+0.029, as in E99 |
| E112 | Does an EMA target make classification pre-training help? (T13) | 2026-11-02 | mixed | E − B higher at 40nan (+0.005) and 60nan (+0.009), equivalent elsewhere; below the SESOI |
| E113 | Does the bigger encoder still help pendigits and letter at 40–60nan on today's defaults? (T32) | 2026-11-02 – 2026-11-03 | supported | better on 4 of 4: pendigits −6.0%/−3.1%, letter −5.5%/−1.1% |
| E114 | Does the EMA target's gain at 40–60nan replicate on fresh seeds? | 2026-11-02 – 2026-11-03 | partial | E higher at 60nan (+0.008), no verdict at 40nan (+0.009, one seed below zero); below the SESOI; T13 closes |
| E115 | TRIDENT against MLP and SAINT under MAR and MNAR at 60nan (descriptive) | 2026-11-03 | done (descriptive) | SAINT +0.045/+0.043 (MNAR/MAR); MLP +0.011 under MAR, no verdict under MNAR (+0.006) |
| E116 | Does the bigger encoder's gain on pendigits and letter at 40–60nan replicate on fresh seeds? | 2026-11-03 | replicated | better on 4 of 4 at E113's sizes (−6.3%, −3.1%, −5.5%, −1.2%); ADR 0037 proposed |
| E117 | Does the bigger encoder help pendigits and letter at 80nan? | 2026-11-03 | mixed | pendigits −0.39% better, letter +0.37% worse, both under the SESOI; ADR 0037 stops at 60nan |
| E118 | Does pre-training help classification under the upstream code's defaults? | 2026-11-03 | refuted | B − A equivalent at every level (−0.0009 to +0.0023): no pre-training gain under the upstream defaults either, as in E87 |
| E119 | Does ADR 0037's bigger encoder help pendigits and letter under MAR and MNAR? | 2026-11-03 | holds (MAR and MNAR) | BIG − M better on 4 of 4 MAR (−3.6% to −5.9%) and 4 of 4 MNAR (−1.8% to −6.9%), worse on none; ADR 0037 extended (decision 3) |
| E120 | Does TRIDENT lead MLP under MNAR on fresh seeds? | 2026-11-03 | no verdict | TRIDENT − MLP under MNAR +0.0025 [−0.0090, +0.0141]; with E115, no lead over MLP can be claimed under MNAR |
| E121 | Does ADR 0018's bigger encoder help pendigits and letter at 20nan under MAR and MNAR? | 2026-11-03 | holds (MAR and MNAR) | BIG − M better on 2 of 2 MAR (−4.6%, −5.8%) and 2 of 2 MNAR (−5.0%, −6.5%), worse on none; ADR 0018 extended (decision 4) |
| E122 | C15 Stage 0: which MNAR variants carry informative missingness (gate G2)? | 2026-11-03 | invalid | G2's positive controls fail on 2 of 3 (biodeg, kc2); by the rule C15 stops at Stage 0 |
| E123 | C15's gate G2 again, read out of fold over every training and validation row | 2026-11-03 | valid | G2 holds, P = 5 variants; the outcome-dependent family carries a lot of signal (+0.76 to +0.85 at odds 3), five of seven self-masking variants too little |
| E124 | C15 Stage 1: gate G1 on the positive controls, and A1 against A2 on the development set | 2026-11-04 | G1 failed | G1 passes on 1 of 3, so C15 stops before Stage 2; on development `[NULL]` trails missForest + indicator in the same encoder, MCAR included |
| E125 | C15 Stage 2: A4 (MICE, no indicator), the complete and MAR tables; H2-c2, H2.2 and H2b on development | 2026-11-04 | withdrawn unrun | not run: G1 failed (E124, E128) |
| E126 | C15 Stage 3: H2's confirmation, A1 against A2 on fresh draws of P | 2026-11-04 | withdrawn unrun | not run: G1 failed (E124, E128) |
| E127 | C15 Stage 4 (optional): A4 on the dial, the sign arm, A3 and the null model A5 | 2026-11-04 | withdrawn unrun | not run: G1 failed (E124, E128) |
| E128 | C15's gate G1 again: A2 against A3 in decision mode | 2026-11-04 | G1 failed again | 1 of 3; C15 stopped for good, T45 closed, H2 undecided; `[NULL]` reads an informative gap on every control |
| E129 | C1 cut 1: gate G1, the indicators-only probe on the primary MNAR files and their MCAR siblings | 2026-11-04 | G1 passes | 4 of 4: the primary MNAR files' gap patterns carry outcome information their MCAR siblings' do not |
| E130 | C1 cut 2: the integrity smoke, S, T, B and BT on biodeg_probit_60nan, deterministic | 2026-11-04 | passes | integrity check 1 holds; cut 3 starts |
| E131 | C1 cut 3: S against T on the four MNAR 60nan files and their MCAR siblings; G2; the anchor | 2026-11-04 | inconclusive | no pre-training channel: S ≈ B, and S and T tie within about ±0.01 on every file; G2 fails |
| E132 | C1's channel probe: a frozen pre-trained encoder against a frozen random one, head only | 2026-11-04 | done (washout) | a frozen pre-trained encoder is worth about one macro-F1 point to a frozen head; full fine-tuning adds ten times that from either start |
| E133 | C1's fine-tuning fix: encoder at a tenth of the rate, or frozen for 50 epochs, against S; the probe with a converging head | 2026-11-04 | no verdict | neither a tenth of the rate nor a 50-epoch freeze keeps anything of pre-training; fine-tuning's side of C1 closed |
| E134 | The fine-tuning budget: 30 and 50 epochs against 150 under cosine_legacy | 2026-11-04 | no verdict | S30 −0.0081, S50 −0.0009 against 150 epochs; S50 a cost argument only (the user's call), no ADR change |
| E135 | Fine-tuning's schedule: cosine, warmup_cosine, plateau and constant against cosine_legacy | 2026-11-04 | no verdict | no schedule beats `cosine_legacy` (every arm Holm p ≥ 0.85); it stays fine-tuning's default |
| E136 | Label-scarce fine-tuning: does pre-training open a channel at a tenth or a quarter of the labels? | 2026-11-04 | gate open at 25%; split inconclusive | S − B +0.016 at a quarter of the labels, the first positive pre-training channel under full fine-tuning; S − T inconclusive under MNAR, T ahead under MCAR |
| E137 | TabPFN v2 under informative missingness: native and explicit-mask arms beside A1 | 2026-11-04 | done | TabPFN's lead is robust to value-dependent MNAR and the explicit mask adds nothing; it disappears only under outcome-dependent MNAR (A1 ahead on kc2); ADR 0032 unchanged |
| E138 | The quarter-label pre-training channel on fresh seeds, validation scarce too | 2026-11-04 – 2026-11-05 | holds | the quarter-label channel on fresh seeds, validation scarce: S25V − B25V +0.022 [+0.009, +0.035], better on 3, worse on none |
| E139 | H2 under outcome-dependent MNAR: F3 against same-seed MCAR siblings, TabPFN beside A1 | 2026-11-04 – 2026-11-05 | shrinks | the first positive H2 reading: TabPFN's lead shrinks under outcome-dependent MNAR (native −0.045, mask −0.036; 12 of 12 files) |
| E140 | The label-fraction curve under a scarce validation split: a tenth and a half | 2026-11-05 | done (descriptive) | monotone: pre-training is worth more the scarcer the labels (+0.03 at a tenth, +0.004 with every label) |
| E141 | Stage 2: the quarter-label channel on the 21 confirmatory variants, five seeds | 2026-11-05 | holds | +0.010 [+0.005, +0.016] over the 21 confirmatory variants, 8 better, none worse; smaller than on the 60nan tables |
| E142 | H2's fresh-draw confirmation (conditional on E139 reading "shrinks") | 2026-11-05 | confirmed | E139 replicates on a fresh draw and fresh seeds: `[NULL]` gains 0.03–0.05 macro-F1 on TabPFN under outcome-dependent MNAR; ADR 0032 unchanged |
| E143 | The quarter-label channel at 20, 40 and 80% missingness | 2026-11-05 | done (descriptive) | the channel is flat at +0.023 to +0.026 from 20 to 60nan and closes at 80nan |
| E144 | The selector × seeds squares at a tenth and a quarter of the labels | 2026-11-05 | not supported | selector effect −0.006 at a tenth and at a quarter; the E136 / E140 difference at a tenth is the seeds |
| E145 | Choosing the decode checkpoint by a distributional score | 2026-11-05 | done (trade-off) | `dist_score` −0.19 (better on 12 of 12) at a cost in `impute_score` +0.040 (worse on 7); at 80nan the `impute_score` checkpoint is near the mean/mode fill; flag stays off |
| E146 | Which fills serve a downstream classifier: the checkpoint by `impute_score` or by `dist_score`? | pilot, 2026-11-05 | done (pilot) | a classifier fitted on complete rows reads the `dist_score` checkpoint's fills better: +0.014 [+0.011, +0.018], 5 better, none worse; no difference under impute-then-learn |
| E147 | Which score orders imputers as a classifier does, across TRIDENT, the strong baselines and three mechanisms? | pilot, 2026-11-05 – 2026-11-06 | mixed (pilot) | run as E149 on a local branch and renumbered; `dist_score` orders imputers like the classifier better only at MCAR 80nan; no case to replace `impute_score` |
| E148 | Observed cells hidden on MIMIC-IV tables with natural gaps | 2026-11-05 – 2026-11-06 | supported | on both MIMIC-IV natural-gap tables the decoder beats the bar's best baseline by about 1.5% of its score |
| E149 | Real gap patterns transplanted onto complete rows | 2026-11-05 – 2026-11-06 | supported | under transplanted real gap patterns the decoder beats the bar on both donor tables (−0.046 cardio, −0.027 SOFA); against TabPFN it leads on cardio, trails on SOFA |
| E150 | Fills and gap patterns judged by a mortality classifier | 2026-11-05 – 2026-11-06 | not supported; pattern holds on SOFA only | the decoder's fills do not help a mortality classifier over the mean/mode fill; the gap pattern helps on SOFA only (+0.009 macro-F1) |
| E151 | Intervals calibrated per bin of a row's gaps | 2026-11-06 | Q1 supported, Q2 refuted | an interval binned by the row's gaps restores coverage; the spread still does not adapt a width; ADR 0030 amended (decision 8) |
| E152 | C15's positive-control gate on the SOFA table's natural gaps | 2026-11-06 | G1 failed | on the SOFA table's natural gaps the indicator arm is not shown to beat the plain fill on log loss; RQ2 stops at the gate there too |
| E153 | ADR 0030's binned interval under real gap patterns | 2026-11-06 | refuted | under real gap patterns one width per column already covers every tertile of the row's gaps |
| E154 | ADR 0030's binned interval on the natural gaps' rows | 2026-11-06 | refuted | on the natural gaps' rows one width per column already covers; with E153, the binning adds nothing on MIMIC-IV |
| E155 | H2 behind an external gate: A1 against A2 on fresh seeds | 2026-11-06 | inconclusive | both primaries inconclusive (primary 1 leans against A1); secondary gains: A1 reaches parity with A2 only on the outcome-dependent files |
| E156 | Does A1 close on A2 where the gap depends on the outcome? MIMIC-IV complete tables, known mechanisms | 2026-11-06 – 2026-11-07 | not confirmed | every call no verdict: A1 does not trail A2 under MCAR on the MIMIC-IV tables, so there is nothing for the outcome mechanism to close |
| E157 | ReMasker as an external deep baseline | 2026-11-06 – 2026-11-07 | done (external baseline only) | K better than ReMasker on 9 of 9; above the strong tier on 1 of 9; the 60–80nan arm barely trained (keep-count defect) |
| E158 | ReMasker with the paper's re-mask count | 2026-11-07 | done (external baseline only) | with the paper's re-mask rule K beats ReMasker on 9 of 9; above the strong tier on 2 (pendigits 40/60nan); the thesis sentence was accepted |
| E159 | ReMasker on letter, the paper's rule | 2026-11-07 – 2026-11-08 | done | K better than ReMasker on letter 3 of 3 (12 of 12 numerical); ReMasker above the strong tier on 4 of 12; an ADR 0021 amendment is the user's call |
| E160 | ReMasker off MCAR: the MAR and MNAR families | 2026-11-07 – 2026-11-08 | refuted | ReMasker does not gain ground off MCAR: worse on 1 of 12 table-rates; H better than ReMasker on 11 of 12 mechanism variants |
| E161 | ReMasker on the MIMIC-IV tables with natural gaps | 2026-11-08 | better by the rule, arm in doubt | the decoder beats ReMasker on both tables, but ReMasker is worse than the mean fill there (edge-piled columns); no sentence drawn |
| E162 | The deployable hybrid with missForest where TRIDENT trails it | 2026-11-08 | supported | the deployable rule with missForest as the other side turns TRIDENT's 80nan loss on vehicle and biodeg into a lead over missForest |
| E163 | The deployable hybrid on the MIMIC-IV transplant variants | 2026-11-08 – 2026-11-09 | supported | on MIMIC-IV transplant variants the `table_tabpfn` hybrid closes H's gap to TabPFN on the SOFA `tmatch` and is equivalent to H on cardio |
| E164 | The missForest-side hybrid on every variant with T39's cell tables | 2026-11-08 | mixed | `table_missforest` worse than H on 1 of 38 (kc2_marf_60nan), worse than missForest on none, better than H on all 7 where H trails missForest |
| E165 | A deployable rule that picks the hybrid's other side | 2026-11-08 | mixed | the in-sample side pick is worse than H on 2 small tables; helps where missForest is the better side; took missForest on 33% of folds |
| E166 | E163 on fresh seeds | 2026-11-09 | supported | E163 replicates on fresh seeds: on the SOFA `tmatch` the hybrid closes H's gap to TabPFN and is worse than neither |
| E167 | E164 and E165 on fresh seeds | 2026-11-09 | supported (the pick mixed) | `table_missforest` worse than H or missForest on none of 12, better than H on 10; the in-sample pick's spambase_probit loss replicates |
| E168 | A cross-fit side pick | 2026-11-09 | supported | the cross-fit side pick is worse than H on none of 12 and better than `table_tabpfn` on 7 |
| E169 | The cross-fit side pick on the other 26 variants | 2026-11-09 – 2026-11-10 | mixed | on the other 26 variants the cross-fit pick gains nothing over `table_tabpfn` and loses to it on 2 |
| E170 | Does the cross-fit pick remove the hybrid's weakness off MCAR? | 2026-11-09 – 2026-11-10 | mixed | every hybrid loses to H under the steepest self-masking (biodeg_probit2p0_60nan); decision 6's MCAR-only scope stands |
| E171 | The cross-fit side pick on the MIMIC-IV transplant variants | 2026-11-09 – 2026-11-10 | mixed | the cross-fit pick is worse than H on none of the MIMIC-IV transplant variants but worse than `table_tabpfn` on the SOFA `tmatch` |
| E172 | The cross-fit side pick on E93's off-MCAR variants, fresh seeds | 2026-11-09 – 2026-11-10 | mixed | the cross-fit pick removes E93's spambase_probit loss, not the loss both sides share under the steepest self-masking |
| E173 | ADR 0031 decision 6's hybrid on the MIMIC-IV tables with natural gaps | 2026-11-10 – 2026-11-12 | supported | on the natural-gap MIMIC-IV tables the hybrid is better than H on cardio, equivalent on SOFA, better than TabPFN on both seed sets |
| E174 | ADR 0031 decision 6's hybrid at the thesis seeds, on the 26 MCAR variants | 2026-11-10 – 2026-11-12 | supported | decision 6's hybrid at the thesis seeds 101/202/303: worse than H on none of 26 and than TabPFN on 1 (credit-g_80nan); better than H on 19 |
| E175 | Multiple imputation from H's fills: do Rubin's intervals cover? | 2026-11-12 | supported, not proper | residual draws around H's fill cover better than the single fill on 13 of 15 variants, worse on none; not proper at 80% missing (slopes), and the truth-filled control fails on kc2 and biodeg |
| E176 | A MIMIC-IV table past TabPFN's context: does the decoder hold against TabPFN v2? | 2026-11-12 – 2026-11-13 | supported | on a 65,366-row MIMIC-IV table the decoder is better than TabPFN v2 on natural gaps (−0.099) and transplanted patterns (−0.058); level under MCAR (−0.004), so the lead tracks the real patterns, not the row cap |
| E177 | TRIDENT on 10,000 rows of mimic-wide: does the lead over TabPFN v2 need the other rows? | 2026-11-13 | supported | trained on 10,000 rows a fold the decoder is still better than TabPFN v2 on natural gaps (−0.083) and transplanted patterns (−0.047), 84% and 82% of E176's lead; under MCAR it falls behind TabPFN (+0.009) |
| E178 | The deployable hybrid on mimic-wide: safe and still a gain where TabPFN alone is weak? | 2026-11-13 – 2026-11-14 | refuted | on mimic-wide the hybrid is equivalent to H on natural gaps and transplanted patterns (+0.0000 on both) and better than TabPFN v2 (−0.099, −0.058): harmless and unneeded, decision 6's scope not extended; under MCAR a small gain over H (−0.0024) |
| E179 | Multiple imputation with draws joint across a row's gaps: do they cover where per-cell draws fail? | 2026-11-13 – 2026-11-14 | MI-R refuted, MI-J mixed | neither joint arm is proper: jointly drawn residuals are better than per-cell draws on 0 of five 80% variants (worse on 2), chained model draws on 2 (worse on credit-g_80nan); mean coverage at least 0.90 on 2 and 7 of 15 (12 required); the gain over E175's draws comes from drawing from the model, not from the chain |
| E180 | TRIDENT on 10,000 rows of mimic-wide at the full table's optimizer steps: is the capped arm's loss rows or steps? | 2026-11-14 – 2026-11-19 | refuted (rows) | the capped arm's loss is rows: at the full table's steps the 10,000-row decoder is slightly worse than at 450 epochs (S − C +0.002 on all three variants), so further from the full one (S − F +0.019 natural, +0.013 tmatch, +0.014 mcar) |
| E181 | Does TRIDENT stay competitive when `impute_score` is measured against the class-conditional fill and selected by it? | 2026-11-17 – 2026-11-18 | supported | Kc better than the class-conditional fill on 23 of 26 MCAR variants, worse on `pendigits_80nan` (1.172); against the bar better 20 / worse 1, against the strong tier better 18 / worse 2, no call differing from `impute_score`'s; selecting by the new score keeps the default's epoch (Kc − K equivalent on the 7 mixed variants) |
| E182 | Does TRIDENT hold against its baselines on a distributional score that sees the rows (sliced Wasserstein)? | 2026-11-18 | mixed | against the best strong baseline on `sw_score`: better 9, no difference 6, worse 11 of 26 (on `dist_score` 7/6/13, on `impute_score` 18/6/2); behind mostly at 80nan and on `credit-g` |
| E183 | Does choosing the decode checkpoint by the sliced Wasserstein score lower it in the output, and at what cost in `impute_score`? | 2026-11-18 – 2026-11-19 | supported | choosing the checkpoint by `sw_score` lowers it on 15 of 26 MCAR variants, worse on none (−0.27 on credit-g_80nan, where the default keeps epoch 14); costs `impute_score` on 6 (most credit-g, +0.042 at 80nan); against the strong tier on `sw_score` 13 better / 7 worse against the default's 10 / 11 |
| E184 | A sliced Wasserstein term in the decode loss: do fills trained on the rows' joint distribution score better on it? | 2026-11-19 – 2026-11-20 | mixed | the term lowers `sw_score` on 5 of 18 MCAR variants with the `sw_score` selector and 4 with the default, worse on 2 in each; large only on spambase_20nan (−0.23 / −0.20); costs `impute_score` on 5–6; no default change |
| E185 | Does E184's sliced Wasserstein loss term lower the output's sliced score on the larger tables? | 2026-11-20 – 2026-11-22 | mixed | better on 4 (S selector) and 3 (default) of 8, worse on pendigits_20nan and letter_20nan in both (up to +0.153); large gain only on electricity_20nan (−0.075); `impute_score` worse on 6; no default change |
| E186 | Is the decoder's fill chosen by the sliced Wasserstein score more useful to a downstream classifier than the default, and than leaving the gaps? | 2026-11-22 | S, small and fragile | forest on each table's own rows: F1(S) − F1(K) +0.0035 [+0.0009, +0.0061] (corrected interval includes 0), carried by two variants; filling against gaps left missing: K +0.003, S +0.007, by table (K better on 9, numerical tables; worse on 5, kr-vs-kp 40–80nan and credit-g 60–80nan); complete table 0.135 above; no default change |
| E187 | On fresh seeds, is the fill chosen by the sliced Wasserstein score more useful to a downstream classifier than the default, and does the by-table split against leaving the gaps repeat? | 2026-11-22 – 2026-11-23 | S − K not replicated; by-table split replicated | fresh seeds 1717/8484/9595: forest on each table's own rows F1(S) − F1(K) +0.0018 [−0.0013, +0.0049] (six seeds pooled +0.0027, fragile); K − missing split by table repeats on 12 of E186's 14 calls, none opposite; S better on `sw_score` on 16 of 26, worse on none (E183 replicates); fitted on complete rows S − K +0.006 holds; no default change |
| E188 | Is the calibration of the default output why the decoder's fill serves a downstream forest worse than the gaps left missing on `kr-vs-kp` and `credit-g`? | 2026-11-23 to 2026-11-24 | calibration ruled out as the main cause on the core | undoing the calibration on the same model changes the forest's macro-F1 by −0.0003 [−0.0047, +0.0041] on the core (loss 0.0229) and by +0.0006 [−0.0015, +0.0027] on the other 11 variants, where the fill does not lose; `credit-g` alone no robust read |
| E189 | Does a forest lose on the decoder's fill to the gaps left missing because it cannot tell a filled cell from an observed one? | 2026-11-24 | no read on the primary | the control fails on the core pooled; on `kr-vs-kp` flag columns recover the whole loss to the gaps left missing (+0.0281 of 0.0269, for the decoder's fill and the mode alike); on `credit-g` flags cost the forest as much as the loss, cause open; not a recipe across 26 variants (better 5, worse 10) |
| E190 | Where does the imputation default stand on a wide table (`gas-drift`, 128 columns, 13,895 rows) against the baselines the runs score? | 2026-11-25 – 2026-11-26 | supported | the default's output is better than the bar's best baseline on 4 of 4 levels of `gas-drift`, by more as the gaps grow (−0.024 at 20nan, −0.050, −0.081, −0.189 at 80nan; induced `impute_score`); against the logged strong tier no difference at 20nan, better from 40nan (thin at 40nan); by absolute error missForest is ahead at 20–60nan; TabPFN v2 not in it; one table, MCAR |
| E191 | Does the imputation default's standing on a wide table repeat on `nomao` (118 columns, 34,465 rows), the confirmation table? | 2026-11-27 – 2026-11-29 | supported by the rule; 60–80nan degenerate | the default's output is better than the bar's best baseline on 4 of 4 levels of `nomao` (−0.071 at 20nan, −0.090, −0.006, −0.008 at 80nan; induced `impute_score`); clean at 20 and 40nan, while at 60 and 80nan a near-constant column's scale collapses, every method has the same squared error, the calls rest on the categorical columns and the 80nan interval ends at −0.000029; E190's growth with the gaps did not repeat; by absolute error missForest is ahead only at 20nan; TabPFN v2 not in it; MCAR |
| E192 | Does the downstream standing of the default's fill against the gaps left missing change when the gaps depend on other columns (MAR) instead of falling uniformly? | 2026-11-29 | `kr-vs-kp` MAR lowers (fragile); `pendigits` equivalent; `credit-g` not settled | [F1(K) − F1(missing)] under MAR minus under the matched control, forest: `kr-vs-kp` −0.0068 [−0.0126, −0.0010] (below the 0.01 margin; corrected interval includes 0; the gaps left missing gain +0.010 under MAR and K's fill +0.004), `pendigits` +0.0008 [−0.0005, +0.0021], `credit-g` +0.0050 [−0.0142, +0.0243]; no study verdict; one gap draw per variant; beside, logistic regression calls −0.0069 on `pendigits` (plain interval inside the margin); imputation side better than the bar on 18 of 18; **the `kr-vs-kp` call did not repeat on new draws (E193: +0.0071, opposite sign)** |
| E193 | Does E192's call on `kr-vs-kp` (MAR lowers the downstream standing of the default's fill against the gaps left missing) hold on new gap draws? | 2026-11-30 | contradicted (fragile): the sign reversed | on three new gap draws of `kr-vs-kp` and fresh seeds, [F1(K) − F1(missing)] under MAR minus under the matched control reads +0.0071 [+0.0035, +0.0108] (below the 0.01 margin; corrected interval includes 0; draw 2 carries it, +0.0151; draws 3 and 4 not settled and equivalent), against E192's −0.0068; K against mean/mode equivalent (+0.0034); the fill still loses to the gaps left missing on both sides (−0.0155, −0.0226); logistic regression equivalent (+0.0005); imputation side better than the bar on 13 of 18; whether E192's sign was its draw or its seeds is not separated |
| E194 | Does E192's call on `kr-vs-kp` (MAR lowers the downstream standing of the default's fill against the gaps left missing) repeat on its own gap draw under E193's seeds? | 2026-11-30 | not repeated: equivalent within 0.01 | on E192's own gap draw of `kr-vs-kp` under E193's seeds, [F1(K) − F1(missing)] under MAR minus under the matched control reads −0.0043 [−0.0089, +0.0004] (corrected [−0.0150, +0.0065]; one seed of three positive): E192's sign, inside the 0.01 margin by the plain interval only, so the draw and the seeds stay unseparated; beside and without a call, the draw minus E193's three draws on the same seeds and folds reads −0.0114 [−0.0163, −0.0065], the corrected interval ending at zero; no default change, no ADR |
| E195 | Does the default's standing against the bar hold on `biodeg`, the confirmation table (ADR 0026), on fresh seeds? | 2026-11-30 – 2026-12-01 | supported | the default's output is better than the untuned bar's best baseline on 4 of 4 levels of `biodeg` on seeds 1123/5813/2917 (−0.0480 at 20nan, −0.0771, −0.1025, −0.0506 at 80nan; induced `impute_score`, every seed agreeing); at 80nan the bar's best is the mean fill; beside, against missForest: better at 20 and 40nan, no difference at 60nan, worse at 80nan (+0.0230); the untuned bar and a table the defaults have seen, so a confirmation on fresh seeds only |
| E196 | On fresh seeds, is MAR's effect on the downstream standing of the default's fill lower on `kr-vs-kp`'s first gap draw than on its three later draws? | 2026-11-30 – 2026-12-01 | not settled | on fresh seeds and the same test folds, D of `kr-vs-kp`'s first gap draw minus D of its three later draws reads −0.0097 [−0.0183, −0.0011] (corrected [−0.0295, +0.0101]; one seed of three positive): neither confirmed nor equivalent within 0.01, so E194's printed contrast (−0.0114) stays a difference seen once; on these seeds draw 1's own D is not settled (−0.0051), draws 2 to 4 together read +0.0045 ("MAR raises", fragile) and the four draws together +0.0021, equivalent within 0.01; no default change, no ADR |
| E197 | Does the imputation default's standing against the bar, tuned or not, hold on three OpenML tables never run? | 2026-11-30 – 2026-12-01 | refuted | on three OpenML-CC18 tables chosen by a rule fixed before any metadata was fetched, the default wins on 2 of 12 variants, loses on 6 and is neither on 4 (a win is better than both the bar and the tuned bar): `climate-model-simulation-crashes` 0 wins and 4 losses, every one to the mean fill, which no imputer beats there (its features are nearly uncorrelated, largest pairwise correlation 0.106, post hoc); `wall-robot-navigation` 1 win, 1 neither, 2 losses (20nan to both bars, 80nan to the tuned bar); `tic-tac-toe` 1 win, 3 neither; the tuned bar moves three calls; still refuted with the degenerate table's losses counted as neither |
| E198 | Does the imputation default's standing against the bar, tuned or not, hold on the next three OpenML tables never run? | 2026-12-01 | supported | on the next three OpenML tables never run the default wins on 7 of 12 variants, is neither on 5 and loses on none, exactly at the threshold: `mfeat-zernike` 4 wins, `segment` 3 wins and 1 neither, `cmc` 4 neither (better than the untuned bar at 20 to 60nan, no difference against the tuned bar); the tuned bar moved three calls; not pooled with E197, which stays refuted, so the evidence over six never-run tables is mixed, one set each way; no default change, no ADR |
| E199 | Does the default's standing on `biodeg` (E195) hold against the tuned bar? | 2026-12-01 | supported | on `biodeg`, on E195's twelve runs, the default is better than the tuned bar at all four levels (−0.0438 at 20nan, −0.0764, −0.0858, −0.0206 at 80nan; induced impute_score, every seed agreeing), so by E44's reading against both bars the four are wins; the tuned bar's mean is below the untuned bar's at every level; a table the defaults have seen, the decoder's scores seen before the rule; no default change, no ADR |
| E200 | Does the imputation default's standing against the bar, tuned or not, hold on the six OpenML tables left in the draw? | 2026-12-01 | mixed | on the six OpenML tables left in the draw the default wins on 16 of 24 variants, is neither on 3 and loses on 5 (a win is better than both the bar and the tuned bar): `steel-plates-fault`, `wdbc` and `texture` 4 wins each, `churn` 3 wins and 1 neither, `diabetes` 1 win, 2 neither and 1 loss, `splice` (all categorical) 0 wins and 4 losses; more wins than "supported" needs but more losses than it allows; the tuned bar moved five calls; never pooled with E197 (refuted) or E198 (supported at its threshold); no default change, no ADR |
| E201 | Does ADR 0031's deployable hybrid with TabPFN hold on the twelve OpenML tables nothing was developed on? | 2026-12-01 to 2026-12-02 | mixed | on the twelve OpenML tables of E197's draw (48 variants, 144 runs of H with TabPFN and missForest refit offline) `table_tabpfn` is worse than H on none and worse than TabPFN on 3 (`tic-tac-toe_20nan`, `cmc_80nan`, `splice_20nan`), one more than "supported" allows and under the 6 "refuted" needs; against H better on 42, against TabPFN better on 15, equivalent on 14, none on 16. No call; decision 6 neither confirmed nor scoped down. Never pooled with E197, E198 or E200 |
| E202 | Does TRIDENT still lead MLP and SAINT at 40–80nan when classification is scored by PR AUC instead of macro-F1? | 2026-12-04 – 2026-12-05 | holds | TRIDENT higher than MLP and SAINT by PR AUC at 40, 60 and 80nan (6/6) |
| E203 | Does E147's downstream reading of TRIDENT's fill against the strong imputers change when the classifier is scored by PR AUC? | 2026-12-04 | leads by PR AUC in all three mechanisms (four imputers, each separately, no TabPFN) | MCAR higher than 4/4, MAR 4/4, MNAR 3/4 (no verdict against missForest, which is ahead by macro-F1); no pair reverses between PR AUC and macro-F1; no default or ADR change |
| E204 | Does TabPFN v2's classification lead over TRIDENT hold when scored by PR AUC, on E202's folds? | 2026-12-05 | holds | TabPFN higher than E98-tuned TRIDENT by PR AUC at 40, 60 and 80nan (+0.022 to +0.028), 8 tables |
| E205 | By downstream PR AUC, is TRIDENT's fill ahead of TabPFN's, the strong imputer E203 left out? | 2026-12-05 | TRIDENT lower under MCAR and MAR, no verdict under MNAR | TabPFN's fill ahead by downstream PR AUC under MCAR (−0.008) and MAR (−0.007); E203's lead covers its four imputers only |
| E206 | Does the by-table split of E186 and E187 (fill or leave the gaps for a forest) hold by PR AUC? | 2026-12-05 | holds | By PR AUC the fill-or-leave split by table repeats (14/14 and 13/14 of E186's calls, none opposite); pooled K − missing no verdict on either seed set |
| E207 | Under MNAR, by downstream PR AUC, is TRIDENT's fill ahead of TabPFN's on fresh seeds? | 2026-12-05 | no verdict | TRIDENT A − TabPFN −0.0027 [−0.0079, +0.0024] on fresh seeds, E205 +0.0044 on its own; MNAR stays unsettled, not pooled |
| E208 | By downstream PR AUC, does the deployable hybrid close the gap to TabPFN's fill that E205 found? | 2026-12-06 | done, three calls | MCAR narrowed, not closed (−0.0027, partly folds where the rule took TabPFN); MAR the gap stays (−0.0032; differs from MCAR by a hair); MNAR closed within the 0.005 margin (+0.0018); MAR/MNAR outside ADR 0031 decision 6 |
| E209 | Where on categorical columns does the default decoder lose, on kr-vs-kp and credit-g (by class, cardinality, determinedness)? | 2026-12-06 | done, descriptive | the decoder leans to the training mode as much as TabPFN; behind it on rare `kr-vs-kp` cells at 40 and 80nan (60nan no direction) and on majority `credit-g` cells at 20–60nan; no lever (corrected 2026-12-06 18:09) |
| E210 | On the wide development table gas-drift, where does the imputation default stand against TabPFN v2? | 2026-12-06 – 2026-12-07 | decoder ahead | better than TabPFN v2 by induced impute_score at 20–80nan (4/4, −0.040 to −0.053, every seed); decoder worse by mae_num_z at 20–60nan (beside); one development table, MCAR |
| E211 | Do E201's losses of the deployable hybrid to TabPFN on categorical tables repeat on fresh seeds? | 2026-12-07 – 2026-12-08 | repeats | `table_tabpfn` worse than TabPFN on 4 of 12 confirmation variants (tic-tac-toe, splice, cmc; only splice_20nan of E201's three), worse than H on none; kr-vs-kp beside 0 worse; ADR 0031 decision 6 untouched |
| E212 | Does a Huber numerical loss close the decoder's absolute-error gap to missForest on gas-drift? | 2026-12-08 – 2026-12-09 | supported | HU better by mae_num_z at 20/40/60nan (−0.009 to −0.013), impute_score no call at any level (cost not excluded at 20/40nan); still behind missForest at 20/40nan, ahead at 60nan |
| E213 | Where does the deployable hybrid lose to TabPFN: the validation pick, the rule's objective, or neither? | 2026-12-08 | done, descriptive | losses sit where TabPFN is already the best choice on test (headroom −0.0014/−0.0011/−0.0002 against −0.0288/−0.0084/−0.0045 elsewhere); on categorical tables the cost is the categorical pick; the rule's objective is not at fault (b − c 0); noise and bias not separated |
| E214 | Does the Huber loss's absolute-error gain on gas-drift hold on nomao, the confirmation wide table, at H? | 2026-12-10 – 2026-12-11 | refuted / supported | HU worse than SQ by mae_num_z and impute_score at 20 and 40nan at H (primary refuted); SQ at H better than the bar on 2 of 2 (second call supported) |
| E215 | Does the Huber loss's absolute-error gain on gas-drift hold on H, the deployable readout? | 2026-12-09 – 2026-12-10 | supported | HU better than SQ by mae_num_z on 3 of 3 at H, worse by impute_score on none (better at 60nan); a second readout of E212's trainings |
| E216 | Does the default decoder at H beat the bar, tuned or not, on the twelve new OpenML tables? | 2026-12-09 – 2026-12-10 | done | tables of E197 refuted (1/3/8), of E198 supported (7/4/1), of E200 mixed (13/4/7), against the bar and the tuned bar |
| E217 | Does the default's standing on biodeg against the bar, tuned or not, hold on H, the deployable readout? | 2026-12-09 – 2026-12-10 | supported / mixed | E195's rule at H supported (better than the bar 4 of 4); E199's rule at H mixed (wins 20 to 60nan, loses to the tuned bar at 80nan); a second readout of E195's trainings |
| E218 | Does the bigger encoder's gain off MCAR on pendigits and letter hold on H, the deployable readout? | 2026-12-09 – 2026-12-10 | holds | BIG better than SMALL at H on 12 of 12: block A (40 and 60nan) and block B (20nan) hold under MAR and MNAR; a second readout of E119's and E121's trainings |
| E219 | Does the H estimator of step 0a hold on tables its pool never saw? | 2026-12-10 | not refuted | all four lines not refuted (new tables 42/48 and 32/36, gas-drift 13/13 and 9/9), for the record: E220's width failed, so no estimated column; the 52 cells are measured H |
| E220 | Can the default decoder's H be predicted from the K and KC of the same run, with the table left out? | 2026-12-10 | done | H from K and H from KC not refuted (coverage 87 to 94%, every lower bound under 0.90); band half-width 2.0 to 2.9 times the 1% limit at every level: no estimated column |
| E221 | Does the default decoder at H beat the bar, tuned or not, on the twelve new OpenML tables, on the K studies' own seeds? | 2026-12-10 | refuted / supported / mixed | tables of E197 refuted (1/3/8), of E198 supported (7/4/1), of E200 mixed (11/6/7), against the bar and the tuned bar at H; the same words as E216's and the K studies' |
| E222 | Does the default decoder at H keep E190's standing on gas-drift against the bar and E210's against TabPFN v2, on E190's seeds? | 2026-12-10 – 2026-12-11 | supported / decoder ahead | H better than the bar on 4 of 4 (−0.024 to −0.185) and than TabPFN v2 on 4 of 4 (−0.041 to −0.049); a second readout of E190's and E210's trainings |
| E223 | Does E184's sliced Wasserstein loss term lower the output's sliced score at H, the deployable readout? | 2026-12-11 – 2026-12-11 | refuted / mixed | LH − CTRL sw_score at H: E184's 18 better on 1, worse on 1 (refuted); E185's 8 better on 4, worse on 3 (mixed); stays off at H |
| E224 | At H, is MAR's effect on the fill's standing lower on kr-vs-kp's first gap draw than on its later draws? | 2026-12-11 – 2026-12-12 | confirmed (fragile) | C at H −0.0133 [−0.0206, −0.0059], every seed negative, corrected interval includes 0; E196 at K/KC not settled beside |
| E225 | At H, is the 10,000-row decoder's loss on mimic-wide still rows, not steps? | 2026-12-11 – 2026-12-12 | refuted (rows) | at H too the capped arm's loss is rows: at the full table's steps the 10,000-row decoder is slightly worse (S − C +0.004 natural, +0.002 tmatch, +0.002 mcar), so further from the full one (S − F +0.020, +0.013, +0.016); E180's reading holds at H |
| E226 | Do H's and TabPFN v2's fills hold on a distributional score that sees the rows (E182's sliced Wasserstein)? | 2026-12-12 – 2026-12-12 | mixed / supported | sw_score at H: against the best strong baseline 12/5/9 (mixed); against TabPFN v2 14/7/5 (supported); TabPFN ahead on impute_score 8/7/11 |
| E227 | Does H's fill help a downstream forest more than leaving the gaps, and does E186's split by table hold at H? | 2026-12-12 | call 1 no difference, call 2 holds | forest on each table's own rows: F1(H) − F1(missing) −0.0016 [−0.0063, +0.0031] pooled; E186's by-table split holds at H (12 of 14 repeat, none opposite); a second readout of E186's trainings |
| E228 | Is the occlusion map faithful on H, the deployable model? E78's and E88's designs at H | 2026-12-12 – 2026-12-14 | supported (both blocks) | on medusa1: faithful on 8 of 9 at 40nan with the synthetic blocks recovered (AUROC 0.968), 11 of 12 at 60nan MNAR/MAR; kc2_40nan inconclusive at H (faithful at K) |
| E229 | Do the large-table defaults hold at H under MCAR? E104's, E116's and E109's trainings read again at H | 2026-12-12 – | in progress | |
| E230 | Is H's fill ahead of the four strong imputers by downstream PR AUC, as E203 found for K? E203's comparison on E208's H fills | 2026-12-14 | leads in all three mechanisms | H − imputer by PR AUC: MCAR 4 of 4 higher, MAR 4 of 4, MNAR 3 of 4 (no verdict against missForest), as E203 at K; no reversal on macro-F1 |
| E231 | Does ADR 0018's bigger encoder at 20nan under MCAR hold at H (fresh seeds, on P600)? | 2026-12-14 | holds | BIG − SMALL at H −5.14% (pendigits_20nan) and −6.34% (letter_20nan), better on both, every seed; K beside −5.07/−6.30% |
| E232 | Does H keep K's standing against missForest on E44's confirmation set? | 2026-12-14 | some calls differ | H − missForest better 10, no difference 3, worse 2 of 15 (K 12/1/2); vehicle_40nan and kc2_80nan better → none; the 80nan losses on vehicle and biodeg widen |
| E233 | Does the occlusion map hold on H at 20nan and 80nan? E85's design read at H | 2026-12-14 – 2026-12-15 | 20nan supported, 80nan refuted | on H as on K: faithful on 9 of 9 at 20nan (gate AUROC 0.991), 4 of 9 at 80nan with biodeg/kc2/spambase/credit-g not faithful (gate 0.840); kc2_20nan moves from inconclusive (K) to faithful |
| E234 | Does the occlusion map hold on H at 60nan MCAR? E79's design read at H | 2026-12-15 | supported | on H faithful on 8 of 9 at 60nan MCAR (kc2 inconclusive, credit-g now faithful), gate AUROC 0.916; with E228 and E233 the map holds on H at 20 to 60nan MCAR |
| E235 | Does a decoder that can tell a real gap from its own masks read the gap pattern under MNAR, on H? E81's design read at H | 2026-12-15 | A supported, B stands | on H S rises with the tilt (+0.111 at slope 2.0, K had collapsed to +0.005) and not under MCAR; null worse than mask on 7 of 7 MNAR variants: ADR 0014 stands under MNAR on H |
| E236 | Does TRIDENT v2 beat v1, the baselines and TabPFN v2 on held-out tables and seeds? | 2026-12-17 – 2026-12-19 | mixed | v2 vs v1 mixed on Block 1 (p 0.569, 9/34/5), Block 2 mixed, Block 3 refuted, MIMIC-IV tie; ahead of bar, missForest, ReMasker; TabPFN v2 no call; same training cost; led to ADR 0039 (B2 reference) |
| E237 | Does B2 (v2 without pre-training, 750 decode epochs) beat v1 and v2 on E236's Blocks 1 and 3? Follow-up of E236's Block 2 ablation | 2026-12-18 – 2026-12-19 | mixed | B2 ties v1 and v2 (Block 1 Holm p 0.939 each, Block 3 1/7/0 and 3/5/0) at the lowest cost and best dist_score; ahead of bar, missForest, ReMasker; TabPFN v2 no call (+2.5%, 3/20/25) |
| E238 | Do MaCoDE, ReMasker and not-MIWAE, refit on E236's folds, change where B2 stands, and how do the fills read downstream (classification and clustering)? | 2026-12-19 – 2026-12-20 | done (B2 ahead of MaCoDE, ReMasker, not-MIWAE) | B2 ahead of MaCoDE (Block 1 p 0.000977, 39/9/0; Blocks 2–3 15/0/1, 8/0/0), ReMasker (16/0/0, 8/0/0) and not-MIWAE (2/1/1, worse on vehicle); MaCoDE's dist_score better on 21/48 Block 1 variants (+8.9%) and 5/16 in Block 2 (3/8/5), ReMasker's at Block 2 80nan (+25.1%); downstream (descriptive) B2's fill reads better than the classics (one missForest median −0.0029), MaCoDE and ReMasker but not TabPFN v2 (ahead on PR-AUC in Block 1 and Block 2 80nan), far from truth; descriptive; ADR 0039 stands |
| E239 | Which of B2's components earns its place on Block 2, one changed at a time (row mask, PLE, GELU, no pre-training)? | 2026-12-22 | done | None on its own: four mixed calls (row mask 5/7/4, better at 80nan and worse at 20–40nan; PLE 4/12/0; GELU 0/16/0; no pre-training 1/15/0 at 41% less training time) |
| E240 | Where does B2 stand on the wide table gas-drift against the live baselines, TabPFN v2, MaCoDE and ReMasker? | 2026-12-22 | done | B2 ahead of all on impute_score (TabPFN v2 4/0/0, −17.7%; MaCoDE 4/0/0; ReMasker 3/1/0; missForest 2/2/0); MAE worse than TabPFN v2 at 20–60nan |
| E241 | Does B2 at H beat the simple baselines once they are tuned on validation, on Blocks 1 and 3 (S3 / X29)? | 2026-12-22 | done | Block 1 mixed (21/18/9 of 48 against the oracle tuned bar, 21/20/7 against the deployable one; Wilcoxon p 0.077 and 0.042); Block 3 supported (6/2/0) |
| E242 | Where does B2 stand against HyperImpute (transductive, package defaults) on Blocks 1–3 (X34)? | 2026-12-23 | done | No call on Block 1 (p 0.052, 21/20/7); supported on Block 2 (8/8/0) and Block 3 (5/2/1); HyperImpute ahead on dist_score and sw_score by count |
| E243 | Does B2 beat the best strong classic, chosen per run on the score read, on dist_score and sw_score (X28)? | 2026-12-23 | done | No call on either score on Block 1 (dist_score +21.7%, Holm p 0.185; sw_score +10.3%, p 0.47); B2 is worse than the oracle-picked classic more often than better there |
| E244 | Does B2's signed bias move least when large values go missing (X26 / S1)? | 2026-12-23 | supported | B2's bias moves least on 4 of 4 tables, separated on 2 (pendigits, letter) |
| E245 | Are B2's fills less shrunk than TabPFN v2's, and does the mean of the two beat both (X27 / S2)? | 2026-12-23 | supported | B2's fills are less shrunk than TabPFN v2's (Block 1 p 0.0039; Blocks 2 and 3 supported); the mixture gets no call (9 of 40) |
| E246 | What do the relative cost of MNAR (J), the MAR files' check (K) and the 2/7 interval (D17) show? | 2026-12-23 | done | At 2/7, 93 of 8,096 distinct verdicts and 2 of 35 block calls change (both E237 Block 3, mixed to supported); MNAR's relative cost for B2 is −8.3 to +16.6% |
| E247 | How do B2 and TabPFN v2 fare on MIMIC gap patterns when they are permuted or scattered (S11, B-15)? | 2026-12-23 | done | Descriptive: on mimic-cardio and mimic-wide, gaps in blocks cost TabPFN v2 more than B2 (+0.129 and +0.244 against +0.053 and +0.193); the row dependence costs B2 nothing measurable |
| E248 | What does keeping B2's epoch by sw_score on masked observed cells change (X35)? | 2026-12-23 | supported | Keeping B2's epoch by sw_score on masked observed cells is better in sw_score on 12 of 24 variants and worse on none (median −15.1%), at the threshold; impute_score +0.3%, 1/20/3 |
| E249 | Is B2's standing under MAR due to the mechanism or to which columns lose cells (X30 / S5)? | 2026-12-23 | no cost detected (low power) | MAR against its uniform control costs B2 no detected ground to the strongest opponent (worse / none / better 0 / 3 / 1 of 4 tables); against `bar` mixed (1 / 3 / 0, on `letter`) |
| E250 | Where does B2 stand under MNAR at 80nan (X32)? | 2026-12-23 | done | Under MNAR at 80nan, B2 supported against TabPFN v2 (2/2/0, −1.2%) and `strong_live` (2/2/0, −4.8%), mixed against `bar` (1/2/1); every method is near the mean/mode fill |
| E251 | Does B2's bias under MNAR move least on five more pairs, and how does it follow the slope (X31 / S4)? | 2026-12-23 | mixed | B2 shifts least on 4 of 5 new pairs but is separated on none; 2/3/0 against bar |
| E252 | What do classifiers and KMeans lose on each method's fills under MAR, MIMIC patterns and MCAR 20/40nan (X36)? | 2026-12-23 | done | Descriptive: B2 is level with or ahead of the classics, ReMasker and MaCoDE on most variants; level with TabPFN v2 at 20/40nan and behind it on MAR |
| E253 | Does B2 beat GAIN on Blocks 1–3 (S2 of the four-baseline protocol)? | 2026-12-23 | supported | B2 ahead of GAIN on Block 1 (Holm p 0.00098, 44/4/0) and supported on Blocks 2 (16/0/0) and 3 (8/0/0); HyperImpute's Block 1 stays without a call |
| E254 | How sensitive is B2 to depth, width, mask rate and epochs? | 2026-12-23 | done | B2's settings hold: of 32 comparisons on impute_score 1 favours a change, 7 go against; 4 layers lead on the distributional scores of the two large tables (descriptive) |
| E255 | What does B2 lose when trained on 10,000 rows of mimic-wide, as TabPFN v2 is (B-22)? | 2026-12-23 | done | Descriptive: on 10,000 rows B2 loses 1.5–3.9% of impute_score and stays ahead of plain TabPFN v2 (−9.3%, −4.2%); against PM it splits (+0.5%, −1.3%) |
| E256 | Where does not-MIWAE stand on seven more MNAR variants? | 2026-12-23 | done | Descriptive: B2 ahead of not-MIWAE in `impute_score` on all 7 MNAR variants (median −7.6%), 5/2/0 in MAE and 6/1/0 in `dist_score`; less biased at every slope on biodeg |
| E257 | Does the sw_score selector move B2 on MAR and MNAR (X35, Block 3)? | 2026-12-23 | done | Descriptive: keeping the epoch by sw_score barely moves B2 on Block 3 (sw_score −1.6%, 1/7/0; dist_score −2.3%, 1/7/0; impute_score +0.1%, 0/7/1) |
| E258 | What do classifiers and KMeans lose on HyperImpute's and GAIN's fills? | 2026-12-23 | done | Descriptive: downstream, B2's fills read better than GAIN's in every group's median (worse on at most 1 variant); against HyperImpute mostly level, better on more variants than worse |
| E259 | Where does B2 beat TabPFN v2 on Block 1, does validation flag its bad variants, and how is it given the class (S32, S34, B-17)? | 2026-12-23 | done | B2's three wins over TabPFN v2 on Block 1 are all texture (40, 60, 80nan); the score on masked cells ranks all 8 variants above 1.0 on top (AUC 1.00); 9 / 4 / 3 of 16 against the class-conditional fill |
| E260 | Where does HyperImpute stand on MIMIC's transplanted patterns? | 2026-12-23 | done | Descriptive: B2 better than HyperImpute in impute_score on the 3 MIMIC transplants (−15 to −24%); on mimic-wide its sw_score is worse (+11.9%) |
| E261 | Does B2 hold under deterministic censoring of large tables, and does it lean less to the observed side? | 2026-12-23 | P1 supported; P2 refuted; P3 supported | Under deterministic censoring B2 falls behind bar (0/2/6 of 8) and TabPFN v2 (0/1/7) on impute_score; not-MIWAE adds less bias than MIWAE on 6 of 6 |
| E262 | Does B2's standing hold on eight tables no run had read (X37)? | 2026-12-24 | supported | Ahead of `bar` under MCAR (−2.7%, p 0.0234, 19/12/1 of 32); no call on missForest, `strong_live` or TabPFN v2; under MAR behind TabPFN v2 by the tally rule (1/4/3) |
| E263 | Does B2's standing hold under MAR on Block 1's 12 tables, and does MAR cost it ground? | 2026-12-24 | done | No MAR cost detected; ahead of MaCoDE, ReMasker and GAIN at both rates and of `bar` at 60nan (Holm p 0.0488); behind TabPFN v2 at 20nan (+3.3%) |
| E264 | Where does B2 stand under two MNAR mechanisms on Block 1's 8 numerical tables? | 2026-12-24 | done | Self-masking: ahead of `bar` (−5.9%, Holm p 0.0469), no call on TabPFN v2; censoring: no call on either, LOD (told the side) ahead on 7 of 8 tables |
| E265 | Is B2's fill as useful downstream under MAR and MNAR on Block 1's tables? | 2026-12-24 | done | Descriptive: mostly level with TabPFN v2, HGB and HyperImpute under MAR and self-masking; under censoring B2 falls far from the truth (−0.52 macro-F1) and not-MIWAE's fills serve better |
| E266 | Does B2's standing against MaCoDE, HyperImpute, GAIN and ReMasker hold on X37's eight tables? | 2026-12-24 | done | MCAR: B2 ahead of MaCoDE (-10.9%), HyperImpute (-10.5%) and GAIN (-31.9%), Holm p 0.023 each; ReMasker mixed (9 / 5 / 2). MAR and `probit`: supported against all four. MaCoDE and HyperImpute ahead by count on the distribution scores under MCAR |
| E267 | Can an imputer be chosen by hiding observed cells, under each mechanism (X44)? | 2026-12-24 | done | Descriptive: yes under MCAR from 40nan and under both MNAR (regret 0.4–1.3%), not under MAR (3.7–3.9%); never worse than always-B2; always TabPFN v2 has the lowest regret under MCAR and MAR |
| E268 | What do the fills cost classifiers trained on imputed rows, not on complete ones (X45)? | 2026-12-24 | done | Descriptive: B2 stays level with or ahead of every imputer but TabPFN v2 outside censoring; no clear gain over no imputation for boosted trees (−0.069 F1 under censoring); E265's loss under censoring was mostly the complete-row training |
| E269 | What do the distribution scores say of a shuffled truth under MAR and MNAR (X42)? | 2026-12-24 | done | Descriptive: `dist_score` is blind to rows (control 0.000); `sw_score` sees them on 71 of 72 variants, but ranks the shuffle ahead of B2 on 6 of 12 tables under MAR as under MCAR, and on 8 of 8 under censoring |
| E270 | Is TabPFN v3.5 a better imputer than v2, and where does B2 stand against it? | 2026-12-24 to 2026-12-25 | done | v3.5 ahead of v2 (median -6.6% on Block 1, -3.3% on new tables) and B2 behind v3.5 (+8.4%, +4.6%), both general. Stage 4: the same on four large tables (B2 +20.7% under MCAR); on MIMIC's natural gaps B2 against v3.5 is mixed (1 / 1 / 1). `sw_score` under MCAR: level on the first two sets, B2 behind on the four large tables |
| E271 | With TabPFN v3.5 fixed, what does the way its predictions become fills change (our column-wise means against OTBench's sequential sampler)? | 2026-12-25 | done | OTBench's way is 40% behind on impute_score, nearly all from sampling; one draw at temperature 1 halves sw_score (exploration, one seed) |
| E272 | Do the conclusions drawn against TabPFN v2 in E240, E247, E249 to E251, E261 and E263 stand with v3.5 in its place? | 2026-12-25 | done | Cost of MAR and censoring stand; `gas-drift`, MIMIC, self-masking at 80nan and the bias ranks change: B2's leads over v2 are lost to v3.5, but for `mimic-wide_natural` with a plain context |
| E273 | Would the calls involving TabPFN v3.5 differ had its predictions become fills OTBench's way? | 2026-12-25 | done | OTBench's way is 22% behind ours on `impute_score` on both sets (general), no call on `sw_score`; B2, behind v3.5 used our way, is not separated from v3.5 used OTBench's way |
| E274 | Does B2 with 4 encoder layers keep, on tables it was not picked on, the lead on `sw_score` that E254 saw? | 2026-12-25 | in progress | |
| E275 | Is a draw from TabPFN v3.5 a better fill than its mean, by `sw_score` and by the classifiers trained on it, and where does B2 stand against it? | 2026-12-25 | done | The draw beats the mean on `sw_score` by 38% and 50% and leaves B2 behind on both sets (general), but costs 0.025 of PR-AUC downstream and 40 to 45% of `impute_score` |
| E276 | Would another draw of the gaps change the order between B2, TabPFN v3.5, HGB and missForest? | 2026-12-25 | in progress | |
| E277 | Does the order by distribution belong to the method, or to filling with a mean? | 2026-12-25 | in progress | |
| E278 | What do the gaps cost against the choice of imputer when classifiers train on imputed rows, at 40 and 80nan and on MIMIC? | 2026-12-25 | in progress | |
| E279 | How large is TabPFN v3.5's signed bias under MNAR, on the article's eight tables? | 2026-12-25 | done | Self-masking: smallest mean bias of 17 methods (+0.223; B2 +0.269), below the truth on 8 of 8. Censoring: +1.259, beside v2 (+1.254) and B2 (+1.275), far behind not-MIWAE (+0.657) |

## Entries

### E01 · `[MASK]` vs `[NULL]` token path for induced cells (2026-09-10; re-checked 2026-09-11)

- **Status:** done; the original verdict was later found to rest on one dataset.
- **Hypothesis:** ADR 0004 decision 5 scores induced-missing cells by showing the model
  `[MASK]`. Decision 11 predicted that the `[NULL]` path would not transfer: the head is never
  trained at a null position.
- **Scenarios:** `--score_null_path` diagnostic on `credit-g_20nan`, `credit-g_60nan`,
  `kr-vs-kp_20nan`, `kr-vs-kp_60nan`, two folds each.
- **Measures and decision rule (pre-registered):** `impute_score`; decision 5 is overturned
  only if the null path beats `[MASK]` across a majority of folds on at least two datasets at
  both the 20% and 60% variants.
- **Results:** `[MASK]` won on all eight folds (credit-g_20nan 1.008, 1.004 vs 1.155, 1.180;
  credit-g_60nan 1.022, 1.121 vs 1.227, 1.422; kr-vs-kp_20nan 0.984, 0.969 vs 1.920, 1.533;
  kr-vs-kp_60nan 1.012, 0.980 vs 1.986, 1.640). **Re-check (critique D-1):** on credit-g,
  which interleaves column kinds, the null path scored the wrong cells: only 944 of 4000
  (23.6%) of the cells it scored are actually missing (verifier: 478 of 1976, 24.2%), because
  `_select` passes the mask in CSV column order and the decoder reads categoricals first.
  kr-vs-kp is all-categorical, so its rows are aligned.
- **Conclusion:** ADR 0004: "the criterion is not met and decision 5 stands". The critique
  (CONFIRMED, high, by three verifiers): the credit-g numbers "are not biased, they are
  meaningless", so the gate's "at least two datasets" rests on kr-vs-kp alone. Proposed:
  build the selection in the embedder's column order and re-measure or strike the credit-g
  rows. Fixed 2026-09-30 (`918bcd6`) and re-measured on the same four variants (two folds,
  seed 42, defaults, cosine): `[MASK]` wins on all 8 folds again (credit-g_20nan 0.924, 0.902
  against 0.985, 1.023), so decision 5 stands on valid credit-g rows (ADR 0004 decision 11).
- **Sources:** `docs/adr/0004-imputation-decoder-task.md` decision 11 (verdict `74229fd`);
  `docs/reviews/imputation-critique/CONSOLIDATED.md` D-1; `04-ground-truth-protocol`,
  `05-embedder-tokens`, `09-test-adequacy` (`.md` and `.verdict.md`), F-04-1, F-05-1, F-09-1.

### E02 · Reduced Optuna search: six studies under cosine (2026-09-11)

- **Status:** done.
- **Hypothesis:** a knob earns a search dimension only if it governs the decode stage or the
  corruption the decoder learns from (ADR 0005 decision 2); fANOVA importances check that
  reduction (decision 6); a full-profile pilot returns "if the reduced studies' importances
  look flat".
- **Scenarios:** credit-g, kr-vs-kp, spambase at `_20nan` and `_40nan`, one study each.
  `--search_space reduced`: `PROB_MASCARA` 0.2..0.6, `LR_DECODE` 1e-4..1e-2 (log),
  `WEIGHT_DECAY_DECODE` 1e-5..1e-2 (log), `DROPOUT` 0.1..0.5, `LAMBDA_NUM` 0.1..10 (log, credit-g
  only); architecture, `BATCH` 256, `EPOCHS_PRE` 300, `LR_PRE` 0.00034, `EPOCHS_DECODE` 150 held.
  40 trials, cosine, seed 42, TPE seeded with the run seed, predefined single split, no pruner,
  `--promote_best`. Launcher `imputation_studies.ps1`.
- **Measures:** `validation/impute/masked/impute_score` (not comparable with any `test/`
  number); `optuna/importance/<knob>`; wall clock against the ADR estimate. No rule set.
- **Results:** 40 of 40 trials everywhere; 20.5 h in total (estimate ~19 h).

  | pair | best objective (trial) | winner `LR_DECODE` | leading importances |
  |---|---|---|---|
  | credit-g_20nan | 0.7763 (30) | 2.54e-3 | LR_DECODE 0.49, LAMBDA_NUM 0.33 |
  | credit-g_40nan | 0.8051 (2) | 8.71e-3 | LR_DECODE 0.52, WD 0.22 |
  | kr-vs-kp_20nan | 0.6703 (17) | 1.74e-3 | LR_DECODE 0.39, WD 0.30 |
  | kr-vs-kp_40nan | 0.6480 (32) | 1.70e-3 | LR_DECODE 0.49, DROPOUT 0.22 |
  | spambase_20nan | 0.8993 (16) | 1.33e-3 | DROPOUT 0.53, WD 0.25 |
  | spambase_40nan | 0.8996 (28) | 1.08e-3 | LR_DECODE 0.80, DROPOUT 0.10 |

- **Conclusion:** the decode learning rate leads in five of six (0.39–0.80); the worst trials
  sit at its low end, the objective is flat from ~1e-3 to 1e-2, winners 2–9x above the default;
  the mask rate barely matters; `LAMBDA_NUM` points both ways. Promoted files committed.
  Qualified later by the plateau replication (addendum C-1) and by addendum § 2: both
  kr-vs-kp winners were picked by a tie-break.
- **Sources:** `docs/tickets/imputation-optuna-reduced/issues/05-launcher-and-studies.md`
  § Comments; ADR 0005 decisions 2, 4, 6. Commits `d039c47` (launcher), `fcaadfb` (promoted
  files). Tags `is_optuna=true`, `search_space=reduced`, `lr_scheduler=cosine`.

### E03 · Promoted configuration vs defaults, cosine, seed 42 (2026-09-11 – 2026-09-12)

- **Status:** done.
- **Hypothesis:** each study's promoted configuration beats the defaults on the induced
  benchmark ("proving the tuning helped", ADR 0005 decision 6).
- **Scenarios:** six pairs, two arms: promoted file in place vs moved aside (defaults); both
  `--task imputation --cv_folds 5 --lr_scheduler cosine --seed 42`
  (`imputation_studies.ps1 -Compare`), the configuration the only difference.
- **Measures:** `cv/test/impute/induced/impute_score/mean` with its 95% interval (masked as
  companion); per pair, whether the promoted interval excludes the default mean. No adoption
  threshold stated.
- **Results:**

  | pair | promoted, induced | defaults, induced | masked, promoted / defaults |
  |---|---|---|---|
  | credit-g_20nan | 0.913 [0.868, 0.958] | 0.895 [0.868, 0.921] | 0.926 / 0.896 |
  | credit-g_40nan | 0.968 [0.940, 0.995] | 0.962 [0.941, 0.983] | 0.965 / 0.974 |
  | kr-vs-kp_20nan | 0.603 [0.559, 0.646] | 0.615 [0.584, 0.646] | 0.660 / 0.673 |
  | kr-vs-kp_40nan | 0.778 [0.734, 0.822] | 0.756 [0.721, 0.791] | 0.802 / 0.775 |
  | spambase_20nan | 0.886 [0.859, 0.913] | 0.887 [0.859, 0.914] | 0.879 / 0.882 |
  | spambase_40nan | 0.930 [0.909, 0.952] | 0.927 [0.897, 0.957] | 0.931 / 0.921 |

  No promoted interval excludes the default mean. kr-vs-kp_40nan first crashed in fold 4
  (`KeyError: 't'`, fixed in `1cb0864`, both runs repeated; two `FAILED` parents remain).
- **Conclusion:** "The reduced search did not beat the defaults on the induced benchmark":
  worse on four pairs, better by at most 0.012 on two. Reasons given: the default 1e-3 already
  sat in the flat region; on credit-g the validation objective chose configurations that
  generalise worse, "which is what a thousand-row validation split affords". One seed. Whether
  runs keep reading the promoted files "is a separate decision" (see the multi-seed entry
  below). Addendum § 3 re-derived the table unchanged and notes that two overlapping
  single-arm intervals are not a test of a difference (F-08-4).
- **Sources:** ADR 0005 § Status › Outcome;
  `docs/tickets/imputation-optuna-reduced/issues/06-comparison-and-docs.md` § Comments;
  addendum § 3. Commits `1cb0864`, `4cec3bd`, `ecec5e2`. `params.config_source` tells the
  arms apart.
### E04 · Does the pre-training loss drop mean learning? (critique probe, 2026-09-11)

- **Status:** done (critique measurement, not pre-registered).
- **Hypothesis:** the 95–99.7% pre-training loss drop in the store is the encoder's output norm
  shrinking onto its target, not learning to predict hidden cells: the loss is an
  un-normalised MSE against a target that trainable parameters produce, with no predictor
  head, EMA target or variance term.
- **Scenarios:** `credit-g_20nan`, full 300-epoch `train_pretrainer` at defaults on CPU, scored
  on the hidden cells of one fixed validation mask: (a) the critic's probe; (b) the same at
  `BATCH=64` (3300 steps instead of 900); (c) the verifier's independent probe (fold 0 of
  2, `cosine_legacy`, 623 cells).
- **Measures:** NMSE = model error / error of a per-column mean target embedding (1.0 = parity
  with a constant per column); centred cosine; output and target norms.
- **Results:** (a) loss −98.5%, NMSE 187.61 → 4.21, centred cosine −0.0109 → 0.0001, output
  norm 14.530 → 3.204 against target 2.622. (b) NMSE 1.51. (c) loss −97.4%, NMSE 242.7 → 7.70,
  centred cosine +0.0068 (1.9 SE); the trained model beats the zero vector by only 19%.
- **Conclusion:** F-13-1, verdict SOUND, severity cut from critical to high: the encoder learns
  the column-constant part of the target, not the part that identifies the value; the loss
  cannot show learning. Not shown: that the objective cannot work (the `BATCH=64` run moves
  the right way). One dataset, one fold. The verifier found the embedder also shrinks its own
  discriminative variance, which a value-space anchor would stop and normalising the loss would
  not. With the next entry, it led to the pre-training ablation.
- **Sources:** `docs/reviews/imputation-critique/13-pretraining-transfer.md` and `.verdict.md`
  F-13-1, F-13-3; `CONSOLIDATED.md` § 3.6. Probe scripts lived outside the repo.

### E05 · Pre-training epochs 300 vs 2 (critique ablation, 2026-09-11)

- **Status:** done (critique measurement, not pre-registered; not re-run by the verifier).
- **Hypothesis:** if pre-training teaches nothing about values (F-13-1), cutting `EPOCHS_PRE`
  from 300 to 2 at a fixed decode budget leaves the induced score inside noise. ADR 0004/0005
  held 300 epochs as "shared and protected" with no measurement behind it.
- **Scenarios:** `EPOCHS_PRE` 300 vs 2, `EPOCHS_DECODE` 150, defaults otherwise;
  `credit-g_20nan`, `cv_folds=2`, cosine, seeds 42 and 43, CPU, MLflow off. Confound: the arms
  consume the RNG streams differently, so the decode masks differ between arms.
- **Measures:** `impute/induced/impute_score`; no rule stated; the arm gap is read against the
  fold and seed spread.
- **Results:** induced 0.9218 / 0.9095 (seed 42, 300 / 2) and 0.9173 / 0.9311 (seed 43); arm
  means 0.9196 vs 0.9203, the sign flipping between seeds. Masked: 300 epochs ahead on both
  seeds (by 0.0096 and 0.0183). Noise: folds of one run differ by 0.042 and 0.047. Time 305.8 /
  71.4 s and 149.7 / 80.8 s; pre-training takes a median 0.514 of stage time over 185 trials.
- **Conclusion:** F-13-2, verdict SOUND, high: no detectable benefit from 298 of 300 epochs on
  induced cells, "suggestive, not conclusive"; the design cannot separate "no benefit" from
  "a benefit smaller than this design can see". The masked-only gap fits pre-training
  teaching familiarity with `[MASK]` rather than values. Counterweight: a confounded
  classification contrast on `vehicle_00nan` points the other way. Led to the pre-registered
  ablation (`7af595b`).
- **Sources:** `13-pretraining-transfer.md` and `.verdict.md` F-13-2, F-13-4;
  `CONSOLIDATED.md` § 3.6.

### E06 · Decode checkpoint criterion vs ranking metric (critique probe, 2026-09-11)

- **Status:** done (one fold, not replicated).
- **Hypothesis:** the decode stage keeps the epoch with the lowest λ-weighted validation loss,
  but folds are ranked on `impute_score`, so the two pick different epochs and `LAMBDA_NUM`
  also decides which epoch survives.
- **Scenarios:** `credit-g_20nan`, fold 0 of 2, promoted configuration, 40 pre-training + 80
  decode epochs, both criteria scored every epoch.
- **Results:** loss picks epoch 32 (test 0.9604), validation `impute_score` picks epoch 50
  (test 0.9658); best achievable 0.9088 at epoch 38; rank correlation of the criteria 0.605.
- **Conclusion:** F-02-1, verdict SOUND, cut to low: structural, not a demonstrated loss (the
  criteria land 0.005 apart on test, well below epoch-to-epoch noise). Measure over folds and
  seeds before switching. Handoff item 6 (2026-09-29) still lists picking the checkpoint by
  validation `impute_score`.
- **Sources:** `02-decoder-model.md` and `.verdict.md` F-02-1; `CONSOLIDATED.md` § 3.4.

### E07 · Plateau halvings driven by pre-training's re-rolled validation mask (critique read, 2026-09-11)

- **Status:** done (read of logged runs).
- **Hypothesis:** pre-training re-rolls its validation mask every epoch and feeds that loss to
  `ReduceLROnPlateau` (factor 0.5, patience 10), so mask noise, not progress, halves the rate.
- **Scenarios:** `pretrain/learning_rate` and `pretrain/val_loss` per fold of the four
  imputation parents tagged `plateau`.
- **Results:** credit-g_20nan: no halvings. spambase_20nan: 11 halvings on one fold (3.40e-04 →
  1.66e-07, every 11 epochs from epoch 238), with `val_loss` still spanning 1.39x (CV ≈ 9%)
  while frozen; 7 halvings on another.
- **Conclusion:** CONFIRMED, medium (D-4): a `plateau` pre-training run is not the configured
  run on some datasets. Capped: `plateau` is not the default, and ADR 0005 refuses those runs
  as a baseline. Proposed: draw the validation mask once per fold, behind a flag. No fix
  recorded.
- **Sources:** `13-pretraining-transfer.md` and `.verdict.md` F-13-5; `CONSOLIDATED.md` D-4.
### E08 · Resolution and fidelity of the masked search objective (critique reads, 2026-09-11)

- **Status:** done (reads of the reduced studies; revised by the 2026-09-15 re-analysis below).
- **Hypothesis:** `validation/impute/masked/impute_score`, scored on the masked cells of a 10%
  validation split, is too coarse to separate configurations (F-07-1), may not track the
  induced headline (F-07-7, F-08-5), and reads optimistic because the same cells chose the
  checkpoint (F-07-2).
- **Scenarios:** the 2026-09-11 reduced cosine studies (four finished, spambase_20nan in
  flight), study databases and `mlflow.db` read-only; 180 trial runs.
- **Results:** scored validation cells 283, 179, 1511, 910, 3390 (credit-g_20/40, kr-vs-kp_20/40,
  spambase_20); both kr-vs-kp studies have only 20 distinct values in 40 trials, best == 2nd
  bit-for-bit, and the promoted files hold tie-break winners (trials 17 and 32); the tie cost
  on kr-vs-kp_40nan was 0.028 on induced test cells. Spearman of the objective vs test induced:
  +0.124, +0.568, +0.340, +0.372, +0.812; winners ranked 31/40, 21/40, 1/40, 33/40 on induced.
  Validation reads better than test masked by 0.012 to 0.064 on average (25/40 to 38/40
  trials).
- **Conclusion:** F-07-1 SOUND, critical ("if anything the finding understates itself";
  direction, not a proven loss); F-07-2 SOUND, high (suggestive; the test split stays clean);
  F-07-7 and F-08-5 corrected to medium and low. Proposed: score the induced population on
  the validation rows (1.5x–5x more cells), later offered as `--search_objective induced`
  (ADR 0008).
- **Sources:** `docs/reviews/imputation-critique/07-optuna-imputation.md` and `.verdict.md`
  F-07-1, F-07-2, F-07-7; `08-experimentation-design.verdict.md` F-08-5; `CONSOLIDATED.md`
  § 1, § 3.3; `AUDIT.md` change 1.

### E09 · Plateau replication of the six reduced studies (2026-09-12)

- **Status:** done (exploration outside ADR 0005's plan, at the user's request).
- **Hypothesis:** the question whether the cosine studies' learning-rate finding depends on
  the schedule.
- **Scenarios:** the same six studies (reduced, 40 trials, seed 42) under `plateau`,
  `imputation_studies.ps1 -Scheduler plateau -NoPromote`; the cosine winners stay promoted.
- **Measures:** objective against the cosine twin, winner `LR_DECODE`, fANOVA top knob. No rule.
- **Results:** objective cosine / plateau: credit-g_20nan 0.7763 / 0.7503; credit-g_40nan
  0.8051 / 0.7820; kr-vs-kp_20nan 0.6703 / 0.6374; kr-vs-kp_40nan 0.6480 / 0.5866;
  spambase_20nan 0.8993 / 0.8995; spambase_40nan 0.8996 / 0.8999. Plateau winners' `LR_DECODE`
  scatter from 3.24e-4 to 8.26e-3; the rate loses the top spot on three pairs.
- **Conclusion:** ticket 05: "the cosine finding does **not** replicate". Addendum § 5 C-1
  corrects it to half: Spearman(`LR_DECODE`, objective) is negative in 12 of 12 studies and
  `LR_DECODE` has the highest mean importance under both schedules (0.483 cosine, 0.421
  plateau), but it leads on only 3 of 6 plateau pairs. Safe statement: a rate finding from a
  single schedule must not be reported as a property of the task.
- **Sources:** ticket 05 § Comments (2026-09-12 22:52); ADR 0005 § Outcome "Replicated under
  another schedule"; addendum § 5 C-1. Commits `d69e344`, `6e1f763`, `a86610e`.

### E10 · Tuned vs defaults under plateau, and plateau vs cosine (2026-09-12 – 2026-09-13)

- **Status:** done.
- **Hypothesis:** the plateau studies' larger objective gains might carry over to the induced
  benchmark where the cosine ones did not; does tuning help under plateau, and does plateau
  beat cosine?
- **Scenarios:** twelve five-fold runs, ADR 0005's protocol with `--lr_scheduler plateau`,
  seed 42; the plateau winner staged into the task-keyed path per pair and the committed cosine
  files restored after (byte-identical at the end). Plateau vs cosine at the defaults reuses
  the cosine defaults runs.
- **Measures:** as in the cosine comparison; "separates" when the tuned interval excludes the
  default mean.
- **Results (induced; plateau tuned / plateau defaults / cosine defaults):** credit-g_20nan
  0.907 / 0.901 / 0.895; credit-g_40nan **0.928 [0.915, 0.942]** / 0.949 / 0.962;
  kr-vs-kp_20nan 0.619 / 0.612 / 0.615; kr-vs-kp_40nan 0.755 / 0.753 / 0.756; spambase_20nan
  0.890 / 0.883 / 0.887; spambase_40nan 0.924 / 0.930 / 0.927. Tuning better on two, worse on
  three, tied on one; only credit-g_40nan separates. At the defaults the schedules land within
  0.013 everywhere; no pair separates.
- **Conclusion:** under plateau tuning helps "no more than under cosine"; one separation in
  twelve "is about what chance alone produces" (a later replication confirmed it did not hold).
  Plateau beat cosine on the objective but not on the benchmark, so "the search objective
  (masked cells, validation split) is a poor proxy for the induced benchmark": evidence against
  ADR 0005 decision 3 itself. Recorded as fog, not actioned; ADR 0008 later made the objective
  selectable (default unchanged).
- **Sources:** ticket 05 § Comments (2026-09-13 03:19); ADR 0005 § Outcome; addendum § 3,
  § 4. Commit `20bd371`.

### E11 · Does the search objective rank trials? Twelve-study re-analysis (2026-09-15)

- **Status:** done (no new training).
- **Hypothesis:** tests the argument behind F-07-1, that the search "cannot resolve the
  configurations it is ranking", argued from one ρ = +0.124 and two tie-broken winners.
- **Scenarios:** the twelve stored studies (six pairs × cosine, plateau; 40 trials), read-only;
  Spearman ρ between each trial's objective and its `test/impute/induced/impute_score`, and the
  promoted winner's induced rank. Three adversarial verifiers.
- **Measures:** single-study 95% noise floor 0.314 at n = 40; Fisher-z mean ρ per schedule; mean
  winner rank against 20.5 by chance (SD of a six-rank mean 4.71).
- **Results:** mean ρ 0.442 (cosine), 0.524 (plateau); ten of twelve clear 0.314 (six of twelve
  after Bonferroni). Mean winner rank 17.3 and 15.2 (a bivariate-normal model predicts 10.2 and
  8.4). Among the twenty best-by-objective trials, ρ is −0.029 and +0.076. In 11 of 12 studies
  the winner is not the best trial on the induced metric.
- **Conclusion:** "The objective is not noise", but selection is "not distinguishable from
  chance selection": the correlation "lives entirely in the bad tail", "an effective filter and
  a useless ranker, and promotion uses it as a ranker". F-07-1 stands at critical with its
  argument replaced; do not pool across studies.
- **Sources:** `docs/reviews/imputation-critique/ADDENDUM-2026-09-15-optuna-results.md` § 2–4,
  § 7; `CONSOLIDATED.md` F-07-1. Commit `bc369be`.

### E12 · Seed noise floor of a five-fold imputation run (2026-09-17 – 2026-09-18)

- **Status:** done.
- **Hypothesis:** the effort had no measured noise floor; the arm differences being read (0.001
  to 0.022) are smaller than the interval half-widths, and same-seed repeats are bit-identical,
  so the missing measurement is a second seed at a fixed configuration (addendum N-1).
- **Scenarios:** the committed cosine promoted configuration, five folds, seeds 7, 13, 42, 99,
  420, on credit-g_20nan and credit-g_40nan (the seed changes the split and every mask).
- **Measures:** SD and range of the five induced means; the seed-42 tuned-vs-defaults gap in SDs
  against t(4) = 2.78.
- **Results:** seed 42 reproduces the stored values exactly (0.912797, 0.967689). credit-g_20nan
  SD 0.0066 (range 0.0159), gap 0.0181 = 2.8 SD, defaults better; credit-g_40nan SD 0.0138
  (range 0.0377), gap 0.0056 = 0.4 SD. A single run carries about ±0.018 to ±0.038 under t(4);
  every tuned-vs-default gap across the sixteen five-fold comparisons (0.0005 to 0.0283) lies
  inside it.
- **Conclusion:** on credit-g_40nan the arms differ inside seed noise; on credit-g_20nan the gap
  is "suggestive, and pointing against the promoted configuration" (tested properly below). An
  earlier two-seed draft ("67x the noise") is withdrawn as an n = 2 artifact.
- **Sources:** addendum § 5 N-1, § 8.1, § 8.2, § 8.6. Commit `bc369be`.

### E13 · Full-profile vs reduced studies (2026-09-17 – 2026-09-18)

- **Status:** done.
- **Hypothesis:** "What does the reduction cost?" (addendum § 8.4); the kr-vs-kp_20nan study
  also bears on F-13-1.
- **Scenarios:** `--search_space full`, seed 42, cosine, 40 trials, on credit-g_20nan,
  credit-g_40nan, kr-vs-kp_20nan; `full` samples both epoch counts in 20–60 where `reduced`
  holds 300 and 150.
- **Measures:** best objective against the reduced study's; the winner's induced test score;
  winner rank and mis-selection cost.
- **Results:** credit-g_20nan: objective 0.818 (full) vs 0.776 (reduced), 14 vs 43 minutes.
  kr-vs-kp_20nan: the full winner (20 pre-training, 30 decode epochs, batch 64) beats the
  reduced winner on the objective (0.6484 vs 0.6703) but is 0.074 worse on induced test cells
  (0.6787 vs 0.6043; seed SD 0.004); none of its 40 trials reaches the reduced study's best
  induced score. Winner ranks on credit-g 4/40 and 1/40.
- **Conclusion:** `full` and `reduced` are "disjoint profiles, not nested ones": their epoch
  ranges lie far below the fixed values, so comparing best objectives measures the epoch budget,
  not the search space; the "reduced wins" reading is withdrawn. kr-vs-kp_20nan is "a caution
  rather than support for F-13-1". Open: a `full` profile whose epoch ranges include the
  defaults.
- **Sources:** addendum § 6, § 8.3–8.7. Commit `bc369be`.

### E14 · Second-seed reduced studies and the cost of mis-selection (2026-09-17 – 2026-09-18)

- **Status:** done.
- **Hypothesis:** is selection quality a property of the pair, does ρ predict it, and how much
  induced score does the objective's pick leave on the table?
- **Scenarios:** three more reduced cosine studies at seed 420 (credit-g_20nan, credit-g_40nan,
  kr-vs-kp_20nan), analysed with the twelve seed-42 and three `full` studies (18 in all). Cost =
  induced score of the pick minus the best induced score among the study's own 40 trials.
- **Results:** median cost 0.0357 (0.0006–0.0535) over the 13 untied reduced studies; the two
  tied cosine kr-vs-kp studies cost 0.0000–0.0552 and 0.0471–0.0749 depending on the tie-break;
  promoted ranks median 18/40 (chance 20.5); Spearman(ρ, winner rank) over 18 studies −0.23
  (p = 0.36).
- **Conclusion:** selection quality is "a lottery rather than a property of the pair"; ρ is
  dropped as the statistic to report in favour of the winner's rank. "Configuration choice
  matters here; the selector is what does not work." The 0.0357 is "an upper bound on
  recoverable regret, not a measured gain" (tested by the control below).
- **Sources:** addendum § 8.3, § 8.5, § 8.7. Commit `bc369be`.

### E15 · Re-selecting trials on other validation statistics (2026-09-17 – 2026-09-18)

- **Status:** done (no new training).
- **Hypothesis:** selecting on a different validation statistic would recover the ~0.036 lost
  to mis-selection.
- **Scenarios:** existing trials re-ranked on validation-only statistics: `impute_score`
  (current), `rmse_num_z`, `macro_f1_cat`, rank-average(`rmse`, `-f1`), `mae_num_z`.
- **Results:** median cost 0.0386 (current), 0.0369, 0.0342, 0.0363, 0.0310; medians within
  0.008 and means within 0.010 of each other; single-kind studies split both ways.
- **Conclusion:** "No validation-only statistic wins consistently across datasets"; "swapping
  the statistic does nothing". Next step named: "a validation protocol, not a selector"
  (induced cells on the validation split, or more folds).
- **Sources:** addendum § 8.7, § 8.8. Commit `bc369be`.

### E16 · Replicating the one separation: credit-g_40nan under plateau (2026-09-17 – 2026-09-18)

- **Status:** done.
- **Hypothesis:** the plateau comparison's only separating cell "should be replicated on another
  seed before being believed".
- **Scenarios:** credit-g_40nan, plateau, five folds, seeds 420 and 7 added to 42; tuned
  staged, defaults with the file moved aside, both reversed by `git checkout`.
- **Results:** tuned − defaults: −0.0207 (seed 42), −0.0097 (420), +0.0005 (7); mean −0.0100,
  SD 0.0106, paired t = −1.63 on 2 df (p 0.24).
- **Conclusion:** the separation was "a favourable draw"; the only positive tuning result is
  "possibly a small effect, not established".
- **Sources:** addendum § 8.10. Commit `bc369be`.

### E17 · Committed promoted files vs defaults across seeds (2026-09-17 – 2026-09-18)

- **Status:** done.
- **Hypothesis:** with both arms at several seeds, is the promoted file better or worse than the
  defaults a `--task imputation` run would otherwise use?
- **Scenarios:** cosine, five folds, file in place vs moved aside. credit-g_20nan: tuned at five
  seeds, defaults at 7, 42, 420. credit-g_40nan: tuned at five, defaults at 7, 13, 42, 420 (the
  fourth added after the pre-set stopping point). kr-vs-kp_20nan: tuned at 7, 42, 420, defaults
  at 42, 420.
- **Measures:** Welch t per pair; paired-by-seed t as the stronger check.
- **Results:** credit-g_20nan tuned 0.9082 vs defaults 0.8956, +0.0126, Welch t = 3.64, paired
  +0.0158 (t = 11.4, 2 df, p ≈ 0.008). credit-g_40nan +0.0180 (Welch p ≈ 0.045), paired +0.0231
  (p ≈ 0.033), but p ≈ 0.058 at the stopping seed. kr-vs-kp_20nan −0.0077 (p ≈ 0.16 paired).
  All seven credit-g comparisons at shared seeds favour the defaults.
- **Conclusion:** credit-g_20nan: "the evidence points against" the promoted file;
  credit-g_40nan stays at "hold" (the extension past the stopping seed does not count);
  kr-vs-kp_20nan "sign-consistent and **not significant**". Under cosine the sign follows where
  the selector's pick landed, which is a lottery. Recommended (reversible): stop reading
  `datasets/hiperparams/credit-g/credit-g_20nan.imputation.json`. Done 2026-09-30 at the
  user's request (ADR 0005 § Outcome); every run of E24–E26 on credit-g_20nan still read it.
- **Sources:** addendum § 8.11–8.13. Commit `05c6595`.

### E18 · Control: the best-induced trial scored five-fold (2026-09-18)

- **Status:** done.
- **Hypothesis:** if the ~0.036 mis-selection loss were recoverable, the trial a perfect
  selector would promote should beat the promoted file and the defaults under the comparison's
  own protocol.
- **Scenarios:** each credit-g cosine study's best-induced trial (`52176d70`, `df2b6776`) staged
  and run five-fold at seeds 42 and 420; kr-vs-kp_20nan's best-induced trial is its promoted one.
- **Results:** best − promoted −0.0129, −0.0184 (credit-g_20nan), −0.0060, −0.0024
  (credit-g_40nan), paired t = −2.78, 3 df, p ≈ 0.07; on average 20.5% of the single-split gap
  survives. Best − defaults mean +0.006 (p ≈ 0.41, 95% interval −0.015 to +0.028).
- **Conclusion:** about four fifths of "the 0.036 left on the table" was the selection bias of
  taking a minimum; no evidence the best-induced trial beats the defaults ("absence of evidence,
  not evidence of absence"). The `git rm` of the credit-g_20nan file "stands and is the whole of
  the established actionable content for this dataset".
- **Sources:** addendum § 8.14. Commit `05c6595`. Staged runs carry the promoted file's
  `config_source`; only `LR_DECODE` tells them apart.
### E19 · Decoder vs baseline imputers on the decoder's own cells (2026-09-24 – 2026-09-28)

- **Status:** done (not pre-registered).
- **Hypothesis:** no direction stated. `impute_score` only compares the decoder with a
  mean/mode fill; the question is how low that bar is per variant and "whether a plain tabular
  imputer would have cleared it by more", which "is what a reader of the thesis will ask".
- **Scenarios:** the decoder against `mean_mode`, `knn5`, `knn10` (`KNNImputer`, uniform) and
  `hgb` (one `HistGradientBoosting` per column, `random_state = 0`), every baseline scored on
  the model's own folds and cells with the same naive denominators. 21 variants: credit-g,
  kr-vs-kp, spambase at 20/40/60/80nan; vehicle, biodeg, kc2 at 20/60nan; pendigits, letter,
  electricity at 20nan. Five folds, seed 42, cosine; promoted configuration for credit-g,
  kr-vs-kp, spambase at 20/40nan, defaults elsewhere. The 2026-09-24/25 runs logged `knn`
  (k = 5) live; `knn10` and `hgb` were added 2026-09-27 and backfilled 2026-09-28.
- **Measures and decision rule:** `cv/test/impute/induced/impute_score/mean` (lower is better;
  1.0 = mean/mode parity) against the **baseline bar**, the lowest of the four baselines per
  run and population, with the summary's 95% intervals. The model "does something no baseline
  does only where its number is below it"; disjoint intervals reported separately.
- **Results (induced, after the backfill):** the model is below the best baseline on **6 of 21**
  (`credit-g_20nan`, `kc2_20nan`, `kr-vs-kp_20nan`, `spambase_40nan`, `spambase_60nan`,
  `vehicle_60nan`), never with disjoint intervals; a baseline is below it with disjoint
  intervals on 3. `hgb` sets the bar on 13 of 21; at 80% missingness and on `credit-g_60nan`
  nothing beats mean/mode; KNN holds the bar on kc2, pendigits, letter.

  | variant | model | best baseline |
  |---|---|---|
  | `credit-g_20nan` | 0.913 [0.868, 0.958] | `hgb` 0.936 [0.912, 0.959] |
  | `credit-g_80nan` | 1.024 [1.008, 1.040] | `mean_mode` 1.000 [1.000, 1.000], disjoint |
  | `pendigits_20nan` | 0.399 [0.384, 0.414] | `knn10` 0.348 [0.339, 0.357], disjoint |
  | `letter_20nan` | 0.515 [0.507, 0.522] | `knn10` 0.473 [0.468, 0.478], disjoint |

  Superseded first reading (2026-09-27, KNN-only bar): below the bar on 18 of 21, disjoint on
  6. Electricity's row is the 2026-09-27 rerun `impute_electricity_20nan_20260927_195444`; the
  2026-09-25 run scored every induced `day` cell as a miss (a dtype-spelling defect, fixed).
- **Conclusion:** "The stronger bar changes the verdict": below it on 6 of 21, never clearly;
  `knn10` beats the model clearly on pendigits and letter, mean/mode on credit-g_80nan.
  Decided: log both KNN sizes and `hgb`, read the baseline bar; every CV parent logs
  `baseline/best` and tag `best_baseline/<population>` (decision 8) and
  `gap_to_best_baseline/impute_score` (+ `_pct`), backfilled onto 24 runs (decision 9). The
  6-of-21 result motivated the full-profile studies below.
- **Sources:** `docs/adr/0007-baseline-imputers-scored-on-the-decoders-cells.md` (§ Status
  amendments, § Decision 8–9, § How to compare, § Outcome). Commits `7b6dbb9`, `42edbf2`
  (KNN-bar reading, 2026-09-27), `6cc8e19`, decision 9 in `4368d74`, `338ab5b`, `e79217a`
  (2026-09-28). Backfill tags `baselines_backfilled=true`, `best_baseline_gap_backfilled=true`.

### E20 · Sensitivity of the KNN bar to k (2026-09-24/25 – 2026-09-27)

- **Status:** done (scoring only, not pre-registered).
- **Hypothesis:** no direction stated: "How much the KNN bar depends on `k`", since the runs
  had logged only k = 5.
- **Scenarios:** no training; "the runs' own folds and masks, seed 42, 27 variants,
  `impute_score` averaged over 5 folds, induced population"; k = 5, 10, 20 uniform, and
  distance weighting at k = 5.
- **Measures and decision rule:** mean induced `impute_score` per variant across k; no rule.
- **Results:** k = 10 below k = 5 on 20 of 27, by 0.01 to 0.08; k = 20 "lower still wherever
  missingness is 40% or more" (`credit-g_20nan` 1.014 → 0.955 → 0.938; `spambase_20nan`
  0.995 → 0.939 → 0.925; `kr-vs-kp_40nan` 0.927 → 0.883 → 0.850; `pendigits_20nan`
  0.358 → 0.348); distance weighting worse than uniform at k = 5 on 21 of 27.
- **Conclusion:** "`k = 5` is the *weaker* of the reasonable bars at high missingness." Decided
  2026-09-27: log `knn5` and `knn10` and read the better; a single k = 10 was rejected because
  k = 5 is the better bar on small low-missingness tables (biodeg, kc2 at 20–40%). Replaced
  the same day by the four-baseline bar (entry above).
- **Sources:** ADR 0007 § Outcome "How much the KNN bar depends on `k`", § Status (first
  amendment), § Considered options. Commit `7b6dbb9`.

### E21 · Overnight full-profile Optuna studies against the baseline bar (2026-09-28)

- **Status:** done.
- **Hypothesis:** a pre-registered question: "Does a `full`-profile search find a configuration
  whose five-fold induced `impute_score` is below the baseline bar of the same run, on the
  tables where the decoder loses?" Motivation: below the bar on only 6 of 21; twelve
  `reduced` studies did not beat the defaults; the `full` profile never validated out of
  sample nor where a baseline wins clearly.
- **Scenarios:** `full` profile (architecture, pre-training and decode knobs; both stages 20
  to 60 epochs), 40 trials, `TPESampler(seed=42)`, cosine, seed 42, predefined single split,
  objective `validation/impute/masked/impute_score`, no `--promote_best`; best trial retrained
  five-fold at seed 42 with every baseline. Queue, once: pendigits_20nan, letter_20nan,
  electricity_20nan, kr-vs-kp_40nan, biodeg_20nan, spambase_20nan, credit-g_80nan.
- **Measures and decision rule:** primary induced CV mean vs the run's own `baseline/best`;
  "beats the bar" only where its upper bound is below the bar's lower bound. Secondary:
  fold-paired against the 2026-09-24/25 defaults run (2026-09-27 rerun for electricity); the
  masked population the same way. Stated limits: one seed, one trial per study, masked
  selection, a budget different from the defaults' 300 + 150 epochs.
- **Results (induced):**

  | variant | tuned | best baseline | verdict | tuned − defaults (folds lower) |
  |---|---|---|---|---|
  | `pendigits_20nan` | 0.345 [0.335, 0.355] | `knn10` 0.348 [0.339, 0.357] | overlaps | −0.054 [−0.060, −0.048], 5/5 |
  | `letter_20nan` | 0.469 [0.462, 0.475] | `knn10` 0.473 [0.468, 0.478] | overlaps | −0.046 [−0.053, −0.039], 5/5 |
  | `electricity_20nan` | 0.653 [0.613, 0.693] | `hgb` 0.593 [0.547, 0.640] | overlaps | −0.016 [−0.047, +0.015], 4/5 |
  | `kr-vs-kp_40nan` | 0.776 [0.748, 0.805] | `hgb` 0.772 [0.746, 0.797] | overlaps | −0.002 [−0.026, +0.022], 3/5 |
  | `biodeg_20nan` | 0.686 [0.520, 0.852] | `hgb` 0.644 [0.452, 0.837] | overlaps | +0.012 [−0.008, +0.032], 2/5 |
  | `spambase_20nan` | 0.891 [0.856, 0.926] | `hgb` 0.865 [0.834, 0.897] | overlaps | +0.005 [−0.022, +0.032], 2/5 |
  | `credit-g_80nan` | 1.160 [1.083, 1.237] | `mean_mode` 1.000 [1.000, 1.000] | loses to the bar | +0.137 [+0.045, +0.229], 0/5 |

  Only masked win: `letter_20nan` 0.505 [0.500, 0.510] vs `knn10` 0.544 [0.541, 0.547].
- **Conclusion:** of 14 comparisons the tuned model beats the bar once (letter, masked), loses
  once (credit-g_80nan, induced), overlaps on 12; "On the induced population, the headline, it
  beats the bar nowhere." Against the defaults, "the search helped where KNN is the bar and
  nowhere else" (pendigits, letter: 0.04–0.05 on every fold). On credit-g_80nan the masked
  objective's choice does not carry over to induced cells, which led to ADR 0008 and the two
  induced-objective studies. Every winner has 4–6 layers (default 2) and `LR_PRE` 2 to 34
  times below 3.4e-4, cited by the pre-training ablation.
- **Sources:** `docs/tickets/imputation-optuna-full/01-overnight-full-profile-studies.md`
  (§ Design, § Measures, § Outcome). Commits `8716eb8` (pre-registration), `69c9868`
  (interim, superseded), `3757565` (outcome). Retrains `impute_<variant>_20260928_*`, tags
  `optuna_study_run_id`, `retrained_from=best_trial`.
### E22 · Induced validation objective on credit-g_80nan (2026-09-28)

- **Status:** done
- **Hypothesis:** a pre-registered question, not a prediction: on `credit-g_80nan`, does
  ranking trials by `validation/impute/induced/impute_score` pick a configuration that does
  better on the induced test cells than the masked objective's pick? Motivation: study 01's
  masked winner was worse than the defaults on every fold (1.160 [1.083, 1.237] vs 1.024,
  fold-paired +0.137) and lost to mean/mode with disjoint intervals. ADR 0008 made an induced
  ranking possible.
- **Scenarios:** one arm, study 01's `credit-g_80nan` study with only the objective changed:
  `--search_space full`, 40 trials, `TPESampler(seed=42)`, `--lr_scheduler cosine`, seed 42,
  predefined single split, `--search_objective induced`, no `--promote_best`. The same seed
  repeats study 01's first draws. Winner retrained five-fold at seed 42. One study, one
  retrain, nothing rerun or extended.
- **Measures and decision rule:** primary `cv/test/impute/induced/impute_score/mean` with its
  95% interval, fold-paired against study 01's masked winner and the defaults ("better" only
  where the paired interval excludes zero), and against the run's best baseline ("beats the
  bar" only with disjoint intervals). Secondary: the same on masked cells. Exploratory:
  masked-vs-induced validation Spearman over the 40 trials; study 01's winner's induced rank.
- **Results:** study `optuna_credit-g_80nan_20260928_221137` picked trial 15 (validation
  induced 0.985). Induced test cells (negative difference favours the induced winner):

  | run | score | induced winner − run, fold-paired |
  |---|---|---|
  | induced winner (this study) | 1.017 [0.999, 1.035] | |
  | masked winner (study 01) | 1.160 [1.083, 1.237] | −0.143 [−0.225, −0.062], 5/5 folds |
  | defaults | 1.024 [1.008, 1.040] | −0.007 [−0.030, +0.017], 3/5 folds |
  | best baseline (`mean_mode`) | 1.000 [1.000, 1.000] | overlaps the bar |

  Masked cells: 1.004 [0.977, 1.031], level with the masked winner (−0.034 [−0.138, +0.069])
  and the defaults (+0.009 [−0.043, +0.060]). Validation objectives unrelated across the 40
  trials (Spearman −0.145, p = 0.37); study 01's winner (trial 9, a repeated draw) ranks
  **40th of 40** by induced validation (1.389). Winner: `DIM` 136, `HEADS` 8, `LAYERS` 3,
  `HIDDEN_DIM` 40, `DIM_FEED` 96, `DROPOUT` 0.4, `BATCH` 512, `PROB_MASCARA` 0.4, `LR_PRE`
  4.3e-4, `LR_DECODE` 5.3e-4, `LAMBDA_NUM` 2.55, `EPOCHS_PRE` 50, `EPOCHS_DECODE` 60.
- **Conclusion:** the induced objective chose better than the masked one (every fold, interval
  excludes zero), level with the defaults, and does not beat mean/mode, "which at 80%
  missingness nothing tried so far has". The masked objective "did not merely fail to find
  the best induced configuration; it picked the worst." Stated limit: one seed, one variant,
  one selected trial. Next: ticket 03 repeats the design on the other six variants.
- **Sources:** `docs/tickets/imputation-optuna-full/02-credit-g-80nan-induced-objective.md`;
  ADR 0008. Commits `b020653` (pre-registration), `a098e61` (outcome), `54741cc` (retrain name
  corrected to `impute_credit-g_80nan_20260928_223114`). Retrain tags `retrained_from=best_trial`,
  `selected_by=validation/impute/induced/impute_score`; masked winner
  `impute_credit-g_80nan_20260928_200740`; defaults `impute_credit-g_80nan_20260924_225231`.

### E23 · Induced validation objective on the other six variants (2026-09-28 – 2026-09-29)

- **Status:** stopped early (`electricity_20nan` stopped in its first trial at the user's
  request, before any result).
- **Hypothesis:** the same pre-registered question as ticket 02, on each of the six other
  variants study 01 ran under the masked objective. Motivation: on `credit-g_80nan` the
  induced objective won on every fold and the two validation objectives were unrelated.
- **Scenarios:** study 01's design with `--search_objective induced` (`--search_space full`,
  40 trials, `TPESampler(seed=42)`, `--lr_scheduler cosine`, seed 42, predefined split, no
  `--promote_best`); winner retrained five-fold at seed 42. Queue, cheapest first:
  `biodeg_20nan`, `kr-vs-kp_40nan`, `pendigits_20nan`, `spambase_20nan`, `letter_20nan`,
  `electricity_20nan`. One pass. Stated limit: on `_20nan` variants the induced validation
  population is smaller than the masked one, so selection may be noisier.
- **Measures and decision rule:** as in ticket 02, per variant; across variants, how many of
  the six are "better". No claim beyond these seven variants.
- **Results:** induced test cells; negative differences favour the induced winner; the fold
  count is folds on which the induced winner was lower.

  | variant | induced winner | masked winner | induced − masked | verdict | defaults | induced − defaults | best baseline | bar |
  |---|---|---|---|---|---|---|---|---|
  | `biodeg_20nan` | 0.655 [0.483, 0.827] | 0.686 | −0.031 [−0.060, −0.002], 5/5 | **better** | 0.674 | −0.019 [−0.042, +0.003], 4/5 | `hgb` 0.644 | overlaps |
  | `kr-vs-kp_40nan` | 0.784 [0.746, 0.821] | 0.776 | +0.008 [−0.008, +0.023], 1/5 | level | 0.778 | +0.006 [−0.008, +0.020], 2/5 | `hgb` 0.772 | overlaps |
  | `pendigits_20nan` | 0.354 [0.339, 0.369] | 0.345 | +0.009 [+0.004, +0.015], 0/5 | **worse** | 0.399 | −0.045 [−0.046, −0.044], 5/5 | `knn10` 0.348 | overlaps |
  | `spambase_20nan` | 0.900 [0.878, 0.923] | 0.891 | +0.009 [−0.012, +0.031], 1/5 | level | 0.886 | +0.015 [−0.007, +0.036], 1/5 | `hgb` 0.865 | overlaps |
  | `letter_20nan` | 0.497 [0.491, 0.503] | 0.469 | +0.028 [+0.023, +0.034], 0/5 | **worse** | 0.515 | −0.018 [−0.022, −0.014], 5/5 | `knn10` 0.473 | **loses** |
  | `electricity_20nan` | unfinished | | | | | | | |

  Masked cells (induced − masked winner): biodeg −0.037 [−0.077, +0.004]; kr-vs-kp −0.007
  [−0.058, +0.044]; pendigits +0.007 [−0.001, +0.015]; spambase +0.013 [−0.024, +0.050];
  letter +0.037 [+0.030, +0.044]. With `credit-g_80nan` from ticket 02: better on 2 of 6,
  level on 2, worse on 2.
- **Conclusion:** the induced objective is "not a uniform improvement", and "on no variant did
  it produce a model that beats its best baseline." Exploratory, as corrected by `8d7c01f`
  (the outcome `8072d01` first said it "orders the outcomes"): the masked–induced validation
  rank correlation "roughly tracks the outcomes, with one exception": −0.15 on credit-g_80nan
  (better), 0.80 on biodeg (better), 0.92–0.99 on spambase, pendigits, letter (level or
  worse); kr-vs-kp at 0.57 came out level. Read by the source as "a hypothesis for a
  pre-registered test, not a finding". No follow-up decision recorded; `masked` stays the
  default objective.
- **Sources:** `docs/tickets/imputation-optuna-full/03-induced-objective-on-the-other-variants.md`;
  `docs/tickets/imputation-optuna-full/01-overnight-full-profile-studies.md` § Outcome (masked
  winners, defaults, their intervals); ADR 0008. Commits `37b996f` (pre-registration),
  `8072d01` (outcome), `8d7c01f` (correction). Retrain tags as in ticket 02.
### E24 · What pre-training contributes to imputation (2026-09-29 – 2026-09-30)

- **Status:** done. 23 of the 32 cells ran on the Windows RTX 3050 on 2026-09-29; the other
  nine, plus pendigits' fresh A/42, on gorgona8 (RTX 3090 Ti) that night, finishing
  2026-09-30 01:10 GMT-3.
- **Hypothesis:** the pre-training stage adds little or nothing to imputation. It regresses
  onto the detached clean *embedding* of a masked cell, not its value; the critique found the
  resulting encoder worse than a per-column constant at that target and no detectable
  difference on induced cells between 300 and 2 pre-training epochs (F-13-1, F-13-2); every
  full-profile winner chose a pre-training learning rate 2 to 34 times below the default.
- **Scenarios:** three arms, only the epoch counts change; each variant's promoted
  `*.imputation.json` (or the defaults), `--lr_scheduler cosine`, five folds.
  A = `EPOCHS_PRE` 300 + `EPOCHS_DECODE` 150 (the current pipeline); B = 0 + 150 (no
  pre-training); C = 0 + 450 (the same epochs, all on the value loss). Variants
  credit-g_20nan, credit-g_80nan, kr-vs-kp_40nan, pendigits_20nan; seeds 42, 7, 13, fixed in
  advance. A at seed 42 reuses the runs of 2026-09-24/25 (reproduced to the last digit),
  except pendigits (see amendment). MLflow tag `ablation=pretraining-2026-09-29`, `arm`.
- **Measures and decision rule:** primary `impute/induced/impute_score` (lower is better),
  B − A and C − A paired by seed and fold (15 pairs), t-interval over the pairs. "Pre-training
  helps" only when the interval excludes zero in A's favour **and** all three seeds agree in
  sign; the mirror case "hurts"; otherwise "no detectable difference". Secondary: masked
  cells the same way, each arm against the run's best baseline, wall time per arm (per
  machine). One pass, nothing rerun or extended on its result.
- **Amendment 2026-09-29, 21:24 GMT-3 (before the remaining cells):** a check cell (credit-g_20nan s42 B,
  MLflow off) on the server gave induced 0.9165 vs Windows 0.9186 (per-fold sd of the gap
  0.044, mean −0.002); mean_mode/knn5/knn10 baselines identical, so folds and masks are
  shared across machines, and the model is another training draw on a different GPU.
  pendigits A/42 runs fresh on the server so its pairs stay on one machine; kr-vs-kp s13 is
  the one declared cross-machine pair (B, C Windows; A server).
- **Amendment 2026-09-29, 23:08 GMT-3 (paused at 22:13 GMT-3 mid pendigits s42 C, which is not
  counted and runs again from the start):** the last eight cells write to the SSD store in WAL
  mode with batched metric writes (ADR 0010, ticket 0005); metric values are unchanged
  (ticket 0005's exactness check), so scores stay comparable. Wall time does not: the cost
  measure becomes the sum of fold `total_seconds` (taken before the store write), with run
  wall clock reported per machine and per store.
- **Results (induced, B − A and C − A over 15 fold pairs; positive favours A):**

  | variant | B − A | C − A | best baseline |
  |---|---|---|---|
  | credit-g_20nan | −0.0015 [−0.0173, +0.0142], no detectable difference | +0.0092 [−0.0047, +0.0230], no detectable difference | hgb 0.918; every arm overlaps it |
  | credit-g_80nan | +0.0218 [−0.0065, +0.0502], no detectable difference | +0.0141 [−0.0121, +0.0404], no detectable difference | mean_mode 1.000; every arm loses to it |
  | kr-vs-kp_40nan | +0.0105 [−0.0049, +0.0258], no detectable difference | +0.0184 [+0.0046, +0.0323], **A better than C** | hgb 0.773; every arm overlaps it |
  | pendigits_20nan | −0.0216 [−0.0250, −0.0181], **pre-training hurts** | −0.0664 [−0.0701, −0.0627], **C better than A** | knn10 0.350; **C 0.335 [0.331, 0.340] beats it**, A and B lose |

  Masked cells agree on every variant. kr-vs-kp's C − A rests on the declared cross-machine
  seed 13: over its 10 same-machine pairs it is +0.0179 [−0.0034, +0.0393]. Machine gap on
  pendigits A/42 (server − Windows): +0.0036, per-fold sd 0.0050, against 0.044 on the
  credit-g check cell. Cost (fold time per cell): C about 1.2x–1.8x A; server pendigits A 13.5,
  B 7.6, C 21.4 min.
- **Conclusion:** no variant shows "pre-training helps" against none. The stage's worth depends
  on the table: on the all-numerical pendigits the embedding objective costs 0.022 against
  none, and the same epochs on the value loss gain 0.066 and clear the best baseline for the
  first time in the effort (the decode stage is under-trained at 150 epochs there); on the
  all-categorical kr-vs-kp that move loses 0.018 (resting on the cross-machine pair); nothing
  is detectable on credit-g. Next: the value and normalised-embedding objectives (E25).
- **Sources:** `docs/tickets/imputation-pretraining/01-pretraining-ablation.md`
  (pre-registration 7af595b, amendment ebf5e86); analysis script
  `~/trident-handoff-2026-09-29/kit/pretrain_ablation_report.py` (outside the repo, on
  gorgona8); `docs/reviews/imputation-critique/13-pretraining-transfer.md`.

### E25 · Value and normalised-embedding pre-training objectives (2026-09-30)

- **Status:** done, 01:18–04:28 GMT-3, all 50 cells, none missing (relaunched once at 01:38
  with a CPU thread cap after an oversubscription stall; scores unaffected).
- **Hypothesis:** the current pre-training target (the detached clean embedding) lets the
  loss fall by rescaling rather than predicting (F-13-1), which would explain why the stage
  adds little (E04, E05, E24). A target aligned with the values (`value`) or one that cannot
  be met by rescaling (`embedding_normalized`, layer-normalised target through a predictor
  head) might make pre-training useful (ADR 0011).
- **Scenarios:** arms A (`embedding`, 300 + 150 epochs), B (no pre-training, 0 + 150), C (0 +
  450, added after E24's outcome, before any cell ran), V
  (`value`, 300 + 150), N (`embedding_normalized`, 300 + 150); promoted configuration or
  defaults, cosine, five folds; variants credit-g_20nan, credit-g_80nan, kr-vs-kp_40nan,
  pendigits_20nan; seeds 42, 7, 13. Every A, B and C reference is a server cell: the ablation's
  server cells are reused (pendigits A, B and C, kr-vs-kp s13 A), the other 26 run now. V differs
  from the ablation's C by being its own stage (pre-training's rate, weight decay and cycle,
  heads discarded) before a fresh decode stage. Tag `experiment=pretrain-objective-2026-09-30`.
- **Measures and decision rule:** primary V − A and N − A on `impute/induced/impute_score`,
  paired by seed and fold (15 pairs), t-interval; a verdict only when the interval excludes
  zero and all three seeds agree in sign. Secondary: V − C and N − C (reading fixed in advance:
  V ≈ C → drop pre-training and lengthen decode; V better → keep a value stage; C better →
  train the decoder longer), V − B, N − B, masked cells, each arm against the best baseline. Cost descriptive only (two trainers share the GPU).
- **Results (induced, 15 fold pairs; negative favours the new arm):**

  | variant | V − A | N − A | N − B | N − C |
  |---|---|---|---|---|
  | credit-g_20nan | −0.0002, none | +0.0060, none | −0.0054, none | −0.0044, none |
  | credit-g_80nan | +0.0267, **A better** | −0.0147, **N better** | −0.0290, **N better** | −0.0099, none |
  | kr-vs-kp_40nan | +0.0233, **A better** | +0.0001, none | −0.0191, **N better** | −0.0288, **N better** |
  | pendigits_20nan | −0.0421, **V better** | −0.0373, **N better** | −0.0157, **N better** | +0.0291, **C better** |

  V − C: C better on credit-g_80nan and pendigits, none elsewhere. Masked cells agree. Only C
  on pendigits clears a best baseline.
- **Conclusion:** the value target is not what pre-training lacks (better than the current
  objective only on the all-numerical table, worse on two, never better than C). The
  normalised target is: never worse than the current objective, better on two variants, and
  better than no pre-training on three of four, which the current objective is on none (E24).
  The decode budget that wins on pendigits loses on kr-vs-kp. Candidate default for
  imputation: `embedding_normalized` (a decision for the user, ADR 0011); E26 tests it with
  the long decode stage.
- **Sources:** `docs/tickets/imputation-pretraining/02-pretraining-objectives.md`;
  `docs/adr/0011-selectable-pretraining-objective.md`;
  `scripts/experiments/pretrain_objective_report.py`.

### E26 · Normalised-target pre-training with a long decode stage (2026-09-30)

- **Status:** done, 03:00–05:00 GMT-3, all 12 cells.
- **Hypothesis:** the two partial wins of the night might add up: the long decode stage (arm C,
  450 epochs, best on pendigits in E24) and the normalised embedding objective (N, better than
  the current objective on pendigits and credit-g_80nan in E25's first cells). Motivation post
  hoc, design fixed before launch.
- **Scenarios:** arm M = `embedding_normalized` pre-training 300 epochs + decode 450, against C
  (0 + 450) and N (300 + 150), all on gorgona8; four variants, seeds 42, 7, 13; 12 new cells
  tagged `experiment=pretrain-decode-budget-2026-09-30`.
- **Measures and decision rule:** primary M − C on `impute/induced/impute_score`, 15 fold pairs,
  verdict only when the interval excludes zero and all three seeds agree in sign; secondary
  M − N, masked cells, best baseline. M trains 750 epochs against C's 450, so "M better"
  confounds objective and budget.
- **Results (induced, 15 fold pairs; negative favours M):** M − C: credit-g_20nan −0.0065,
  none; credit-g_80nan −0.0042, none; kr-vs-kp −0.0205 [−0.0373, −0.0037], **M better**;
  pendigits −0.0013, none. M − N: pendigits −0.0305, **M better**; none elsewhere. Pendigits M
  0.334 beats `knn10` 0.350, as C does. Masked: no M − C verdict; M better than N on pendigits.
- **Conclusion:** normalised pre-training plus the 450-epoch decode stage is never worse than
  either half: it keeps the long decode's gain on pendigits and pre-training's gain on
  kr-vs-kp. Against A, B and V it was not compared formally; descriptively it sits within
  noise of the best arm on each variant. The extra budget (750
  against 450 epochs) is a confound, but N − C on kr-vs-kp in E25 (450 epochs in total) points
  the same way. Candidate imputation default for the user to decide: `embedding_normalized`
  with `EPOCHS_DECODE` 450.
- **Sources:** `docs/tickets/imputation-pretraining/03-normalised-pretraining-with-a-long-decode.md`;
  `scripts/experiments/pretrain_decode_budget_report.py`.

### E27 · Stopping the decode stage on a validation plateau (2026-09-30)

- **Status:** done, 13:16–16:00 GMT-3, all 12 cells (two rerun from the start after a
  finalisation crash, `a1d54a9`).
- **Hypothesis:** the 450-epoch decode stage's gain lives where the validation loss is still
  falling (pendigits, best epoch ~390), and elsewhere it only costs time (best epochs 9–87), so a
  patience of 50 should keep M's scores while training far fewer epochs.
- **Scenarios:** arm P = M plus `DECODE_PATIENCE` 50, against M (E26) and N (E25); four variants,
  seeds 42, 7, 13; credit-g_20nan pinned to the configuration M read (`fcaadfb`). Tag
  `experiment=decode-early-stopping-2026-09-30`.
- **Measures and decision rule:** primary P − M on `impute/induced/impute_score`, 15 fold pairs,
  verdict only when the interval excludes zero and all seeds agree; decode epochs trained.
  Secondary P − N, masked, best baseline. Limits: the schedule still spans 450 epochs; a stop
  shifts later folds' training draws.
- **Results (induced, 15 fold pairs):** P − M: credit-g_20nan +0.0001, credit-g_80nan −0.0031,
  kr-vs-kp −0.0018, all no detectable difference; pendigits +0.0057 [+0.0006, +0.0108], **M
  better**. Decode epochs trained (median of 450): 91, 61, 107, 388. Fold time per cell: 4.1 →
  1.5, 5.9 → 1.4, 18.5 → 4.9, 35.4 → 30.5 min (descriptive). Fold 1 equals M to the last digit in
  9 of 12 cells, those where M's best epoch preceded P's stop.
- **Conclusion:** a patience of 50 is a safe speed-up where the long decode buys nothing (three
  of four tables) and a small loss on pendigits, where the validation loss still falls late.
- **Sources:** `docs/tickets/imputation-pretraining/04-decode-early-stopping.md`;
  `scripts/experiments/decode_patience_batch_report.py`.

### E28 · Batch 1024 with a scaled learning rate (2026-09-30)

- **Status:** done, 13:16–15:27 GMT-3, all 24 cells.
- **Hypothesis:** a four times larger batch runs an epoch 1.55x–2.1x faster; with both learning
  rates scaled by the square-root (x2) or linear (x4) rule it may keep M's scores.
- **Scenarios:** arms Q2 and Q4 = M with `BATCH` 1024 and `LR_PRE`, `LR_DECODE` x2 or x4, against
  M (E26); four variants, seeds 42, 7, 13. Tag `experiment=larger-batch-2026-09-30`.
- **Measures and decision rule:** primary Q2 − M and Q4 − M, as in E27; secondary Q4 − Q2,
  masked, best baseline, fold time per cell.
- **Results (induced, 15 fold pairs; negative favours the larger batch):** Q2 − M:
  credit-g_20nan −0.0033, none; credit-g_80nan +0.0146, none; kr-vs-kp +0.0115, **M better**;
  pendigits −0.0035, **Q2 better**. Q4 − M: credit-g_20nan +0.0190, **M better**;
  credit-g_80nan +0.0095, none; kr-vs-kp +0.0012, none; pendigits −0.0107, **Q4 better** (0.323,
  the best pendigits score yet). Fold time per cell falls by about 40% on pendigits and 25% on
  kr-vs-kp (descriptive).
- **Conclusion:** the gain depends on how many steps an epoch keeps: batch 1024 leaves one step
  an epoch on credit-g, three on kr-vs-kp, eight on pendigits, and only pendigits gains. No
  single rule is safe across tables; a per-variant batch or a steps-aware rule would be the
  next question.
- **Sources:** `docs/tickets/imputation-pretraining/05-larger-batch.md`;
  `scripts/experiments/decode_patience_batch_report.py`.

### E29 · Batched decoder heads against per-column (2026-09-30 – 2026-10-01)

- **Status:** done, 23:19–00:08 GMT-3, all 12 cells.
- **Hypothesis:** the batched heads (`c9be71f`) regroup the same arithmetic, so beyond giving
  another training draw they change nothing; a pairing over 15 folds per variant would show no
  detectable difference.
- **Scenarios:** arm H = arm A with `DECODER_HEADS` batched, against the per-column A cells on
  the server; four variants, seeds 42, 7, 13; credit-g_20nan pinned to `fcaadfb`. Tag
  `experiment=batched-heads-2026-10-01`.
- **Measures and decision rule:** primary H − A on `impute/induced/impute_score`, 15 fold pairs,
  verdict only when the interval excludes zero and all seeds agree. "No detectable difference"
  on all four licenses the default switch; any verdict keeps per-column.
- **Results (induced, 15 fold pairs):** H − A: credit-g_20nan +0.0026, credit-g_80nan +0.0001,
  kr-vs-kp −0.0006, pendigits +0.0008 [−0.0000, +0.0016] (all three seeds +0.0006 to +0.0009); no
  detectable difference on any variant, induced or masked.
- **Conclusion:** the rule licenses the batched heads as the default. Caveat: pendigits leans the
  same way on every seed by 0.2% of the score, an order below its machine gap.
- **Sources:** `docs/tickets/imputation-pretraining/06-batched-decoder-heads.md`;
  `scripts/experiments/batched_heads_report.py`.

### E30 · The candidate configuration on all 21 imputation variants (2026-10-01)

- **Status:** done, 00:22–13:19 GMT-3 on gorgona8, all 189 cells, none failed or missing.
- **Hypothesis:** the normalised pre-training objective with a 450-epoch decode stage (M), and its
  early-stopped form (P), hold their E25–E27 gains, or at least lose nowhere, beyond the four
  variants they were found on.
- **Scenarios:** arms A (current default), M, P; the 21 variants of ADR 0007; seeds 42, 7, 13; each
  variant's configuration as loaded today; batched decoder heads; all 189 cells fresh. Tag
  `experiment=confirmatory-2026-10-01`.
- **Measures and decision rule:** primary M − A and P − A on `impute/induced/impute_score`, 15 fold
  pairs per variant, verdict only when the interval excludes zero and all seeds agree; tally over
  21 variants. Default reading fixed in advance: a candidate qualifies with no "A better" verdict;
  P is recommended over M unless "M better than P" on three or more variants; neither qualifying
  keeps A.
- **Note, 2026-10-01 12:36 GMT-3:** queue 2, projected to end near the cutoff, split across two
  launchers once queues 3 and 4 had finished (scheduling only; no cell or cutoff changed; ticket
  07, Running notes).
- **Results (induced, 15 fold pairs per variant):** M − A: M better on 9 variants (kr-vs-kp_80nan
  −0.024, spambase_20nan −0.015, vehicle_20nan −0.029, vehicle_60nan −0.012, biodeg_20nan −0.046,
  biodeg_60nan −0.058, pendigits −0.068, letter −0.054, electricity −0.034), A better on none.
  P − A: P better on 7, A better on 2 (kr-vs-kp_40nan +0.014, spambase_40nan +0.014). P − M: M
  better on 3 (biodeg_60nan, kc2_60nan, letter). P is also worse than A on all three seeds of
  spambase_60nan (+0.070, interval too wide for a verdict). Masked cells: A better than both
  candidates on kr-vs-kp_20nan; both better than A on biodeg_60nan, pendigits and letter. Mean
  induced score below the best baseline on 7 variants for A, 11 for M, 9 for P. A cell of M costs
  1.65x A's time summed over the variants, P 1.22x. Wall time 12 h 57 min against about 8.5 h
  planned (1.52x).
- **Conclusion:** by the rule fixed in advance, M qualifies and P does not, so the recommendation is
  M (`embedding_normalized` pre-training with a 450-epoch decode stage) as the imputation
  default; the user decides (T00). Its verdicts fall on pendigits, letter, electricity, both
  biodeg and both vehicle variants, spambase_20nan and kr-vs-kp_80nan; no credit-g or kc2
  variant shows a detectable difference. P stopped after a mean of 100 and 151 decode epochs
  where it lost (kr-vs-kp_40nan, spambase_40nan); whether a longer patience recovers those is
  T11's question. **Decided 2026-10-01:** M is the imputation default, with the `cosine`
  schedule it ran under ([ADR 0013](adr/0013-imputation-defaults-from-the-confirmatory-study.md)).
- **Sources:** `docs/tickets/imputation-pretraining/07-confirmatory-21-variants.md` (Outcome);
  `scripts/experiments/confirmatory_report.py`; report, tally and secondary measures in
  `/scratch2/diogoneiss/trident-2026-10-01-confirmatory/`.

### E31 · The induced gaps asked one column at a time, the rest as `[NULL]` (2026-10-01 – 2026-10-02)

- **Status:** done, 23:36 GMT-3 to 05:35 GMT-3 on gorgona8, all 63 cells; the mask path matched
  E30's arm M to the last digit on every cell.
- **Hypothesis:** the decode stage trains on rows whose real gaps are `[NULL]` and only a share of
  the other cells is `[MASK]` (about 2% of an 80nan row), but the induced headline shows every gap
  as `[MASK]` at once. Scoring the same cells in the trained shape, one gap column at a time with
  the other gaps as `[NULL]`, should score better, and more so where gaps are many (T02 step 1).
- **Scenarios:** one arm, today's defaults (ADR 0013, E30's M), with `--score_column_wise`; the
  same model scores the induced cells both ways. All 21 variants, seeds 42, 7, 13, five folds; 63
  cells tagged `experiment=column-wise-2026-10-02`.
- **Measures and decision rule:**
  - **Primary:** D = column-wise − mask on `impute/induced/impute_score`, 15 fold pairs per
    variant from one model each. A verdict needs the interval to exclude zero and all three seeds
    to agree in sign.
  - **Reading on the 9 variants at 60nan or more:**
    - supported if column-wise is better on at least 5 and mask better on none;
    - refuted if mask is better on at least 5, or if at least 7 have no verdict;
    - mixed otherwise.
  - **Secondary:** D by missing level; variants below the best baseline under each path; the mask
    path must equal E30's M cells to the last digit.
- **Results (column-wise − mask, induced, 15 fold pairs per variant):** on the 9 variants at
  60nan or more, column-wise better on 5 (credit-g_80nan −0.015, kr-vs-kp_60nan −0.016,
  spambase_80nan −0.032, biodeg_60nan −0.038, kc2_60nan −0.042), mask better on none, no verdict
  on 4. On the 12 light variants, mask better on 6 (pendigits +0.001, letter +0.001, kr-vs-kp_20nan
  +0.012, kr-vs-kp_40nan +0.009, spambase_20nan +0.013, vehicle_20nan +0.009), column-wise on
  none. Mean difference by level: +0.0043 (20nan), −0.0072 (40), −0.0222 (60), −0.0120 (80).
  Means over 21: mask 0.7745, column-wise 0.7673, best baseline 0.7781; below the best baseline
  on 11 and 12 variants. Wall time 5 h 59 min against about 5.2 h planned (1.15x).
- **Conclusion:** supported by the rule fixed in advance, at its threshold (5 of 9, two of them
  with an upper bound just under zero). The train/score token-shape mismatch
  costs real score where gaps are many and nothing where they are few, so it is a cause of the
  model's losses at high missingness, not the only one (credit-g_60nan and _80nan and
  kr-vs-kp_80nan stay at or above the mean/mode fill under both paths). The two pre-stated
  follow-ups, step 2 of T02 (train on the induced row shape) and an ADR making column-wise the
  headline, wait on the user's decision.
- **Sources:** `docs/tickets/imputation-token-shape/01-column-wise-scoring.md` (Outcome);
  `scripts/experiments/column_wise_report.py`.

### E32 · Training the decode stage with the gaps shown as `[MASK]` (2026-10-02)

- **Status:** done, 10:44 to 16:22 GMT-3 on gorgona8, all 63 cells, none failed or missing.
- **Hypothesis:** E31 showed the train/score token-shape mismatch costs score where gaps are
  many. Showing every real gap as `[MASK]` in the decode stage (`DECODE_GAP_TOKEN mask`), the
  shape the induced headline scores in, should recover those gains from the training side
  without the price column-wise scoring paid at 20nan (T02 step 2).
- **Scenarios:** arm G = today's defaults (ADR 0013) with `DECODE_GAP_TOKEN mask`, against E30's
  arm-M cells (read through E31's). All 21 variants, seeds 42, 7, 13, five folds; 63 new cells
  tagged `experiment=gap-token-2026-10-02`. Two trained models per pair, as in E30.
- **Measures and decision rule:**
  - **Primary:** D = G − M on `impute/induced/impute_score`, 15 fold pairs per variant; a
    verdict needs the interval to exclude zero and all three seeds to agree in sign.
  - **Reading on the 9 variants at 60nan or more:** supported if G is better on at least 5 and
    M better on none; refuted if M is better on at least 5, or if at least 7 have no verdict;
    mixed otherwise. G is recommended as the default only if supported and no variant among the
    21 shows M better.
  - **Secondary:** D by missing level; G against M scored column-wise (E31); the masked
    population; variants below the best baseline and at or above 1.0; time.
- **Results (G − M, induced, 15 fold pairs per variant):** G better on 11 of 21 variants
  (kr-vs-kp_20nan −0.022, kr-vs-kp_60nan −0.026, spambase_20nan −0.018, spambase_40nan −0.051,
  spambase_60nan −0.030, vehicle_20nan −0.017, vehicle_60nan −0.024, biodeg_20nan −0.026,
  biodeg_60nan −0.058, kc2_60nan −0.067, letter −0.001), M better on none; on the 9 heavy
  variants, 5 and 0. Mean by level: −0.011 (20nan), −0.026 (40), −0.036 (60), −0.012 (80).
  Against M scored column-wise (E31): G better on 12, worse on none. Means over 21: G 0.7542,
  M 0.7745, column-wise 0.7673, best baseline 0.7781; below the best baseline on 16 variants
  (M: 11). Masked population: G better on 10, worse on none. Wall time 5 h 38 min against about
  5.8 h planned (0.97x); a cell costs the same as M.
- **Conclusion:** supported by the rule fixed in advance, and G qualifies as the default (no
  variant shows M better). Showing the gaps as `[MASK]` in the decode stage, the shape the
  headline scores in, gains at every missing level, where column-wise scoring (E31) gained only
  where gaps were many and cost a little elsewhere: aligning the training beats aligning the
  scoring. The recommendation is `DECODE_GAP_TOKEN mask` as the imputation default, by an ADR;
  the user decides. credit-g_60nan and _80nan and kr-vs-kp_80nan stay at the mean/mode fill
  under both arms, so the token shape was not the only cause there. **Decided 2026-10-03:** the
  user adopted it ([ADR 0014](adr/0014-gaps-shown-as-mask-in-the-decode-stage.md)) and asked for
  a replication on fresh seeds (E33).
- **Sources:** `docs/tickets/imputation-token-shape/02-gaps-as-mask-in-training.md` (Outcome);
  `scripts/experiments/gap_token_report.py`.

### E33 · The gaps-as-mask default on fresh seeds (2026-10-03)

- **Status:** done, 00:44 to 12:05 GMT-3 on gorgona8, all 126 cells, none failed or missing.
- **Hypothesis:** E32's "better on 11 of 21, worse on none" is a property of showing the gaps as
  `[MASK]` in the decode stage, not of the three seeds it was chosen on.
- **Scenarios:** arms G (ADR 0014's defaults, naming nothing) and M (`--decode_gap_token null`),
  both fresh; all 21 variants; seeds 101, 202, 303, unused by any earlier imputation study; five
  folds; 126 cells tagged `experiment=gap-token-replication-2026-10-03`.
- **Measures and decision rule:**
  - **Primary:** D = G − M on `impute/induced/impute_score`, 15 fold pairs per variant; a verdict
    needs the interval to exclude zero and all three seeds to agree in sign.
  - **Reading:** replicated if no variant shows M better and G is better on at least 5 of the 9
    heavy variants; safe but weaker if no variant shows M better and G wins fewer than 5;
    not replicated if any variant shows M better, which goes back to the user.
  - **Secondary:** D by level; E32 and E33 pooled (six seeds); masked; means and the best-baseline
    count; time.
- **Results (G − M, induced, 15 fold pairs per variant, fresh seeds):** G better on 13 of 21
  variants, M better on none; on the 9 heavy variants, 6 and 0 (credit-g_80nan −0.026,
  kr-vs-kp_60nan −0.025, spambase_60nan −0.076, vehicle_60nan −0.022, biodeg_60nan −0.056,
  kc2_60nan −0.093). Mean by level: −0.018 (20nan), −0.019 (40), −0.048 (60), −0.019 (80).
  Pooled with E32 (six seeds): G better on 12, M on none. Means over 21: G 0.7519, M 0.7786;
  below the best baseline on 15 and 9 variants. Masked: G better on 8, M on none. Wall time 11 h
  21 min against about 11.3 h planned (1.00x).
- **Conclusion:** replicated by the rule fixed in advance; the effect is larger on the fresh seeds
  than on E32's, not smaller. ADR 0014 stands on six seeds. credit-g_60nan and _80nan and
  kr-vs-kp_80nan remain at the mean/mode fill under both arms; kr-vs-kp_80nan is the only
  variant leaning M (+0.002, no verdict, as in E32).
- **Sources:** `docs/tickets/imputation-token-shape/03-replication-on-fresh-seeds.md` (Outcome);
  `scripts/experiments/gap_token_replication_report.py`.

### E34 · Checkpoint by the validation gaps, and calibration on them (2026-10-03)

- **Status:** done, 12:52 to 18:43 GMT-3 on gorgona8, all 63 cells; H equals E33's G cells to
  the last digit on every cell.
- **Hypothesis:** the decode stage chooses its checkpoint on a few noisy masked cells instead of
  the validation split's own gaps, the population it is scored on (T07), and its guesses are
  overconfident (median slope of truth on guess 0.85 in E30's ledgers). Choosing the epoch by the
  validation gaps' `impute_score` (K), or calibrating the guesses on those gaps (C), should score
  better.
- **Scenarios:** one run per cell under ADR 0014's defaults with `--score_induced_checkpoint` and
  `--score_calibrated`; four readouts of one trajectory: H (headline), C, K, KC. All 21 variants,
  seeds 101, 202, 303 (H must equal E33's G cells), five folds; 63 cells tagged
  `experiment=selection-2026-10-03`. Calibration constants fixed in the ticket.
- **Measures and decision rule:**
  - **Primary:** C − H and K − H on `impute/induced/impute_score`, 15 within-run fold pairs per
    variant; a verdict needs the interval to exclude zero and all three seeds to agree in sign.
  - **Reading on all 21:** a candidate qualifies if no variant shows H better; each qualifying
    candidate is recommended on its own; KC over them only if it qualifies and loses to neither;
    if neither qualifies, nothing changes. A default switch needs its own ADR.
  - **Secondary:** KC against H, K and C; K's masked score; the two criteria's epochs; the
    calibration's reach; by level; means; best-baseline counts; time.
- **Results (within-run, 15 fold pairs per variant):** K − H: K better on 3 (credit-g_80nan
  −0.020, kr-vs-kp_80nan −0.029, spambase_80nan −0.010), H better on none. C − H: C better on 13,
  H better on 1 (spambase_20nan +0.005). KC − H: KC better on 9, H on none; KC − K: KC better on
  12, K on 1 (spambase_20nan). Means over 21: H 0.7519, C 0.7453, K 0.7446, KC 0.7412; below the
  best baseline on 15, 18, 17, 18 variants. Both mechanisms help most at 80nan (K −0.020, C
  −0.022, KC −0.026), where the gap criterion stops earlier than the loss. Wall time 5 h 51 min
  against 5.5 to 6 h planned.
- **Conclusion:** by the rule fixed in advance, K qualifies and is the recommendation; C and KC
  fail on one variant each (spambase_20nan, by about 0.005), while gaining on most others. The
  user decides whether K becomes the default (ADR, flag, tag); a calibration that leaves
  well-calibrated columns alone would be a new pre-registered study. **Decided 2026-10-03:** the
  user adopted K ([ADR 0015](adr/0015-decode-checkpoint-chosen-on-the-validation-gaps.md)).
- **Sources:** `docs/tickets/imputation-token-shape/04-checkpoint-and-calibration.md` (Outcome);
  `scripts/experiments/selection_report.py`.

### E35 · The gap-chosen checkpoint on E32's seeds (2026-10-04)

- **Status:** done, 00:23 to 06:14 GMT-3 on gorgona8, all 63 cells; H equals E32's G cells to the
  last digit on every cell.
- **Hypothesis:** E34's result, the checkpoint chosen on the validation gaps (K) better than the
  loss's (H) on 3 variants at 80nan and worse on none, is a property of the criterion, not of
  seeds 101, 202 and 303. ADR 0015 adopted it on those seeds alone.
- **Scenarios:** E34's cell on seeds 42, 7, 13: `--decode_checkpoint loss` with
  `--score_induced_checkpoint` and `--score_calibrated`, so one trajectory gives H, K, C and KC.
  All 21 variants, five folds; 63 cells tagged `experiment=selection-replication-2026-10-04`;
  H must equal E32's G cells.
- **Measures and decision rule:**
  - **Primary:** K − H on `impute/induced/impute_score`, 15 within-run fold pairs per variant;
    a verdict needs the interval to exclude zero and all three seeds to agree in sign.
  - **Reading:** replicated if no variant shows H better and K is better on at least 2 of
    credit-g_80nan, kr-vs-kp_80nan and spambase_80nan; safe but weaker if no variant shows H
    better and K wins fewer than 2 of them; not replicated if any variant shows H better, which
    goes back to the user.
  - **Secondary:** K − H pooled with E34; C, KC on these seeds and pooled; epochs; by level;
    means; best-baseline counts; time.
- **Results (within-run, 15 fold pairs per variant, seeds 42, 7, 13):** K − H: K better on 6
  (kr-vs-kp_80nan −0.034, spambase_40nan −0.004, spambase_60nan −0.003, spambase_80nan −0.010,
  biodeg_60nan −0.008, kc2_60nan −0.045), H better on none; on E34's three, K better on
  kr-vs-kp_80nan and spambase_80nan, credit-g_80nan leaning (−0.008) without a verdict. Pooled with
  E34 (six seeds): K better on 6, H on none; the mean difference is negative on 19 variants. By
  level −0.007, −0.005, −0.012, −0.017. Means over 21: H 0.7542, K 0.7446, C 0.7480, KC 0.7422;
  below the best baseline on 16, 19, 18, 19 variants. C − H again "H better" on spambase_20nan
  (+0.0055) and "C better" on 13. Wall time 5 h 51 min against about 5.8 h planned (1.01x).
- **Conclusion:** replicated by the rule fixed in advance; ADR 0015 stands on six seeds. The
  calibration fails the same way on both seed sets (only spambase_20nan, where the model is
  already well calibrated), which points to a calibration that leaves the 20nan tables alone as
  a possible next study.
- **Sources:** `docs/tickets/imputation-token-shape/05-checkpoint-replication.md` (Outcome);
  `scripts/experiments/selection_replication_report.py`.

### E36 · Showing the gaps as `[MASK]` to pre-training too (2026-10-05)

- **Status:** done, 00:16 to 06:08 GMT-3 on gorgona8, all 63 cells; every pair's baselines equal.
- **Hypothesis:** the pre-training stage still shows the real gaps as `[NULL]` while the decode
  stage and the scoring show `[MASK]` (ADR 0014); aligning pre-training too might score better.
  The prior is weak: the decode stage retrains the encoder for 450 epochs (E05: 300 pre-training
  epochs no better than 2).
- **Scenarios:** arm PG = today's defaults with `--pretrain_gap_token mask`; reference R = E35's
  K readout of the same cells, equal to a default run to the last digit. All 21 variants, seeds
  42, 7, 13, five folds; 63 new cells tagged `experiment=pretrain-gap-token-2026-10-05`. Pairs
  share their random stream.
- **Measures and decision rule:**
  - **Primary:** PG − R on `impute/induced/impute_score`, 15 fold pairs per variant; a verdict
    needs the interval to exclude zero and all three seeds to agree in sign.
  - **Reading on all 21:** any R better → keep `null`; no R better and PG better on at least 3 →
    recommend PG as the default (ADR, user decides, then replicate); otherwise keep `null`.
  - **Secondary:** by level; masked; decode epochs; means and best-baseline counts; time.
- **Results (PG − R, induced, 15 fold pairs per variant):** R better on 1 (electricity_20nan
  +0.0105 [+0.0020, +0.0190]), PG better on none, no detectable difference on 20. Mean by level
  +0.0003 (20nan), −0.0001 (40), +0.0016 (60), −0.0012 (80). Means over 21: PG 0.7450, R 0.7446;
  below the best baseline on 19 under both. Masked: no detectable difference on all 21. Wall time
  5 h 52 min against about 5.8 h planned (1.01x).
- **Conclusion:** by the rule fixed in advance, keep `null`. The pre-training gap token does not
  matter once the decode stage shows `[MASK]` and retrains the encoder for 450 epochs, as the
  ticket's weak prior and E05 suggested. The flag stays, default `null`.
- **Sources:** `docs/tickets/imputation-token-shape/06-pretraining-gaps-as-mask.md` (Outcome);
  `scripts/experiments/pretrain_gap_token_report.py`.

### E37 · Architecture screening: deeper, wider or normed encoder (2026-10-05 – 2026-10-06)

- **Status:** done, 19:20 GMT-3 to 00:39 GMT-3 on gorgona8, all 60 cells; every pair's baselines
  equal.
- **Hypothesis:** the encoder is small for the task (2 layers, feed-forward 32 against width 128,
  no final LayerNorm on a pre-norm stack; the full-profile winners used 4 to 6 layers). A deeper,
  wider or normed encoder should impute better (T03).
- **Scenarios:** arms L4 (`LAYERS` 4), F256 (`DIM_FEED` 256), LN (`ENCODER_FINAL_NORM layer`),
  ALL (the three), each today's configuration with one change; reference R = E35's K readout.
  Variants credit-g_20nan, credit-g_80nan, kr-vs-kp_40nan, biodeg_60nan, pendigits_20nan; seeds
  42, 7, 13; five folds; 60 cells tagged `experiment=architecture-2026-10-05`.
- **Measures and decision rule:**
  - **Primary:** arm − R on `impute/induced/impute_score`, 15 fold pairs per variant; a verdict
    needs the interval to exclude zero and all three seeds to agree in sign.
  - **Reading:** an arm advances if no variant shows R better and at least one shows the arm
    better; the advancing arm with the most "better" verdicts (tie: most negative mean) goes to a
    21-variant confirmation, pre-registered separately with the user's go-ahead; none advancing
    closes T03.
  - **Secondary:** masked; minutes a cell per arm; means; time.
- **Results (arm − R, induced, 15 fold pairs per variant):** ALL better on 3 (credit-g_80nan
  −0.0057, kr-vs-kp_40nan −0.0120, pendigits −0.0133), worse on none, but credit-g_20nan +0.0133
  [−0.0008, +0.0274] with every seed positive (masked there: R better). F256 better on 1
  (pendigits −0.0116). L4 better on pendigits (−0.0174), worse on credit-g_20nan (+0.0197). LN
  worse on pendigits (+0.0142). Mean over the five: L4 +0.0036, F256 −0.0007, LN +0.0022, ALL
  −0.0020. Cost a cell against R: 1.57x, 1.17x, 0.99x, 1.82x. Wall time 5 h 19 min against about
  5.4 h planned (0.98x).
- **Conclusion:** by the rule fixed in advance, F256 and ALL advance and ALL goes to a 21-variant
  confirmation, pending the user's go-ahead. The gain is concentrated in the largest table
  (pendigits); depth hurts the smallest (credit-g_20nan), where ALL is a near miss, so a
  confirmation under the "no variant worse" rule is at risk on the small tables.
- **Sources:** `docs/tickets/imputation-architecture/01-architecture-screening.md` (Outcome);
  `scripts/experiments/architecture_report.py`.

### E38 · The bigger encoder by table size, on fresh seeds (2026-10-06 – 2026-10-07)

- **Status:** done, all 63 cells: 15 from 14:48 to 21:12 GMT-3 on 2026-10-06, paused at the user's
  request so that ADR 0017 could land, the other 48 from 02:32 to 07:15 GMT-3 on 2026-10-07.
- **Hypothesis:** the bigger encoder (4 layers, feed-forward 256, final LayerNorm), whose E37 gain
  concentrated in pendigits (−4.0%), helps the large tables (10,000 rows or more). The user chose
  in advance a size-dependent default if it holds, so the cost on smaller tables is described.
- **Scenarios:** arm ALL on all 21 variants, seeds 101, 202, 303 (unused by E37); reference R =
  E34's K readout on the same seeds. Groups by rows: large (pendigits, letter, electricity),
  medium (kr-vs-kp, spambase), small (credit-g, vehicle, biodeg, kc2). 63 cells tagged
  `experiment=architecture-large-2026-10-06`.
- **Measures and decision rule:**
  - **Primary:** ALL − R on `impute/induced/impute_score` on the three large variants, 15 fold
    pairs each; a verdict needs the interval to exclude zero and all three seeds to agree in sign.
  - **Reading:** supported if ALL better on at least 2 of the 3 and worse on none (then a
    size-dependent default by ADR, the user decides); refuted if worse on any; mixed otherwise.
  - **Secondary:** per group, verdict counts, mean relative change with an interval, cost; masked;
    time.
- **Results (primary, ALL − R, induced, 15 fold pairs):** pendigits −0.0128 (−3.8%), letter
  −0.0259 (−5.6%), both "ALL better"; electricity +0.0021 (+0.3%), no verdict. Mean relative change
  over the large tables −3.0% [−5.1%, −1.0%]. Cost 1.84x a cell. Medium group (8): −0.2%
  [−0.6%, +0.2%], better on kr-vs-kp_40nan only, worse on none, 1.95x. Small group (10): +1.9%
  [+0.5%, +3.2%], worse on credit-g_20nan, vehicle_20nan, vehicle_60nan and kc2_60nan, better on
  none, 1.77x. Integrity: 63 of 63 pairs. The resumed 48 cells took 4 h 43 min against ~4 h.
- **Conclusion (primary):** supported by the rule fixed in advance; the recommendation is the
  size-dependent default the user chose, bigger encoder on the large tables, with the caveat that
  electricity, the largest, gains nothing at 1.77x the cost. The described cost confirms the size
  dependence: neutral on the medium tables, worse on the small ones, so the size-dependent choice
  keeps today's encoder where the bigger one does not pay. **Decided 2026-10-07:** the user adopted the bigger encoder on
  pendigits_20nan and letter_20nan only, leaving electricity out
  ([ADR 0018](adr/0018-bigger-encoder-on-the-large-tables.md)).
- **Sources:** `docs/tickets/imputation-architecture/02-bigger-encoder-by-table-size.md`;
  `scripts/experiments/architecture_size_report.py`.

### E39 · Re-tuning the promoted files under today's defaults (2026-10-15 – 2026-10-16)

- **Status:** done. Pre-registered in `00766f4` at 23:34 GMT-3 on 2026-10-15. All 35 jobs ran
  from 23:34 GMT-3 on 2026-10-15 to 06:56 GMT-3 on 2026-10-16 (7 h 22 min against 6.5 to 7 h
  planned); none failed.
- **Hypothesis:** the five promoted files (credit-g_40nan, kr-vs-kp_20nan, kr-vs-kp_40nan,
  spambase_20nan, spambase_40nan) carry sampled values chosen on 2026-09-11 under the old
  configuration and the masked objective. The question is whether a fresh reduced search under
  today's defaults (ADRs 0013 to 0015), ranked by the validation gaps (ADR 0008), beats them, and
  whether the files still beat having no file. The prior is a small gain at most: ADR 0005's
  tuning did not beat the defaults.
- **Scenarios:**
  - **Studies:** five, one per file. Each has 40 trials, seed 42, the `reduced` profile and the
    `induced` objective. No promotion.
  - **Arms,** on seeds 101/202/303 with five folds each:
    - **T:** the study's winner, 15 cells;
    - **D:** today's defaults with no file, 15 cells;
    - **F:** the current file, read from E34's K readout.
  - **Tags:** `experiment=retune-2026-10-15`, plus `arm`.
  - **Out of scope:** pendigits_20nan and letter_20nan (a reduced trial would drop ADR 0018's
    encoder).
- **Measures and decision rule:**
  - **Primary:** T − F, D − F and T − D on the induced `impute_score`, 15 fold pairs each. A
    verdict needs the interval to exclude zero and all three seeds to agree in sign.
  - **Recommendation:** an arm qualifies when it beats another arm by verdict and loses to none.
    Applied in order, first match wins:
    1. T qualifies: promote the winner.
    2. D qualifies and beats F: remove the file.
    3. Otherwise: keep F.

    The user decides, by an ADR.
  - **Secondary:** masked contrasts, winners beside the files' values, importances, cost.
- **Results (induced, 15 fold pairs):**

  | variant | F | D | T | T − F | D − F | T − D |
  |---|---|---|---|---|---|---|
  | credit-g_40nan | 0.9662 | 0.9208 | 0.9162 | −0.0501, T better | −0.0454, D better | −0.0046, none |
  | kr-vs-kp_40nan | 0.7626 | 0.7258 | 0.7234 | −0.0392, T better | −0.0368, D better | −0.0024, none |
  | spambase_40nan | 0.9068 | 0.9023 | 0.9019 | −0.0048, none | −0.0044, D better | none |
  | spambase_20nan | 0.8529 | 0.8439 | 0.8535 | none | −0.0091, none | +0.0096, D better |
  | kr-vs-kp_20nan | 0.5866 | 0.5829 | 0.5830 | none | none | none |

  The integrity check passed on 30 of 30 pairs. In the studies, `LR_DECODE` or `DROPOUT` leads the
  importances, and credit-g_40nan's winner moved back toward the defaults (decode learning rate
  1.7e-3 against the file's 8.7e-3).
- **Conclusion:**
  - **By the rule fixed in advance:** promote the winner on credit-g_40nan and kr-vs-kp_40nan,
    remove spambase_40nan's file, and keep the other two.
  - **The broader reading:** the stale files hurt on three variants, and the re-tuning beats the
    defaults nowhere. Where T is promoted, D is equivalent (−0.3% and −0.5%, no verdict), so
    "remove the file" is the decision-equivalent alternative there. ADR 0005's finding (the reduced
    search does not beat the defaults) replicates under today's regime.
  - **Decided 2026-10-16:** the user removed the three files that lose to the defaults
    (credit-g_40nan, kr-vs-kp_40nan, spambase_40nan) and kept the other two
    ([ADR 0019](adr/0019-remove-the-stale-promoted-imputation-files.md)).
- **Sources:** `docs/tickets/imputation-retune/01-retune-promoted-files.md` (Outcome);
  `scripts/experiments/retune_report.py`, `retune_run.py`, `run_retune_queue.sh`.

### E40 · Calibration at 40% missing and above, on fresh seeds (2026-10-16)

- **Status:** done. Pre-registered in `5634858` at 10:55 GMT-3 on 2026-10-16. All 36 cells ran
  from 10:55 to 13:54 GMT-3 (2 h 58 min against 2.5 h planned); none failed.
- **Hypothesis:** the calibration fitted on the validation gaps (KC) helps at 40% missing and
  above, where E34 and E35 never found it worse than K and found it better on 6 variants in both
  seed sets. At 20nan it failed (spambase_20nan, kr-vs-kp_20nan), so the rule leaves those alone.
- **Scenarios:**
  - **Cells:** one run per (variant, seed) of today's default with `--score_calibrated`, so K is
    the headline and KC the calibrated readout, within-run.
  - **Variants:** the 12 at ≥40nan.
  - **Seeds:** 404, 505 and 606, unused by any earlier study; 36 cells.
  - **Tag:** `experiment=calibration-2026-10-16`.
- **Measures and decision rule:**
  - **Primary:** KC − K on the induced `impute_score`, 15 fold pairs per variant. A verdict needs
    the interval to exclude zero and all three seeds to agree in sign.
  - **Reading:**
    - **supported** if KC is better on ≥4 of the 6 named variants (kr-vs-kp_80nan,
      spambase_60nan, spambase_80nan, credit-g_60nan, credit-g_80nan, vehicle_60nan) and K is
      better on none of the 12. Adoption would need a code change and an ADR.
    - **refuted** if K is better on any of the 12;
    - **mixed** otherwise.
  - **Secondary:** counts over all 12, the mean per level, α, how many variants each arm puts
    below the best baseline, and cost.
- **Results (KC − K, induced, 15 within-run fold pairs):**
  - **KC better** on the six named variants:

    | variant | KC − K |
    |---|---|
    | kr-vs-kp_80nan | −0.85% |
    | spambase_60nan | −0.21% |
    | spambase_80nan | −0.55% |
    | credit-g_60nan | −0.62% |
    | credit-g_80nan | −0.39% |
    | vehicle_60nan | −1.27% |

    and also on biodeg_60nan (−0.61%).
  - **No detectable difference** on kr-vs-kp_40nan, kr-vs-kp_60nan, spambase_40nan, credit-g_40nan
    and kc2_60nan.
  - **K better** on none.
  - **By level:** mean KC − K is −0.0009 at 40nan, −0.0037 at 60nan and −0.0059 at 80nan.
  - **Below the best baseline:** 11 of 12 under both arms; credit-g_80nan goes from 1.0112 to
    1.0073.
- **Conclusion:** supported by the rule fixed in advance. The recommendation is the calibration as
  the imputation output at 40% missing or more, by an ADR.
  - Adopting it needs a code change, authorized separately. Today the calibration is only a
    diagnostic readout.
  - **Caveat:** no 40nan variant earns a verdict, so the threshold is safe but idle at 40. A
    threshold of 60, suggested by these data, would need its own check.
- **Sources:** `docs/tickets/imputation-calibration/01-calibration-at-higher-missingness.md`
  (Outcome); `scripts/experiments/calibration_report.py`, `calibration_run.py`,
  `run_calibration_queue.sh`.

### E41 · Linear baselines and the missing per-fold baselines, on the decoder's cells (2026-10-16 – 2026-10-17)

- **Status:** done. Pre-registered at 22:47 GMT-3 on 2026-10-16 (`5278337`), before any arm was
  scored on gorgona8.
- **Hypothesis:** the review's laptop probe (indicative, not pre-registered) found condexp and
  inductive SoftImpute setting the bar on about 7 induced variants by seed means, and SoftImpute
  below the model on kc2_20nan. ICE with the sequential transform never beat the model. Paired fold
  by fold, the kc2_20nan flip may not survive.
- **Scenarios:**
  - **Arms:** condexp, SoftImpute and ICE, with the rules frozen in the ticket (clip to the training
    range; 90% energy share with no p//2 cap; one-hot ICE with the sequential transform); an
    optional `missforest_seq`.
  - **Missing baselines:** lgbm and missForest, recomputed where the fold CSVs lack them.
  - **Cells:** the cell map of the ticket, offline through `recompute_folds`:
    - 101/202/303: E34 K, with E38 ALL on pendigits and letter_20nan and E39 D on the three 40nan
      variants;
    - 42/7/13: E35 K, five variants labelled;
    - 404/505/606: E40.

    162 (variant, seed) pairs.
  - **No store writes.**
- **Measures and decision rule:**
  - **Primary:** each arm − the bar of 5, each arm − K, and K − the strong tier's best (missForest
    and the new arms), on the induced `impute_score`. 15 fold pairs each, with the verdict rule,
    plus equivalence within ±1%.
  - **Reading:** descriptive. The two-tier design (weak = the bar of 5; strong = missForest and the
    new arms) was decided by the user on 2026-10-16 and is written as ADR 0021 after this study.
- **Results:** all 162 pairs ran from 23:06 to 01:26 GMT-3; integrity held to 1e-9.
  - condexp is better than the weak bar on 4 / 4 / 2 variants (seed sets 101/202/303, 42/7/13,
    404/505/606), with spambase_60nan and credit-g_60nan in every set.
  - SoftImpute is better on 1 / 0 / 2 and ICE on 1 / 0 / 1, both on kc2_60nan.
  - An arm is better than K only on credit-g_80nan (condexp, every set), where K is above 1.0.
  - The kc2_20nan flip does not hold paired: SoftImpute − K is +0.0013, no difference.
  - Without its cap, SoftImpute fails worse on spambase (+0.54 at 20nan).
  - K against the strong tier's best: 13/7/1, 8/7/1 and 6/4/2, against 16/3/2, 12/3/1 and 10/1/1
    against the weak bar. The model stays below it on 9 of 9 tables on 101/202/303 (Wilcoxon on
    per-table means, p = 0.0039).
  - missForest's sequential fill flips no model win.
- **Conclusion:** the linear arms matter on a few small numerical or mixed tables at 60nan and
  above, and beat the model only where it already loses to the mean/mode fill. Next is ADR 0021
  (two tiers), then the live family and its backfill.
- **Sources:** `docs/tickets/imputation-protocol/01-linear-baselines.md` (Outcome);
  `docs/plans/2026-10-17-experiment-improvements.md` §2b; `docs/reports/2026-10-17-thesis-table-development.md`.

### E42 · An equal, validation-only tuning budget for the baselines (2026-10-16 – 2026-10-18)

- **Status:** done. Both passes are read: the weak tier on 2026-10-17, missForest on 2026-10-18.
  Pre-registered at 22:47 GMT-3 on 2026-10-16 (`5278337`), before any tuned baseline was scored.
- **Hypothesis:** a declared validation-only budget lowers the bar by about 0.01–0.035 on a few
  variants (review threat 1). The probe's recipe was chosen on test, so the size is unmeasured.
- **Scenarios:**
  - **Grids:** knn k ∈ {5, 10, 20, 50}; 12 configurations each for hgb and lgbm; 4 for missForest;
    a mean-shrinkage α ∈ {0, 0.25, 0.5} at 60nan and 80nan.
  - **Selection:** per fold on the validation rows' own gaps (the signal K uses), with no refit;
    only the chosen configuration is scored on test. Masked-cell selection is the sensitivity
    reading.
  - **Cells:** E41's cell map on 101/202/303 and 404/505/606, plus E44's variants and seeds.
  - **No store writes.**
- **Measures and decision rule:**
  - **Primary:** the tuned bar − the untuned bar, and K − the tuned bar, on the induced
    `impute_score`, 15 fold pairs, with the verdict rule.
  - **Reading:** descriptive. A thesis win needs K to beat both bars (D4); variants whose verdict
    changes are listed.
- **Results (weak tier):** 207 files, from 2026-10-16 23:39 to 2026-10-17 15:43 GMT-3.
  - **The budget:** the tuned bar is better than the untuned bar of 5 on 17 of 21 (101/202/303) and
    9 of 12 (404/505/606), typically by 1–3%, at most 5.7% (kr-vs-kp_60nan). It is worse once
    (kc2_60nan, +2.9%).
  - **K against the tuned bar:** better 13 / none 5 / worse 3, and 7 / 2 / equivalent 1 / 2,
    against 16/3/2 and 10/1/1 for the untuned bar.
  - **Verdict changes:** kr-vs-kp_60nan (better → worse) and kr-vs-kp_80nan (better → none) on
    both sets; kr-vs-kp_20nan and spambase_80nan on one.
  - **Masked selection:** K is better on 14 of 21 and 9 of 12. hgb and lgbm almost never keep
    their current settings.
- **Conclusion:** the budget matters on most variants but moves few verdicts. The all-categorical
  kr-vs-kp is where it catches up with the model. Development wins under D4: 13 of 21 and 7 of 12.
- **The missForest pass** ran from 2026-10-17 22:52 to 2026-10-18 22:21 GMT-3.
  - The tuned missForest beats the live one on 7 of 21, 4 of 12 and 9 of 15 (E44), never worse.
    The gains are at 60–80nan, up to 5.3%, where shrinkage wins.
  - K against the strong tier with missForest tuned: 13/7/1, 5/5/1/1 and 12/1/2, against 13/7/1,
    6/4/2 and 12/1/2 as logged. The only two changes are on 404/505/606.
- **Sources:** `docs/tickets/imputation-protocol/02-baseline-budget.md` (Outcome);
  `scripts/experiments/baseline_budget_run.py`, `baseline_budget_report.py`; plan §2c.

### E43 · A deployable decode checkpoint (2026-10-16 – 2026-10-17)

- **Status:** done. Pre-registered with its code on 2026-10-16 at 22:58 GMT-3 (`9a7e249`). All 27
  cells ran from 22:58 GMT-3 on 2026-10-16 to 01:50 GMT-3 on 2026-10-17; none failed.
- **Hypothesis:** K (ADR 0015) uses the validation gaps' truth, which a deployed model never has.
  Its 80nan wins over the mean/mode fill exist only under it (E34/E35: 0 of 3 under H, 2 of 3
  under K). A criterion that needs no gap truth, M (the fixed validation mask's `impute_score`),
  may recover part of the gain, since K also improves masked cells it never chose on.
- **Scenarios:**
  - **Runs:** one run per cell of today's default with `--score_checkpoints --score_calibrated`.
    K (the headline), H (`loss_checkpoint`), M (`masked_checkpoint`) and KC (`calibrated`) all come
    from one trajectory.
  - **Variants:** the 9 at ≥60nan.
  - **Seeds:** 111/222/333, unused.
  - **Size:** 27 cells, tag `experiment=deployable-checkpoint-2026-10-17`.
  - **Checks before launch:** the runner equals an E40 cell, and a `masked` run equals the M
    readout.
- **Measures and decision rule:**
  - **Primary:** M − H and M − K on the induced `impute_score`, 15 within-run fold pairs, with the
    verdict rule.
  - **Reading, first match wins:**
    1. K better than M on none of the 9: M suffices;
    2. M better than H on ≥2 of the 3 80nan variants and worse on none: M is the deployable
       headline (ADR amending 0015);
    3. otherwise H, and the 80nan wins are labelled oracle-only.

    The default stays K.
- **Results:**
  - M − H: H better on kr-vs-kp_60nan, none on 8.
  - M − K: K better on 4 (kr-vs-kp_60nan, kr-vs-kp_80nan, credit-g_60nan, biodeg_60nan).
  - On the five numerical tables M equals H exactly. The mean squared error on the validation
    mask and M's RMSE ratio rank epochs the same way.
  - At 80nan, K beats the bar on kr-vs-kp and spambase; H and M on none.
  - K − H: K better on 3, worse on none (ADR 0015, a third seed set).
  - KC − K: KC better on 6 of 9, E40's named six (T20, a fourth seed set).
- **Conclusion:** reading 3. H is the deployable headline for claims that must transfer, and the
  80nan wins over the mean/mode fill are oracle-only. The default stays K.
- **Sources:** `docs/tickets/imputation-protocol/03-deployable-checkpoint.md` (Outcome);
  `scripts/experiments/checkpoint_run.py`, `checkpoint_report.py`, `run_checkpoint_queue.sh`.

### E44 · Confirmation on the 15 unused variants (2026-10-17)

- **Status:** done. Pre-registered before the first cell and before E43's outcome was read; read
  once on 2026-10-17.
- **Hypothesis:** the frozen configuration's lead over the bar on the development set (today's
  default on 101/202/303: 16 better, 3 no difference, 2 worse, by the review's rebuild)
  generalises to new draws and levels of the same tables.
- **Scenarios:**
  - **Configuration:** frozen post-E40 (ADRs 0013–0015, 0018 at 20nan only, 0019), with no
    inheritance at 40–80nan.
  - **Readouts:** K headline, H and M (`--score_checkpoints`), KC (`--score_calibrated`), on one
    trajectory per run.
  - **Variants:** pendigits, letter and electricity at 40/60/80nan; vehicle, biodeg and kc2 at
    40/80nan.
  - **Seeds and splits:** 707/808/909; `StratifiedKFold`, 5 folds; 45 cells, tag
    `experiment=confirmation-2026-10-17`.
  - **Opponents:** the bar of 5 and missForest live; E42's tuned bar and E41's strong tier
    offline on the same folds.
- **Measures and decision rule:**
  - **Primary:** K − the opponents, 15 fold pairs, with the verdict rule and ±1% equivalence.
  - **Win and loss (D4):** a win is better than both the bar of 5 and the tuned bar; a loss is
    worse than either.
  - **Reading:** supported if wins ≥ 8 and losses ≤ 2; refuted if losses ≥ 5 or wins ≤ 4; mixed
    otherwise.
  - **Secondary:** every opponent's tally; 80nan apart; the Wilcoxon over tables (secondary here);
    K/H/M; T20's threshold; the metric panel; context-free rows; twins.
- **Results:** 45 of 45 cells ran from 01:51 to 10:24 GMT-3.
  - **Reading: mixed.** 9 wins (pendigits and letter at 40/60nan, pendigits_80nan, vehicle_40nan,
    biodeg_40nan, kc2_40nan, kc2_80nan) and 3 losses: electricity_40nan, electricity_60nan, and
    letter_80nan against the tuned bar by +0.0018.
  - **Tallies of K:** against the bar of 5, 11/3/1; against the tuned bar, 9/3/3; against
    missForest and the strong tier, 12/1/2. Across tables, 5 of 6 are below the bar (p = 0.062).
  - **At 80nan:** 4/2/0 against the bar, 2/3/1 against the tuned bar.
  - **Deployability:** H against the bar is 11 better, 2 no difference, 1 equivalent, 1 worse; K
    beats H on 5, never worse.
  - **T20:** KC − K is better on 8, worse on none, including pendigits_40nan and letter_40nan, so
    threshold 40 is supported.
- **Conclusion:** the lead generalises on the large tables and at 40nan. electricity is the table
  where the model loses, now at three levels. At 80nan the lead mostly ties the tuned bar.
  - **Offline readings (added 15:45 GMT-3):** the ratio metrics never disagree with
    `impute_score`.
  - The only disagreements are distributional: abs_bias at 80nan (and letter_60nan), and on
    letter_80nan and pendigits_80nan fills more shrunk than the boosters' (dispersion,
    Wasserstein).
  - kc2's wins come from the non-twin cells; the model loses to knn on the twins.
  - Dropping the context-free cells changes no verdict.
- **Decided by the user (2026-10-17, about 22:45 GMT-3):**
  - the thesis's confirmation statement, as in the ticket;
  - electricity is a stated limit, with a bounded investigation later (T29);
  - T20 is revived: the calibration becomes the default at 40% missing and above (ADR 0027).
- **Amended by the user's decision (2026-11-30 15:22 GMT-3):** `biodeg` is a confirmation table, whole. Levels of one table
  on both sides still leak, so from this date nothing is tuned, chosen or developed on `biodeg`, every variant
  and both tasks. Prospective only: its 20 and 60nan levels were development variants. The reads above stand
  (the ticket's amendment).
  - **Correction (2026-11-30 15:24 GMT-3):** the stated reason for the pick was too strong. `biodeg_60nan` was a screening
    variant of E37 and E38 tested the bigger encoder on `biodeg` as on all 21 development variants; `kc2` is the
    less used of the two. The pick rests on size and twin cells, and costs development the off-MCAR dial.
  - **2026-11-30 18:17 GMT-3:** the rule and E44's splits are now ADR 0026 (`docs/adr/0026-the-confirmation-protocol-and-its-splits.md`),
    written on the user's request.
- **Sources:** `docs/tickets/imputation-protocol/04-confirmation.md` (Outcome);
  `scripts/experiments/confirmation_run.py`, `confirmation_report.py`, `run_confirmation_queue.sh`.

### E45 · MNAR smoke family (2026-10-17)

- **Status:** done. Pre-registered before the first cell; it ran after E44 on the same queues,
  from 10:24 to 11:29 GMT-3, before the 12:00 GMT-3 cutoff.
- **Hypothesis:** this is a smoke test of the MNAR machinery, read descriptively. Does the model's
  lead over the bar survive value-dependent missingness? And does the untied `[NULL]`/`[MASK]` arm
  gain under MNAR (t2's positive control)?
- **Scenarios:**
  - **Data:** `datasets/generate_mnar.py` (seed 1060) hides every column's MCAR count of cells
    with weights Phi(0.5 z), on biodeg, kc2 and vehicle at 60nan.
  - **Arms:** G (default, `--score_checkpoints`; H read) and Mx (`[NULL]` gaps, loss checkpoint,
    column-wise scoring).
  - **Cells:** MNAR and MCAR variants, seeds 42/7/13: 36 cells, tag
    `experiment=mnar-smoke-2026-10-17`.
  - **Integrity:** G on MCAR must equal E35. Its smoke cell did, exactly.
- **Measures and decision rule:**
  - **Readings:** G's H against the bar, missForest and the strong tier, per mechanism; the
    mechanism effect (MNAR − MCAR); K − H under MNAR against MCAR; t2 (Mx column-wise − G's H).
    All fold-paired, with the verdict rule. Signed bias offline.
  - **Rule:** descriptive. Go for the full family if all cells finish and the integrity check
    holds.
- **Results:** 36 of 36 cells; G on MCAR equals E35 on all 9 cells (largest difference 0).
  - **Reading: go for the full family.**
  - **G's H against the bar under MNAR:** better on all three tables (biodeg −0.017, kc2 −0.116,
    vehicle −0.040). Against missForest: worse on biodeg (+0.020), no difference on kc2 and
    vehicle.
  - **The mechanism effect** ((H − bar), MNAR minus MCAR): worse on biodeg (+0.081), no verdict on
    kc2 and vehicle.
  - **The oracle's optimism** (K − H, MNAR minus MCAR): no verdict on any table.
  - **t2:** Mx column-wise is worse than G's H under both mechanisms on biodeg and vehicle; its
    deficit shrinks under MNAR on biodeg only (−0.011).
- **Conclusion:** the machinery works and the lead survives value-dependent missingness on these
  three tables; biodeg is where MNAR costs the model, so it is the table for the tilt dial.
  - **The signed bias per column (read 2026-10-19):** every imputer falls further below the
    hidden values under MNAR. The model's bias moves least of 10 methods on all three pairs.
- **Sources:** `docs/tickets/imputation-protocol/05-mnar-smoke.md` (Outcome);
  `scripts/experiments/mnar_smoke_run.py`, `mnar_smoke_report.py`, `run_mnar_smoke_queue.sh`;
  `datasets/generate_mnar.py`.

### E46 · The full MNAR family (2026-10-17)

- **Status:** done. Pre-registered before the first cell, after E45's rule read "go for the full
  family" and on the user's request; it ran from 14:38 to 18:11 GMT-3.
- **Hypothesis:** the model's lead over the weak bar survives value-dependent missingness on a
  larger table (spambase at 60nan) and at a lighter rung (biodeg, kc2 and vehicle at 20nan); on
  biodeg at 60nan, its cost grows with the tilt's strength.
- **Scenarios:**
  - **Data:** `datasets/generate_mnar.py` (seed 1060), now with `--slope`. Seven new files: the four
    `_probit_` pairs at slope 0.5, and biodeg_60nan at slopes 0.25, 1.0 and 2.0. All checks passed,
    except that 3 heavy-tailed kc2 columns barely tilt at 20nan, so kc2_20nan is a weak tilt.
  - **Arms:** E45's G (H read) and Mx (column-wise), tag `experiment=mnar-family-2026-10-17`.
  - **Cells:** 48 on the new pairs (both mechanisms) and 18 on the dial; seeds 42/7/13; 66 cells in
    all, about 3.7 h on 4 queues. The dial's slope 0.5 and its MCAR control are E45's cells.
  - **Integrity:** G on the four MCAR controls must equal E35 fold by fold.
- **Measures and decision rule:**
  - **Primary:** G's H against the weak bar under MNAR on the 4 new pairs. Supported if better on
    ≥3 and worse on none; refuted if worse on ≥2 or better on ≤1; mixed otherwise.
  - **Dial:** dose-response if the mechanism effect's mean rises strictly over slopes
    0.25/0.5/1.0/2.0 and is "worse" at 2.0; separately, whether H still beats the bar at 2.0.
  - **Descriptive:** missForest (the strong tier is missForest alone, before ADR 0021's merge), the
    oracle's optimism, t2, and the rung (20nan beside 60nan).
- **Results:** 66 of 66 cells. G on the MCAR controls equals E35 on all 12 (largest difference 0).
  - **Primary: supported.** Under MNAR, H is better than the weak bar on all 4 new pairs
    (spambase_60 −0.014, biodeg_20 −0.035, kc2_20 −0.094, vehicle_20 −0.077).
  - **Mechanism effect:** worse on spambase (+0.026), none on biodeg_20 and vehicle_20, better on
    kc2_20 (the weak-tilt pair). On biodeg it grows from 20nan to 60nan (+0.078).
  - **Dial: dose-response "no".** The effect is +0.083, +0.081, +0.096 and +0.103 at slopes 0.25,
    0.5, 1.0 and 2.0: flat, then rising. H against the bar: better, better, none, worse.
    Against missForest the model improves with the slope (worse to better).
  - **The oracle's optimism:** no verdict anywhere.
  - **t2:** Mx's deficit shrinks with the tilt on biodeg, and Mx beats G at slope 2.0 (−0.006).
    No verdict on the new pairs, except kc2_20 (worse).
- **Conclusion:** the lead survives MNAR on 7 of 7 pairs (E45 and E46). It shrinks on spambase and
  on biodeg at 60nan, and is lost only at biodeg's steepest tilt.
  - **Signed bias (read 2026-10-19):** under MNAR every imputer under-predicts, and the model's
    bias moves least of 10 methods on 9 of 10 pairs (2nd at slope 0.25). Its fills are K's.
- **Sources:** `docs/tickets/imputation-protocol/06-mnar-family.md` (Outcome);
  `scripts/experiments/mnar_family_run.py`, `mnar_family_report.py`, `run_mnar_family_queue.sh`;
  `datasets/generate_mnar.py`.

### E47 · A deployable calibration (2026-10-18 – 2026-10-19)

- **Status:** done. Pre-registered before the first cell, with the user's agreement (2026-10-18),
  as T20's follow-up after ADR 0027; it ran from 23:07 to 01:37 GMT-3.
- **Hypothesis:** a calibration fitted on the fixed validation mask's cells (observed, so a
  deployed model can fit it), applied to H, keeps part of KC's gain without needing the validation
  gaps' truth.
- **Scenarios:**
  - **Arm:** one per cell, on one trajectory: H headline (`--decode_checkpoint loss`,
    `--decode_calibration none`), plus the readouts HC_m (`--score_masked_calibration`, new and
    off by default), HC_g, K and KC.
  - **Cells:** E40's 12 variants at 40nan and above, seeds 404/505/606; 36 cells, tag
    `experiment=deployable-calibration-2026-10-18`.
  - **Integrity:** K and KC must equal E40's cells.
- **Measures and decision rule:**
  - **Primary:** HC_m − H on the induced `impute_score`, with the verdict rule and the 1% SESOI.
    Supported if better on at least 4 of E40's 6 named variants and worse on none of the 12;
    refuted if worse on at least 2 or better on at most 1 named; mixed otherwise.
  - **Secondary (descriptive):** HC_g − H and the share of its gain HC_m keeps; the masked
    population; HC_m − K; the bars; α and the fit's cell counts.
  - **Supported** leads to a proposed ADR amending 0027; otherwise 0027 stands.
- **Results:** 36 of 36 cells; K and KC equal E40's on all 12 variants.
  - **Primary: supported.** HC_m is better than H on 4 of the 6 named variants (spambase_80nan,
    credit-g_60nan, credit-g_80nan, vehicle_60nan) and on biodeg_60nan. It is worse on none and
    equivalent on 7.
  - **Small:** −0.0004 to −0.0032 (at most 0.4% of H). It keeps 3–29% of HC_g's gain on the
    named variants.
  - **kr-vs-kp at 60/80nan is unchanged:** no categorical column has the 30 fit cells.
  - **α:** 0.84–0.99 for the masked fit, against 0.53–0.93 for the gaps' fit. HC_m stays below K
    on four variants.
- **Conclusion:** a deployable calibration helps, but little. The validation mask has too few
  cells for the fit. The seeds decided E40, so any ADR would need fresh seeds first.
  - **Decided by the user (2026-10-19):** stop. KC is reported as an oracle readout, with HC_m's
    small deployable gain stated.
- **Sources:** `docs/tickets/imputation-calibration/02-deployable-calibration.md` (Outcome);
  `scripts/experiments/deployable_calibration_run.py`, `deployable_calibration_report.py`,
  `run_deployable_calibration_queue.sh`.

### E48 · MaCoDE as an external deep baseline (2026-10-19)

- **Status:** done. Pre-registered before the first scored cell, on the user's go (2026-10-19); it
  ran from 07:57 to 18:58 GMT-3, off-store.
- **Hypothesis:** TRIDENT's lead over the classical baselines holds against the nearest deep prior
  art, MaCoDE: a masked transformer over quantile bins, with no `[NULL]`/`[MASK]` split and no
  pre-training stage.
- **Scenarios:**
  - **Code:** `src/training/macode.py`, vendored from commit 8867879 (MIT) with an inductive
    wrapper, the bins fix, one-type tables, the paper's settings, its own random streams and a
    posterior-mean fill. It is untuned, and TRIDENT was tuned on the development set.
  - **Cells:** the development set at 101/202/303 (63 pairs) and E44's 15 variants at 707/808/909
    (45 pairs), 540 fits, off-store (`scripts/experiments/macode_run.py`).
- **Measures and decision rule:**
  - **Primary:** K − MaCoDE per variant, tallied per set.
  - **Secondary:** MaCoDE against the strong tier's best, the bar and the tuned bar; K against the
    best of all; the fit time.
  - **Descriptive on development.** If MaCoDE beats the strong tier's best on at least 5 of 15
    confirmation variants, propose by ADR that it join the strong tier offline; otherwise it is an
    external deep baseline only. No default changes.
- **Results:** 108 of 108 pairs.
  - **K − MaCoDE:** better 20 / none 1 on the development set and 14 / 1 on the confirmation set;
    worse on none.
  - **MaCoDE − strong:** better 5 / worse 16 on the development set and 4 / 1 / 10 on the
    confirmation set. It is strong on kr-vs-kp, letter, electricity and spambase_40nan, and weak
    (below the weak bar) on credit-g, vehicle, biodeg, kc2 and pendigits.
  - **K − best of all,** MaCoDE included: unchanged, 13/6/2 and 10/2/3.
- **Conclusion:** the nearest deep prior art does not change any of TRIDENT's verdicts. By the rule
  it stays an external deep baseline (4 of 15 confirmation variants, fewer than 5). MaCoDE ran
  untuned at the paper's settings.
- **Sources:** `docs/tickets/imputation-protocol/07-macode.md` (Outcome); `src/training/macode.py`;
  `scripts/experiments/macode_run.py`, `macode_report.py`.

### E49 · D1 of T28: the decode curves, pre-trained against not (2026-10-19)

- **Status:** done. Pre-registered before any curve was read, on the user's request (2026-10-19).
- **Hypothesis (H3 of T28's report):** the decode stage erases pre-training's head start
  (washout).
- **Scenarios:**
  - **Data:** each parent's `cv/decode/val_loss/mean` per epoch, from E24, E25 and E26. No GPU and
    no new run.
  - **Pairs:** A, N and V against B (150 decode epochs), and M against C (450), by variant and
    seed.
- **Measures and decision rule:**
  - **Measures:** the relative gap at epochs 0, 10 and 50, the catch-up epoch and the gap at the
    minima.
  - **Reading per variant and arm:** real transfer if the gap at the minima is at least +1% on
    every seed; washout if not, and the head start at epoch 0 is at least +1% on every seed;
    nothing usable if the head start is below +1% on every seed; mixed otherwise.
  - **Limit:** it is the decode loss, not `impute_score`.
- **Results:** 48 pairs.
  - **pendigits_20nan:** normalised pre-training gives a +58% head start at epoch 0. It lasts
    through 150 decode epochs (N and V: real transfer). At 450, the arm without pre-training
    catches up by about epoch 185 (M − C: washout, −0.5% at the minima).
  - **kr-vs-kp_40nan:** M − C is real transfer (+2.5% at the minima).
  - **credit-g:** mixed.
  - **The shipped objective (A)** hurts pendigits from epoch 0.
- **Conclusion:** H3 holds on pendigits, and kr-vs-kp keeps a real gain. The next lever is a
  frozen-encoder start or a lower encoder learning rate in the decode stage (T28 §5), before T13.
  D3 would locate kr-vs-kp's gain. This is the decode loss, not `impute_score`.
- **Sources:** `docs/tickets/imputation-pretraining/08-decode-curves.md` (Outcome);
  `scripts/experiments/decode_curves_report.py`.

### E50 · The decode stage's levers against washing out the encoder (2026-10-19 – 10-20)

- **Status:** done 2026-10-20. Pre-registered before the first cell, after E49 and with the
  user's agreement (2026-10-19).
- **Hypothesis (T28, H3):** holding the pre-trained encoder fixed for the first decode epochs, or
  giving it a lower learning rate, keeps what pre-training gave pendigits and improves its
  `impute_score`, without costing kr-vs-kp.
- **Scenarios:**
  - **Code:** `--decode_freeze_epochs` and `--decode_encoder_lr_scale`, with defaults 0 and 1.0,
    their tags, and a dry-run tag backfill. The fixtures are unchanged.
  - **Arms:** G (today's default), F100 (heads only for 100 of 450 decode epochs), L10 (encoder
    LR ×0.1) and C0 (no pre-training), all with `--score_checkpoints`.
  - **Cells:** pendigits_20nan and kr-vs-kp_40nan, seeds 101/202/303; 24 cells, tag
    `experiment=encoder-levers-2026-10-19`.
  - **Integrity:** G equals E38 ALL and E39 D.
- **Measures and decision rule:**
  - **Primary:** F100 − G and L10 − G on K, induced.
  - **Rule:** supported if a lever is better on pendigits and not worse on kr-vs-kp; refuted if
    neither is better on pendigits; mixed otherwise.
  - **Secondary:** H, masked, C0 − G, and the decode-loss minima.
  - **Supported** leads to a 21-variant screening; no default changes.
- **Results:** 24 of 24 cells; integrity passed (G equals E38 ALL and E39 D, difference 0).
  - **F100 − G:** pendigits +0.0109 (+3.4%) worse; kr-vs-kp +0.0016, no difference.
  - **L10 − G:** pendigits +0.0371 (+11.6%) worse; kr-vs-kp +0.0322 (+4.4%) worse.
  - **C0 − G:** pendigits +0.0038 (+1.2%) worse on K and H; kr-vs-kp equivalent on K.
  - **Decode-loss minima:** both levers above G on both variants.
- **Conclusion:** refuted. The decode stage needs the encoder to move at full rate from the
  start. The washout levers are closed, and their flags stay at 0 and 1.0. T28 moves to D2 and
  D3. Under today's default, pre-training still leaves pendigits 1.2% better at K and gives
  kr-vs-kp_40nan nothing. Development seeds.
- **Sources:** `docs/tickets/imputation-pretraining/09-encoder-levers.md` (Outcome);
  `scripts/experiments/encoder_levers_run.py`, `encoder_levers_report.py`,
  `run_encoder_levers_queue.sh`.

### E51 · Today's default on fresh seeds at 20nan (2026-10-20)

- **Status:** done 2026-10-20. Pre-registered before the first GPU cell, on the user's request to use
  the idle GPU until 08:00 GMT-3 on 2026-10-20 for the variants not run under today's defaults for
  longest (2026-10-19).
- **Hypothesis:** today's default keeps its earlier calls against the bar on the nine `_20nan`
  variants on a seed set it has never seen. Their latest default runs are from 10-03 to 10-06.
- **Scenarios:**
  - **Cells:** electricity, letter, pendigits, spambase, kr-vs-kp, biodeg, credit-g, vehicle and kc2
    at 20nan × seeds 1001/2002/3003 (unused). 27 cells, tag `experiment=default-refresh-2026-10-20`.
  - **The configuration:** today's default as a default run reads it, with `--score_checkpoints`
    and `--score_calibrated`; the strong tier live.
  - **Running it:** the baseline cache warmed on the CPU first. Four GPU queues start as E50's end.
    No cell starts unless it can end by 08:00 GMT-3.
  - **Integrity:** kc2_20nan s42 with `--no-mlflow` equals E35 fold by fold.
- **Measures and decision rule:**
  - **Primary:** K − bar, induced, 15 fold pairs, compared with the calls on 101/202/303 and
    42/7/13.
  - **Rule:** holds if no variant reverses (better ↔ worse); drifts otherwise, each reversal
    listed and ticketed. No default changes.
  - **Secondary:** K − strong (live), missForest, best of all, per-type bar; H − bar, M − bar,
    K − H, K − M, KC − K.
- **Results:** 27 of 27 cells, 01:14 to 06:35 GMT-3.
  - **K − bar:** better 7, no difference 1 (kc2), worse 1 (electricity, −2.3% of K), with no
    reversal.
    - Two changes short of a reversal, each matching the other earlier set: electricity none →
      worse, spambase none → better.
  - **K − strong (live):** better 6, no difference 3, worse 0. credit-g moves from no difference to
    better.
  - **H − bar:** the same calls as K − bar.
  - **KC − K:** better on letter (−2.1%) and pendigits (−2.8%), against about −0.4% on E34 and E35's
    old encoder; worse on spambase (+0.6%).
- **Conclusion:** holds. Today's default keeps its 20nan calls on an unseen seed set. Whether the
  threshold for the two bigger-encoder variants should move is the user's call (T20); no default
  changes.
- **Sources:** `docs/tickets/imputation-protocol/08-default-refresh.md` (Outcome);
  `scripts/experiments/default_refresh_run.py`, `default_refresh_report.py`,
  `run_default_refresh_queue.sh`.

### E52 · T28's D3: a frozen encoder, pre-trained against random (2026-10-20)

- **Status:** done 2026-10-20. Pre-registered before the first cell, on the user's go for T28's
  D2 and D3 (2026-10-20).
- **Hypothesis (T28, H1 against H3):** today's normalised pre-training leaves a representation that
  heads alone can decode better than they decode a never-trained encoder.
- **Scenarios:**
  - **Arms:** FN (pre-trained, encoder frozen for the whole decode budget), FA (the same after the
    shipped objective), FR (`EPOCHS_PRE 0`, frozen) and C0 (a full decode without pre-training, on
    credit-g; E50's on the other two). G is read from E50 and the development runs.
  - **Cells:** pendigits_20nan, kr-vs-kp_40nan, credit-g_20nan and credit-g_80nan, seeds
    101/202/303; 42 cells, tag `experiment=frozen-encoder-2026-10-20`.
  - **Code:** none in `src/`; E50's freeze flag at the decode budget. A `--check-frozen` smoke shows
    the encoder bit-identical after decoding.
- **Measures and decision rule:**
  - **Primary:** FN − FR on K, induced, per variant.
  - **Rule:** usable if FN is better on 3 or more variants; nothing usable if on none; mixed
    otherwise.
  - **Secondary:** FA − FR, FN − FA, FN − G, FR − C0 and C0 − G, also on H and masked.
  - **With D2 (E53):** the decision table in the ticket, fixed now. No default changes.
- **Results:** 42 of 42 cells, 19:21 to 22:19 GMT-3.
  - **FN − FR on K:** pendigits −0.4392 (−53%), kr-vs-kp −0.1574 (−16%), credit-g_20nan −0.8%
    (no difference), credit-g_80nan −0.2% (equivalent).
  - **FA:** below FN everywhere it differs, and worse than random on kr-vs-kp (+4.1%) and
    credit-g_20nan (+2.6%).
  - **FN − G:** +21% on pendigits, +10% on kr-vs-kp and on credit-g_20nan.
  - **C0 − G:** +1.2%, equivalent, +1.7% and +0.6%.
- **Conclusion:** mixed (2 of 4). The representation is real on pendigits and kr-vs-kp, and the
  full decode learns one as good from scratch. With E53 (no collapse, value information present,
  `BATCH 64` moves credit-g's probe), the decision table's last row applies: T12 first, with a
  batch arm, for the user to decide. No default changes. Development seeds.
- **Sources:** `docs/tickets/imputation-pretraining/10-frozen-encoder.md` (Outcome);
  `scripts/experiments/frozen_encoder_run.py`, `frozen_encoder_report.py`,
  `run_frozen_encoder_queue.sh`.

### E53 · T28's D2: collapse and linear probes on pre-training, and the encoder's drift (2026-10-20)

- **Status:** done 2026-10-20. Pre-registered before the first study cell, with E52 (2026-10-20).
- **Hypotheses (T28):**
  - **H1:** under N the stage collapses onto the column-constant part of its target.
  - **H2:** the encoder learns nothing linearly decodable about the hidden value.
  - **H5:** a lower `LR_PRE` or a smaller batch changes either.
- **Scenarios:**
  - **Cells:** probe cells on the first fold: N and A on credit-g_20nan, kr-vs-kp_40nan and
    pendigits_20nan; N_lr4 and N_b64 on credit-g_20nan; seeds 101/202/303 (24, CPU). Drift cells:
    N and the Xavier start, then today's decode, on E52's four variants at seed 101 (8, GPU).
  - **Code:** `scripts/experiments/pretrain_probe.py` watches `train_pretrainer` through its
    tracker with every random stream restored. `fidelity`: identical validation losses. Offline;
    nothing is written to the store.
- **Measures and decision rule:**
  - **Measures:** E04's NMSE, centred cosine and within-column share (also of the raw target);
    effective ranks; linear probes from the transformer's output to the hidden value (1.0 = no
    information); CKA and relative weight change across the decode stage.
  - **Rule:** N collapsing if collapse (share falls, |cos| < 2 SE, NMSE ≥ 1, all seeds) on 2 or
    more of 3 tables. Value information if the probe gains more than 1% with seed agreement on 2
    or more of 3. H5 if N_lr4 or N_b64 moves a call or the probe by more than 1%.
  - **Then:** E52's decision table. No default changes.
- **Results:** 24 probe cells and 8 drift cells.
  - **Collapse under N:** none. pendigits' within-column share rises from 0.10 to 0.30 (NMSE 0.29).
    credit-g's share falls 14% with a negative centred cosine (−4.6 to −16.7 SE).
  - **Probes, start to end:** pendigits 0.787 → 0.506 (+35.8%), kr-vs-kp 0.954 → 0.882 (+7.5%),
    credit-g +1.0% with one seed worse (absent).
  - **H5:** `LR_PRE` ÷ 4 does not move; `BATCH 64` moves credit-g's probe by −0.016.
  - **A:** erodes its target 40–55% (E04) and its probes gain less than N's.
  - **Drift:** the decode keeps a CKA of 0.40 (pendigits) and 0.60 (kr-vs-kp) with N's start,
    0.03 and 0.53 with random. On those two tables both starts end at about the same score.
- **Conclusion:** no collapse, value information present; washout (H3) is the mechanism. With
  E52, the decision table's last row applies: T12 first with a `BATCH 64` arm, for the user to
  decide. No default changes. Development seeds.
- **Sources:** `docs/tickets/imputation-pretraining/11-collapse-probes.md` (Outcome);
  `scripts/experiments/pretrain_probe.py`.

### E54 · T29's test: is the boosters' lead on electricity carried by `date` as a key? (2026-10-20)

- **Status:** done 2026-10-20. Pre-registered before any subset was computed, after T29's
  report (2026-10-20).
- **Hypothesis:** hgb and lgbm beat the model on electricity by looking values up by `date`, a
  933-level key (48 rows per date, `day` constant within it). The model reads `date` as one scalar.
- **Scenarios:**
  - **Runs:** E51's electricity_20nan (seeds 1001/2002/3003) and E44's 40/60/80nan (707/808/909).
  - **Fills:** the model's from the fold ledgers; hgb and lgbm refitted on the same folds.
    Integrity: the full-cell scores equal the runs' to 1e-9.
  - **Subsets:** the seven non-date columns' cells, split by whether the row's `date` is observed;
    secondary splits for `day`, `nswdemand` and the constant regime.
- **Measures and decision rule:**
  - **Primary:** K − bar (the run's own booster) on each side, 15 fold pairs, 1% SESOI, at 20 and
    60nan.
  - **Rule:** supported if the date-observed side is worse and the date-missing side not worse at
    both; refuted if the date-missing side is also worse at both; mixed otherwise.
  - **Then:** supported → the limit is stated with its mechanism, and any model-side fix is an ADR
    for the user. Otherwise the limit is stated as is. No default changes.
- **Results:** 12 of 12 cells; integrity passed on all 60 folds.
  - **Date observed:** K − bar worse at every rate: +0.0252, +0.0253, +0.0334 and +0.0546 at 20,
    40, 60 and 80nan.
  - **Date missing:** never worse: −0.0341 (better), +0.0542 (no difference), −0.0016 (no
    difference), −0.0127 (better).
  - **`day`:** +0.13 to +0.05 with the date, no difference or better without it.
  - **The regime split** does not separate the two sides consistently.
- **Conclusion:** supported. The boosters look values up by `date`, a 933-level key; without it,
  the model is the better imputer. The thesis states the limit with this mechanism. A model-side
  response is an ADR for the user. T29 closes; no default changes.
- **Sources:** `docs/tickets/imputation-protocol/09-electricity.md` (Outcome);
  `docs/reports/2026-10-20-t29-electricity.md`; `scripts/experiments/electricity_report.py`,
  `electricity_split.py`.

### E55 · TabPFN v2 as an external foundation-model baseline (2026-10-21)

- **Status:** done 2026-10-21 (01:00–03:48 GMT-3, 108 of 108 pairs). Pre-registered before the
  first scored cell, on the user's go (2026-10-20).
- **Hypothesis:** none directional. TabPFN v2 is the foundation-model baseline a reader will ask
  about. The question is how K compares, and whether it beats the strong tier often enough to
  join it.
- **Scenarios:**
  - **Code:** the optional extra `tabpfn==9.2.0` (lock: additions only) and
    `src/training/tabpfn_baseline.py`, a column-wise wrapper over v2's checkpoints (10,000-row
    context, 8 estimators).
  - **Cells:** E48's: E44's confirmation set (15 variants × 707/808/909) first, then the
    development set (21 × 101/202/303); 108 pairs.
  - **Running it:** offline, two GPU lanes from 01:00 GMT-3. No pair starts unless it can end by
    08:00; incomplete variants are not read.
- **Measures and decision rule:**
  - **Primary:** K − TabPFN per variant, 15 fold pairs, 1% SESOI.
  - **Secondary:** TabPFN − strong, − bar, − tuned bar; K − best of all; fit time.
  - **Rule (E48's):** TabPFN joins the strong tier (an ADR for the user) only if it is better than
    the strong tier's best on 5 or more of 15 confirmation variants; otherwise an external
    baseline. No default changes.
- **Results:**
  - **TabPFN − strong:** better on 11 of 15 confirmation variants, worse on none (development 11,
    5 and 1 equivalent, 4).
  - **TabPFN − bar:** better on 13 of 15.
  - **K − TabPFN:**
    - confirmation: better 6, no difference 4, worse 5;
    - development: better 8, no difference 6, worse 7;
    - confirmation 40/60nan: never worse;
    - confirmation 80nan: worse on 5 of 6.
  - **K beats TabPFN** on spambase, letter, pendigits and biodeg below 80nan. TabPFN wins on
    kr-vs-kp and credit-g at 40nan and above.
- **Conclusion:** TabPFN is the strongest baseline so far. By the rule, propose it for the strong
  tier (an ADR amending 0021, the user's decision). K's lead holds at 20–60nan on most tables and
  fails at 80nan. No default changes.
- **Sources:** `docs/tickets/imputation-protocol/10-tabpfn.md` (Outcome); `src/training/tabpfn_baseline.py`;
  `scripts/experiments/tabpfn_run.py`, `tabpfn_report.py`, `run_tabpfn_lanes.py`.

### E56 · ADR 0025's panel on K against TabPFN, confirmation set (2026-10-21)

- **Status:** done 2026-10-21 (03:53–04:53 GMT-3, 45 of 45). Pre-registered before the first
  cell, the panel check ADR 0025 asks for behind E55's new claim.
- **Hypothesis:** none. The check is whether K − TabPFN's `impute_score` calls hold in the
  per-kind ratios.
- **Scenarios:**
  - **Cells:** E44's 15 confirmation variants × 707/808/909. The model's fills come from the
    ledgers; TabPFN is refitted on the same folds.
  - **Code:** `metric_panel.py --fitters tabpfn` and `metric_panel_report.py --opponent tabpfn`,
    with the defaults unchanged.
  - **Running it:** two GPU lanes; no pair starts after 07:30 GMT-3.
- **Measures and decision rule:** ADR 0025's reading.
  - A call stands where the per-kind ratios agree, and disagreements are listed.
  - Distributional metrics are caveats.
  - No decision follows here.
- **Results:**
  - **Integrity:** the model's fold values equal the runs' K; TabPFN's equal E55's to 3.6e-4.
  - **RMSE ratio:** agrees with `impute_score` on all 15 variants.
  - **MAE:** reverses K's wins on biodeg_40nan and pendigits_40nan.
  - **electricity_80nan:** worse on the numbers, better on `day`.
  - **Dispersion:** K better on 14 of 15; Wasserstein better on 11.
- **Conclusion:** E55's calls stand for point accuracy. TabPFN's 80nan wins come with fills more
  shrunk than K's, a caveat under ADR 0025 decision 4. It is reported with E55's proposal; no
  decision here.
- **Sources:** `docs/tickets/imputation-protocol/11-tabpfn-panel.md` (Outcome);
  `scripts/experiments/metric_panel.py`, `metric_panel_report.py`.

### E57 · The default output against TabPFN: KC and H (2026-10-21)

- **Status:** done 2026-10-21. Pre-registered before the reading ran.
- **Hypothesis:** none directional. KC is the default output at 40nan and above (ADR 0027), and
  E55 read K.
- **Scenarios:** E44's 15 confirmation variants (707/808/909) with their logged KC and H. The
  development variants at 40nan and above are read where their runs have KC.
- **Measures and decision rule:** KC − TabPFN and H − TabPFN beside K − TabPFN, 15 fold pairs,
  1% SESOI; the calls that change from K to KC are listed. Descriptive; ADR 0028 stands.
- **Results:**
  - **KC − TabPFN (confirmation):** better 6, no difference 4, equivalent 1, worse 4. The losses
    are pendigits, electricity, vehicle and biodeg at 80nan.
  - **The one change from K:** letter_80nan (worse → equivalent).
  - **Calibration narrows the 80nan gaps** by up to half (vehicle +0.053 → +0.032).
  - **H − TabPFN:** better 5, no difference 5, worse 5.
- **Conclusion:** the thesis states KC − TabPFN: the default output never loses to TabPFN at 40–60nan
  and loses on 4 of 6 at 80nan.
- **Sources:** `docs/tickets/imputation-protocol/12-default-output-vs-tabpfn.md` (Outcome);
  `scripts/experiments/tabpfn_report.py`.

### E58 · The strong tier with TabPFN on the seed sets E55 did not cover (2026-10-21)

- **Status:** done 2026-10-21 (10:06–14:07 GMT-3, 156 of 156). Pre-registered before the first
  cell, on the user's go.
- **Hypothesis:** none. ADR 0028's strong tier is read on every seed set the thesis uses.
- **Scenarios:** TabPFN v2 offline, as in E55, on 156 pairs:
  - 21 development variants × 42/7/13;
  - E40's 12 × 404/505/606;
  - E51's nine × 1001/2002/3003;
  - ten MNAR variants × 42/7/13.
  - Two GPU lanes, MNAR first; nothing to the store.
- **Measures:**
  - K − strong_live, K − strong and K − TabPFN on each seed set;
  - for MNAR, H − the same, and (H − TabPFN) MNAR minus MCAR.
  - Descriptive; no default changes.
- **Results:**
  - **K − strong (with TabPFN):**
    - 42/7/13: 3 better, 9 no difference, 4 worse (live four: 8/7/1);
    - 404/505/606: 3/2/7 (live four: 6/4/2);
    - E51's fresh seeds: 1/7/1 (live four: 6/3/0).
  - **TabPFN's wins repeat** on credit-g and kr-vs-kp from 40nan and on pendigits_20nan; K's on
    spambase, letter_20nan, kc2_60nan and biodeg_60nan.
  - **MNAR:** H − TabPFN better 6, no difference 4, worse 0. (H − TabPFN) MNAR minus MCAR is never
    worse.
  - **The reader:** a correction for the dial pairs' control source, made before their lines were
    read.
- **Conclusion:** ADR 0028's tier reads the same way on every seed set. Under MNAR the model keeps
  its standing against TabPFN. No default changes.
- **Sources:** `docs/tickets/imputation-protocol/13-tabpfn-seed-sets.md` (Outcome);
  `scripts/experiments/run_tabpfn_lanes.py`, `tabpfn_seed_sets_report.py`.

### E59 · ADR 0018's bigger encoder on the large tables at 40–80nan (2026-10-21 – 2026-10-22)

- **Status:** done 2026-10-22, 06:03 GMT-3. Pre-registered before the first cell, on the user's go
  (2026-10-21).
- **Hypothesis:** the bigger encoder (ALL), which helped the large tables at 20nan (E38), also helps
  them at 40–80nan, where TabPFN leads at 80nan.
- **Scenarios:** ALL on pendigits and letter at 40/60/80nan, seeds 707/808/909: 18 cells. G is E44's
  default runs on the same folds. A development reading.
- **Measures and decision rule:**
  - **Primary:** ALL − G on K. Supported if better on 4 or more of 6 and worse on none; refuted if
    better on 1 or none, or worse on 2 or more.
  - **Secondary:** KC and H, and KC − TabPFN per arm.
  - **Supported** leads to a fresh-seed confirmation before any ADR amending 0018.
- **Results:**
  - 18 of 18 cells, 19:28 GMT-3 on 10-21 to 04:11 GMT-3 on 10-22 (8 h 43 min).
  - **ALL − G on K, as a share of G's K:** pendigits −4.2% / −1.2% / +0.2% and letter −3.8% /
    −0.1% / +0.4% at 40/60/80nan. Better 3, equivalent 2, worse 1 (letter_80nan, interval inside
    the 1% SESOI).
  - **On KC:** better 4 (both tables at 40 and 60nan), equivalent 2, worse 0. **On H:** better 2,
    no difference 2, equivalent 1, worse 1.
  - **KC − TabPFN at 80nan:** pendigits worse with both encoders (+0.0121 → +0.0104); letter
    equivalent with both.
- **Conclusion:** mixed, and mixed without the worse call too (3 better, 4 needed). The bigger
  encoder's gain fades with the missing rate and is gone at 80nan, so it does not close the gap to
  TabPFN there. No default changes.
- **Decision (2026-10-22, 06:10 GMT-3):** the user keeps ADR 0018 at 20nan and records the bigger
  encoder at 40–60nan as a future possibility (T32). The measured cost is about 2× the training
  time (1.98× pendigits, 2.05× letter).
- **Sources:** `docs/tickets/imputation-protocol/14-large-encoder.md` (Outcome);
  `scripts/experiments/large_encoder_run.py`, `large_encoder_report.py`,
  `run_large_encoder_queue.sh`.

### E60 · Are TRIDENT's and TabPFN's errors complementary? A blend of their fills (2026-10-21)

- **Status:** done 2026-10-22, 00:05 GMT-3. Pre-registered before the first cell, on the user's go
  (2026-10-21).
- **Hypothesis:** none directional. If the two err on different cells, the average of their fills
  beats both.
- **Scenarios:** E44's 15 confirmation variants × 707/808/909. The model's K fills come from the
  ledgers; TabPFN is refitted on the same folds. The blend averages numerical fills and keeps the
  model's categories. Offline, one GPU lane.
- **Measures and decision rule:**
  - Blend − K and blend − TabPFN, 15 fold pairs.
  - Complementary if the blend beats both on 5 or more of 15; not complementary on 1 or none;
    mixed otherwise.
  - Descriptive.
- **Results:**
  - 45 of 45 pairs; the model's ledger score equals the run's K on every fold.
  - **The blend beats both on 10 of 15:** pendigits and letter at 40/60/80nan, electricity_60nan,
    and vehicle, biodeg and kc2 at 40nan.
  - **Blend − K:** better 14, no difference 1 (kc2_80nan), worse 0.
  - **Blend − TabPFN:** better 11, no difference 1 (electricity_40nan), equivalent 3 (electricity,
    vehicle and biodeg at 80nan), worse 0.
  - **The zero "worse" calls are arithmetic:** an averaged numerical fill's RMSE is never above
    the mean of the two RMSEs. Only "better than the better one" is evidence.
- **Conclusion:** complementary. The two fills' errors are not parallel: the blend gains on both at
  40–60nan and on the large tables at 80nan. Elsewhere at 80nan it lands on TabPFN's level. The
  model side is K, not KC. Descriptive; no default changes.
- **Sources:** `docs/tickets/imputation-protocol/15-tabpfn-blend.md` (Outcome);
  `scripts/experiments/tabpfn_blend.py`.

### E61 · Where does K lose to TabPFN on kr-vs-kp and credit-g? A per-column read (2026-10-22)

- **Status:** done 2026-10-22, 06:33 GMT-3. Pre-registered before the first cell, on the user's go
  (2026-10-22).
  T10's first step.
- **Hypothesis:** none directional. A per-column loss weighting can only help if K's deficit to
  TabPFN sits in columns where K learned just the marginal. Under MCAR, a plain column mean equals
  the pooled term the loss already uses.
- **Scenarios:**
  - E40's runs of kr-vs-kp and credit-g at 40/60/80nan, seeds 404/505/606, 18 pairs;
  - TabPFN v2 refitted per fold, as E60 did;
  - errors per column from the ledgers; offline, two GPU lanes.
- **Measures and decision rule:**
  - K − TabPFN split exactly into its categorical and numerical terms. A variant counts if the
    categorical term carries at least half of the gap.
  - A column is "stuck" if K's gain over the mode is at most 5% while TabPFN's is at least 20%.
  - A target if stuck columns hold at least 50% of the net excess errors on 3 or more counted
    variants; no target on 1 or none; mixed otherwise.
- **Results:**
  - 18 of 18 pairs, 06:20–06:32 GMT-3. The model's ledger score equals K on every fold; TabPFN is
    within 1.0e-3 of E58's.
  - All 6 variants are counted (the categorical term carries 71–100% of the gap). No column is
    stuck at the marginal on any of them.
  - At 40–60nan, K's gain over the mode trails TabPFN's by about 3–10 points column by column. The
    per-column gains correlate at +0.76 to +0.94.
  - The top 20% of columns hold 53–89% of the excess (TabPFN's own errors: 38–47%), but they are
    columns K has learned.
  - credit-g_80nan: both are at the marginal, and K is a little below the mode, which KC's
    fallback addresses.
- **Conclusion:** no target. K's deficit is a uniform shortfall in conditional structure, not
  columns it missed, so no per-column weighting can move it. T10's weighting half closes, and its
  evaluation-mask half stays in the backlog. No default changes.
- **Sources:** `docs/tickets/imputation-protocol/16-categorical-deficit.md` (Outcome);
  `scripts/experiments/categorical_deficit.py`.

### E62 · Fresh MCAR draws: is a result tied to one missingness pattern? (2026-10-22)

- **Status:** done 2026-10-22, 11:39 GMT-3. Pre-registered before the first cell, on the user's go
  (2026-10-22). T31.
- **Hypothesis:** none directional. Each MCAR rate is one draw, so a call could be tied to which
  cells happen to be missing.
- **Scenarios:**
  - pendigits_20nan, kr-vs-kp_40nan, credit-g_60nan and biodeg_80nan;
  - three draws each: the shipped file, reproduced by the generator cell for cell, and two fresh
    ones at the same per-column counts;
  - seeds 42/7/13, 36 cells of today's default, each draw with its shipped variant's resolved
    configuration;
  - TabPFN as an offline pass.
- **Measures and decision rule:**
  - Per draw: K − bar, K − strong, K − TabPFN and KC − strong.
  - Across draws: same, reversal or drift.
  - **Primary:** holds if K − bar and K − strong show no reversal on any variant; tied to the draw
    otherwise, each reversal named.
- **Results:**
  - 36 of 36 cells and TabPFN pairs, 06:44–11:39 GMT-3. The gate (credit-g_60nan s42 against
    E35) matched at 0.
  - **K − bar:** better on every draw of pendigits_20nan, kr-vs-kp_40nan and biodeg_80nan. On
    credit-g_60nan it drifts (shipped: no difference; fresh: better).
  - **K − strong:** worse on every draw of all four, TabPFN the best each time.
  - **KC − strong:** worse throughout, except on pendigits_20nan (shipped: no difference; fresh:
    worse), where KC is not the default.
  - The shipped draw is not systematically favourable to K.
  - The span of the draws' means is 0.2–1.5× a draw's interval half-width, and 1.5–1.9× on
    biodeg_80nan.
- **Conclusion:** holds. No call depends on the MCAR draw on these four tables. The thesis's
  intervals are conditional on the draw, which adds variation of the same order. No default
  changes.
- **Sources:** `docs/tickets/imputation-protocol/17-mcar-draws.md` (Outcome);
  `datasets/generate_mcar_draws.py`; `scripts/experiments/mcar_draws_run.py`,
  `mcar_draws_report.py`, `run_mcar_draws_queue.sh`.

### E63 · A MAR smoke against matched MCAR controls (2026-10-22)

- **Status:** done 2026-10-22, 15:12 GMT-3. Pre-registered before the first cell, on the user's go
  (2026-10-22). T30.
- **Hypothesis:** none directional. MAR, missingness that depends on other observed columns, is the
  one classical mechanism not yet tested.
- **Scenarios:**
  - biodeg, kc2, vehicle and kr-vs-kp at 60nan;
  - a MAR variant (weights sigmoid(1.5 s) on 30% fully observed drivers) and a matched MCAR control
    (the same drivers and per-column counts, drawn uniformly);
  - seeds 42/7/13, 24 cells of today's default;
  - TabPFN as an offline pass.
- **Measures and decision rule:**
  - Per mechanism: H and K against the bar, the strong tier and TabPFN.
  - **Primary:** (H − bar) and (H − strong), MAR minus control. It holds if neither is worse on
    any table, loses ground if worse on 2 or more, and is mixed otherwise.
- **Results:**
  - 24 of 24 cells and TabPFN pairs, 13:44–15:10 GMT-3.
  - **(H − bar), MAR minus control:** better 1 (kc2), no difference 3, worse 0.
  - **(H − strong), MAR minus control:** worse on biodeg (+0.0410) and kr-vs-kp (+0.0103), better
    on kc2 (−0.1124), no difference on vehicle. TabPFN was the strong tier's best each time.
  - **(K − H), MAR minus control:** no difference on all four.
- **Conclusion:** loses ground. Under MAR, TRIDENT keeps its standing against the bar but loses
  ground against TabPFN on two of four tables, unlike under MNAR. One untested hypothesis is that
  the decode masks are uniform over observed cells while the test gaps follow the drivers. A
  fuller MAR family is proposed for the user. No default changes.
- **Sources:** `docs/tickets/imputation-protocol/18-mar-smoke.md` (Outcome);
  `datasets/generate_mar.py`; `scripts/experiments/mar_smoke_run.py`, `mar_smoke_report.py`,
  `run_mar_smoke_queue.sh`.

### E64 · The MAR family: does MAR cost the model ground against the strong tier? (2026-10-22 – 2026-10-23)

- **Status:** done 2026-10-23, 04:19 GMT-3. Pre-registered before the first cell, on the user's go
  (2026-10-22). T30.
- **Hypothesis:** E63's smoke found MAR costing the model ground against TabPFN on biodeg and
  kr-vs-kp (and the opposite on kc2). Does that hold more broadly?
- **Scenarios:**
  - biodeg, kc2, vehicle, kr-vs-kp, spambase and credit-g at 20 and 60nan;
  - a new MAR draw (generator seed 4060) and matched controls;
  - a slope dial (0.75, 1.5, 3) on biodeg_60nan;
  - seeds 404/505/606, 78 cells of today's default;
  - TabPFN as an offline pass.
- **Measures and decision rule:**
  - (H − bar), (H − strong) and (K − H), MAR minus control, fold-paired.
  - **Primary,** (H − strong) over the 12 table-rates: supported if worse on 4 or more and better
    on at most 1; refuted if worse on at most 1; mixed otherwise.
- **Results:**
  - 78 of 78 cells. Two spambase cells died of CUDA out of memory, from my concurrent scheduling,
    and were rerun before the read.
  - **(H − strong), MAR minus control:** worse on biodeg_60nan only (+0.0291), no difference on 11.
  - **(H − bar), MAR minus control:** worse on biodeg_60nan, kc2_60nan and vehicle_60nan, no
    difference on 9.
  - **(K − H):** no difference on 12.
  - **The dial:** not monotone.
- **Conclusion:** refuted. Against the strong tier, MAR does not broadly cost TRIDENT ground.
  biodeg_60nan is a replicated exception, and the smoke's kr-vs-kp is not. The bar gains at 60nan
  on the small numerical tables. E65 is read as exploratory, and no default changes.
- **Sources:** `docs/tickets/imputation-protocol/19-mar-family.md` (Outcome);
  `datasets/generate_mar_family.py`; `scripts/experiments/mar_family_run.py`,
  `mar_family_report.py`, `run_mar_family_queue.sh`.

### E65 · Do decode masks that follow the missingness help under MAR? (2026-10-22 – 2026-10-23)

- **Status:** done 2026-10-23, 05:43 GMT-3. Pre-registered before the first cell, on the user's go
  (2026-10-22).
- **Hypothesis:** E63's. The model loses ground under MAR because its decode masks are uniform over
  observed cells while the test gaps follow the drivers. Masks weighted by a fitted missingness
  propensity should help under MAR and be neutral under the control.
- **Scenarios:**
  - arm P, today's default plus `--decode_mask_weighting propensity` (branch
    `feat/decode-mask-propensity`, dd33b81);
  - E64's 26 variants × 404/505/606, 78 cells, against E64's G on the same folds;
  - run from a worktree, so E64's checkout is untouched.
- **Measures and decision rule:**
  - P − G on H, K and KC per mechanism; (P − G), MAR minus control.
  - **Primary:** supported if P − G on H under MAR is better on 4 or more of 12 and worse on at
    most 1, and under the control worse on at most 1; refuted if better on at most 1 under MAR;
    mixed otherwise.
- **Results:**
  - 78 of 78 cells, none failed.
  - **P − G on H under MAR:** better 0, no difference 6, worse 6.
  - **Under the control:** better 0, no difference 7, worse 5. spambase loses most.
  - **(P − G), MAR minus control:** no difference on 11, worse on spambase_60nan.
  - **The dial:** no difference at any slope.
- **Conclusion:** refuted. Propensity-weighted decode masks cost accuracy under both mechanisms,
  and the mask-mismatch hypothesis finds no support. With E64 having refuted the MAR loss of ground
  itself, there is little left to explain. The flag stays, off by default; no default changes.
- **Sources:** `docs/tickets/imputation-protocol/20-mar-propensity.md` (Outcome);
  `src/training/mask_propensity.py`; `scripts/experiments/mar_propensity_run.py`,
  `mar_propensity_report.py`, `run_mar_propensity_queue.sh`.

### E66 · Does E60's complementarity hold on other tables and seeds? (2026-10-23)

- **Status:** done 2026-10-23, 07:58 GMT-3. Pre-registered before the first cell, on the user's go
  (2026-10-23).
- **Hypothesis:** E60's. TRIDENT's and TabPFN's errors are complementary, so an equal-weight blend
  of their numerical fills beats both.
- **Scenarios:** E40's runs at 404/505/606: kr-vs-kp, spambase and credit-g at 40/60/80nan, and
  vehicle, biodeg and kc2 at 60nan. That is 36 pairs; TabPFN is refitted per fold. Offline, two
  GPU lanes.
- **Measures and decision rule:**
  - Blend − K and blend − TabPFN.
  - Over the 9 variants with numerical cells: complementary if the blend beats both on 3 or more;
    not complementary on 1 or none; mixed otherwise.
  - kr-vs-kp is printed, not counted.
- **Results:**
  - 36 of 36 pairs; the ledgers equal K on every fold.
  - **The blend beats both on 3 of 9:** spambase_80nan, vehicle_60nan and biodeg_60nan.
  - **Blend − K:** better 6, no difference 1, equivalent 5, worse 0. The equivalents are spambase
    at 40 and 60nan, where K leads, and kr-vs-kp by construction.
  - **Blend − TabPFN:** better 6, worse 6. The worse are credit-g's three, where TabPFN leads on
    categorical cells the blend does not touch, and kr-vs-kp's three.
- **Conclusion:** complementary, at the floor. The effect is real but narrower than E60's 10 of 15:
  it shows on numerical tables where the two methods are close, and an equal-weight blend cannot
  move categorical cells. Descriptive; no default changes.
- **Sources:** `docs/tickets/imputation-protocol/21-tabpfn-blend-replication.md` (Outcome);
  `scripts/experiments/tabpfn_blend.py` (`--set e40`).

### E67 · The gaps as `[NULL]` in the decode stage, alone: does the token help under MNAR? (2026-10-23)

- **Status:** done, refuted (2026-10-23, 21:53 GMT-3). Pre-registered before the first cell, on the user's go (2026-10-23). T33.
- **Hypothesis:** the `[NULL]`/`[MASK]` split helps more under value-dependent missingness. E45/E46's
  Mx hinted at it on biodeg's steep tilt but changed three things at once.
- **Scenarios:**
  - arm N, today's default with `DECODE_GAP_TOKEN null` only;
  - 8 MNAR pairs: biodeg's dial (slopes 0.25, 0.5, 1.0, 2.0) against biodeg_60nan, and E46's four
    pairs;
  - seeds 42/7/13, 39 cells, against E45/E46's G on the same folds.
- **Measures and decision rule:**
  - N − G on H and K per mechanism, and the interaction (N − G), MNAR minus MCAR.
  - **Primary,** the interaction on H over 8 pairs: supported if better on 3 or more and worse on
    none; refuted if better on at most 1; mixed otherwise.
- **Sources:** `docs/tickets/imputation-protocol/22-null-gaps.md`;
  `scripts/experiments/null_gaps_run.py`, `null_gaps_report.py`, `run_null_gaps_queue.sh`.
- **Results:** 39 of 39 cells, 17:55–20:01 GMT-3, none failed.
  - The interaction (N − G on H), MNAR minus MCAR: better 1 / no difference 5 / worse 2. Better
    only at biodeg's slope 0.25; worse at slopes 1.0 and 2.0. On K: better 1 / no difference 4 /
    worse 3.
  - N − G on H is worse on 7 of 8 MNAR variants and 4 of 5 MCAR controls (kc2_20nan: no
    difference).
  - The dial, N − G on H at biodeg_60nan: +0.030 / +0.066 / +0.076 / +0.099 at slopes 0.25 / 0.5 /
    1.0 / 2.0, against +0.058 under MCAR.
- **Conclusion:** refuted. `[NULL]` gaps alone cost more as the tilt steepens, so E45/E46's Mx
  signal came from the loss checkpoint and column-wise scoring. No MNAR-specific gain on the
  imputation side; ADR 0014 stands; the split's test moves to classification (wiki t2).

### E68 · The tuned bar on the MAR folds: D4 under MAR (2026-10-23)

- **Status:** done, mixed (2026-10-23, 23:54 GMT-3). Pre-registered before the first pair, on the user's go (2026-10-23). T34.
- **Hypothesis:** none directional. ADR 0022 decision 5 asks every claim against the bar to face the
  tuned bar too, and the MAR studies E63 and E64 did not.
- **Scenarios:** E42's driver (knn, hgb and lgbm tuned on validation gaps) on E64's 24 variants at
  404/505/606 and E63's 8 at 42/7/13. That is 96 pairs, offline, on four CPU lanes.
- **Measures and decision rule:**
  - H and K against the bar and the tuned bar per mechanism, and D4.
  - **Primary,** over E64's 12 table-rates, (H − tuned bar) MAR minus control: supported if worse on
    4 or more and better on at most 1; refuted if worse on at most 1; mixed otherwise.
- **Sources:** `docs/tickets/imputation-protocol/23-mar-tuned-bar.md`;
  `scripts/experiments/baseline_budget_run.py`, `mar_tuned_bar_report.py`.
- **Results:** 96 of 96 pairs, 17:55–23:53 GMT-3, none failed.
  - Primary, (H − tuned bar) MAR minus control: better 2 / no difference 7 / worse 3 (worse:
    biodeg_60nan, kc2_60nan, vehicle_60nan; better: kc2_20nan, spambase_60nan). On K: 3 / 7 / 2.
  - H − tuned bar under MAR: better on 6 of 12, worse on none (control: 5 better, none worse).
  - D4 on H: 6 of 12 under MAR, 5 under the control; on K 8 and 4. E63's smoke: better 1 / none 3.
- **Conclusion:** mixed, for the user. MAR costs the model ground only at 60nan on the numerical
  tables, against the plain and the tuned bar alike, and it never puts the model behind the tuned
  bar on E64's family.

### E69 · Per-column weights for the K + TabPFN blend, cross-fitted (2026-10-23 – 2026-10-24)

- **Status:** done, mixed (2026-10-24, 00:37 GMT-3). Pre-registered before the first cell, on the user's go ("vamos com t37",
  2026-10-23, about 22:50 GMT-3). T37.
- **Hypothesis:** a weight per column, chosen on the other folds' cells, lets the blend beat TabPFN
  where E60/E66's equal blend only matched it or lost (TabPFN's 80nan ties; kr-vs-kp and credit-g's
  categorical cells).
- **Scenarios:** E60's fills (K from the ledgers, TabPFN v2 refitted) on E44's 15 confirmation
  variants at 707/808/909 and E40's kr-vs-kp and credit-g at 40/60/80nan at 404/505/606: 63 pairs.
  Numerical weights from {0, 0.25, 0.5, 0.75, 1}, categorical a pick of either category; fold k's
  weights from the other four folds' induced cells; ties to the equal blend.
- **Measures and decision rule:**
  - weighted − equal, weighted − TabPFN and weighted − model per variant, with the 1% SESOI;
  - **primary,** weighted − TabPFN on the 10 hard variants: supported if better on 4 or more;
    refuted if better on at most 1; mixed otherwise. Descriptive, no default changes.
- **Sources:** `docs/tickets/imputation-protocol/24-blend-weights.md`;
  `scripts/experiments/blend_weights.py`, `run_blend_weights_queue.sh`.
- **Results:** 63 of 63 pairs, 22:58–00:36 GMT-3, none failed; fills reproduce E60/E66 within 2.2e-16.
  - Primary, weighted − TabPFN on the 10 hard variants: better on electricity_80nan, vehicle_80nan
    and biodeg_80nan; worse on kr-vs-kp_60nan (+0.0016); equivalent or no difference on the rest.
  - Weighted − equal: better 14 / none 3 / equivalent 3 / worse 1. Weighted − model: better 21 of 21.
    Beats both: 13 of 21 (equal blend 10).
  - Weights: a column's modal choice holds on 57–100% of folds; TabPFN's weight rises with
    missingness except on kc2.
- **Conclusion:** mixed, for the user. Per-column weights win where the two are close on numerical
  cells and reach TabPFN's level on categorical ones, without passing it.

### E70 · Classification step zero, Stage 0: does HEAD on gorgona8 reproduce the old sweep's folds? (2026-10-23)

- **Status:** done, does not reproduce (2026-10-23, 23:49 GMT-3). Pre-registered before the first run, on the user's go ("sim aprovo",
  2026-10-23, 23:44 GMT-3). T27, classification step zero.
- **Hypothesis:** none directional; a gate for Stage 2's pairing with the old sweep (arm A).
- **Scenarios:** reruns of the sweep's vehicle_40nan and kc2_40nan runs at HEAD on gorgona8's GPU
  (their hyperparameters as an override, `cosine_legacy`, 3 folds, seed 42, MLflow off), and the
  classification regression test.
- **Measures and decision rule:** test accuracy, micro- and macro-F1 fold by fold. Reproduces if
  every difference is within 1e-6, and Stage 2 reuses the sweep as arm A; otherwise Stage 2 reruns
  arm A on gorgona8, and the difference is reported against the 0.0002–0.009 duplicate spread.
- **Sources:** `docs/tickets/classification-step-zero/01-determinism.md`;
  `scripts/experiments/cls_determinism_run.py`.
- **Results:** largest fold difference 0.028 (vehicle_40nan) and 0.086 (kc2_40nan); macro-F1 0.026
  and 0.076. Means move by −0.006 and +0.012, folds in both directions. The vehicle regression test
  passes.
- **Conclusion:** does not reproduce. Stage 2 reruns arm A on gorgona8 beside arm B; the old sweep is
  a descriptive reference only. Stage 2 checks gorgona8's run-to-run determinism first.

### E71 · Classification step zero, Stage 2: what does pre-training buy classification under the fork's defaults? (2026-10-23 – 2026-10-24)

- **Status:** done, no gain detected (2026-10-24, 09:36 GMT-3). Pre-registered before the first cell, on the user's go ("sim aprovo",
  2026-10-23, 23:44 GMT-3). T27, classification step zero.
- **Hypothesis:** none directional. The paper's Table 4 reports about +1.7 macro-F1 from
  pre-training; the fork's default sweep already sits within 0.017 of the no-pre-training arm.
- **Scenarios:** the old sweep's configuration as an override, `cosine_legacy`, 3 folds, on all 45
  variants. A as is; B with `EPOCHS_PRE 0`; C with `EPOCHS_PRE 0` and `EPOCH_FINE 450`. Seeds 42,
  then 7, then 13, on four GPU queues, with a clock stop at 09:30 GMT-3 on 2026-10-24; only complete
  seeds are read. A rerun on gorgona8, since E70 found the old sweep does not reproduce.
- **Measures and decision rule:** per level, B − A and C − A on test macro-F1, fold-paired, pooled
  over 9 tables, with the verdict rule; descriptive (folds within a table are not independent).
- **Sources:** `docs/tickets/classification-step-zero/02-no-pretraining.md`;
  `scripts/experiments/cls_stage2_run.py`, `run_cls_stage2_queue.sh`.
- **Amendment (2026-10-24, 00:38 GMT-3):** the sweep-run lookup matched E71's own runs; seven cells
  failed before training, the lookup was fixed, and the seven were rerun (ticket 02).
- **Results:** seeds 42 and 7 complete, seed 13 at 89 of 135 (not read); stop at 09:34 GMT-3.
  - B − A: +0.003 / +0.003 / +0.004 / −0.005 / −0.005 at 0/20/40/60/80nan, no verdict at any.
  - C − A: +0.003 / −0.004 / +0.001 / −0.004 / −0.004, no verdict at any.
  - A's means within 0.011 of the old sweep's at every level.
- **Conclusion:** pre-training gives no detectable gain on classification under the fork's
  defaults, as E24 found for imputation; a 1.7-point gain is outside the intervals at 0–60nan.

### E72 · An imputer that models the mechanism: does not-MIWAE shrink the MNAR bias? (2026-10-24)

- **Status:** done, mixed (2026-10-24, 05:33 GMT-3). Pre-registered before the first cell, on the user's go ("sim aprovo",
  2026-10-23, 23:44 GMT-3). T35.
- **Hypothesis:** modelling the missingness mechanism shrinks the bias MNAR adds (the wiki's H1d).
- **Scenarios:** clean-room MIWAE and not-MIWAE (self-masking logistic, sign learnt), identical but
  for the mechanism term; K 20, batch 16, Adam 1e-3, 100,000 steps; refitted per training fold on
  E45/E46's 17 variants at 42/7/13 and asked for the ledgers' induced cells (51 pairs).
- **Measures and decision rule:**
  - notmiwae − miwae on `abs_bias`, `signed_bias` and `impute_score`, and notmiwae − model (K);
  - **primary,** (notmiwae − miwae on `abs_bias`), MNAR minus MCAR, over 10 pairs: supported if
    better on 4 or more and worse on at most 1; refuted if better on at most 1; mixed otherwise.
- **Sources:** `docs/tickets/imputation-protocol/25-not-miwae.md`; `scripts/experiments/not_miwae.py`,
  `metric_panel.py --fitters vae`, `vae_mnar_report.py`, `run_vae_mnar_queue.sh`.
- **Results:** 51 of 51 pairs, 00:01–05:30 GMT-3, none failed.
  - Primary interaction: better on vehicle_probit_60nan, vehicle_probit_20nan and
    biodeg_probit2p0_60nan; worse on none; no difference on seven.
  - not-MIWAE's `impute_score`: 1.7–4.5 on biodeg and 8.3–9.4 on spambase (worse than the mean
    fill, fill dispersion ≥ the truth's), 0.82–0.91 on kc2, 0.61 on vehicle (the model 0.62).
  - notmiwae − model on `impute_score` under MNAR: worse 9 / no difference 1.
- **Conclusion:** mixed, for the user. H1d holds on vehicle, where the implementation imputes
  competently; on biodeg and spambase the fill fails, so those pairs do not test it.

### E73 · not-MIWAE with a mean-based fill on biodeg and spambase (2026-10-24)

- **Status:** done, supported by the count with two of three pairs flagged (2026-10-24, 13:53 GMT-3). Pre-registered before the first cell, on the user's go ("sim, mas lance o
  2 imediatamente em seguida", 2026-10-24, 11:56 GMT-3). T35.
- **Hypothesis:** with a fill that works, modelling the mechanism shrinks the MNAR bias on biodeg
  and spambase too (H1d). A pilot outside the study found E72's draw-averaged fill produced extreme
  values; the decoder's weighted means did not.
- **Scenarios:** E72's not-MIWAE fit, read as `notmiwae_mean` (primary) and `notmiwae_draws` (10,000
  draws); MIWAE from E72; biodeg's five MNAR pairs and spambase's, 9 variants at 42/7/13, 27 pairs.
- **Measures and decision rule:** (notmiwae_mean − miwae on `abs_bias`), MNAR minus MCAR, over 6
  pairs: supported if better on 3 or more and worse on at most 1; refuted if better on at most 1;
  mixed otherwise. Pairs where notmiwae_mean is not below the mean fill are flagged.
- **Sources:** `docs/tickets/imputation-protocol/26-notmiwae-fill.md`; `scripts/experiments/not_miwae.py`,
  `metric_panel.py --fitters notmiwae_fills`, `notmiwae_fill_report.py`, `run_notmiwae_fill_queue.sh`.
- **Results:** 27 of 27 pairs, 12:04–13:52 GMT-3, none failed.
  - Interaction better on biodeg_probit_60nan, biodeg_probit1p0_60nan and biodeg_probit2p0_60nan,
    worse on none; flagged (notmiwae_mean not below 1.0): slopes 1.0 and 2.0, and spambase.
  - notmiwae_mean's `impute_score` 0.84–1.03, level with MIWAE; E72's fill 1.7–9.4; 10,000 draws
    1.5–8.3. The model 0.59–0.95.
  - On biodeg's dial the interaction grows with the tilt: none, −0.036, −0.095, −0.160.
- **Conclusion:** the mean fill fixes E72's failure, and the mechanism term shrinks the bias more
  as the tilt steepens, but on these tables both VAEs impute near the mean fill. H1d's support is
  where the VAE is competent: vehicle (E72) and biodeg_probit_60nan.

### E74 · The per-column KC + TabPFN hybrid as an output, on fresh seeds (2026-10-24)

- **Status:** done, mixed (2026-10-24, 17:15 GMT-3). Pre-registered before the first cell, on the user's go ("2 gosto da
  ideia", "sim, mas lance o 2 imediatamente em seguida", 2026-10-24, 11:49 and 11:56 GMT-3). T37.
- **Hypothesis:** E69's per-column hybrid improves today's default output (KC) and is never
  meaningfully behind TabPFN.
- **Scenarios:** today's default trained at 1212/2323/3434 on E69's 10 hard variants (30 cells, KC
  headline by ADR 0027), then E69's cross-fitted blend against a refitted TabPFN v2 (30 pairs).
- **Measures and decision rule:** hybrid − KC and hybrid − TabPFN per variant, with the 1% SESOI.
  Supported if better than KC on 8 or more and worse than TabPFN on at most 1; refuted if better
  than KC on at most 5 or worse than TabPFN on 3 or more; mixed otherwise.
- **Sources:** `docs/tickets/imputation-protocol/27-hybrid-output.md`;
  `scripts/experiments/hybrid_blend.py`, `blend_weights.py`, `run_hybrid_queue.sh`.
- **Results:** 30 + 30 of 30, none failed; ledgers equal the runs' KC.
  - Hybrid − KC: better 7 / no difference 3 / worse 0. Hybrid − TabPFN: better 3 / no difference 1
    / equivalent 4 / worse 2 (kr-vs-kp 40 and 60nan). TabPFN − KC: better 8 / no difference 2.
  - Beats both on electricity_80nan, vehicle_80nan and biodeg_80nan, E69's same three.
- **Conclusion:** mixed, for the user. The hybrid is never worse than today's default and best of
  the three on numerical 80nan; elsewhere its gain over KC is TabPFN's own.

### E75 · A test-time re-masking ensemble: averaged passes and their spread (2026-10-24)

- **Status:** done, mixed (2026-10-25, 02:38 GMT-3). Pre-registered before the first cell, on the user's go ("Aprovo T36 e
  T37", 2026-10-23; "autorizo o 1, vá", 2026-10-24, about 18:15 GMT-3, the `src/` authorization). T36.
- **Hypothesis:** averaging 20 passes that each also hide a fresh draw of the row's observed cells
  improves the induced fill under K and H, and the passes' spread ranks the per-cell errors.
- **Scenarios:** today's default with `--score_checkpoints --score_remask` on E44's 15 confirmation
  variants at 707/808/909 (45 cells); passes at K and H, uncalibrated, and calibrated against KC.
- **Measures and decision rule:** remask − single pass on induced `impute_score`, 1% SESOI. Supported
  if better on 8 or more and worse on at most 1 under both K and H; refuted if better on at most 3 or
  worse on 5 or more under K; mixed otherwise. Descriptive: Spearman of spread against error,
  90% coverage, and the panel's dispersion.
- **Sources:** `docs/tickets/imputation-protocol/28-remask-ensemble.md`;
  `scripts/experiments/remask_ensemble.py`, `run_remask_queue.sh`; `src/training/decoding.py`
  (`_remask_induced`).
- **Results:** 45 of 45, none failed; K equals E44's runs to the last digit.
  - Accuracy, remask − single: better 4 / no difference 5 / equivalent 2 / worse 4 (K); 6 / 3 / 2 / 4
    (H); calibrated against KC, 1 / 2 / 4 / 8. Worse on pendigits and letter at 40/60nan, better at
    80nan on numerical tables.
  - Dispersion lower on 15 of 15. `num_rank` signals on 12 of 15 (K and H), none at pendigits,
    letter and vehicle 80nan; `coverage90` 0.17–0.66. Categorical: the single pass's confidence ranks
    misses better than the vote share on 3 of 3.
- **Conclusion:** mixed on accuracy, and the gains at 80nan are shrinkage that calibration already
  takes, so averaging is not proposed. The numerical spread meets the pre-stated bar for an opt-in
  uncertainty output, a ranking signal and not an interval; the user decides on an ADR.

### E76 · Does the re-masking spread rank cells on the development variants? (2026-10-25)

- **Status:** done, supported (2026-10-26, 22:15 GMT-3). Pre-registered before the first cell, on the user's go (2026-10-25, about
  09:45 GMT-3). Machine down mid-run; four cells rerun (amendment). T36; tests ADR 0030's (proposed) scope.
- **Hypothesis:** the numerical spread ranks the errors within a column up to 60nan (E75's post-hoc
  reading), on other tables and seeds.
- **Scenarios:** today's default with `--score_checkpoints --score_remask` on the 21 development
  variants at 101/202/303 (63 cells).
- **Measures and decision rule:** within-column Spearman of spread against absolute error, a signal
  where its 95% interval over 15 folds lies above 0, on the 15 variants up to 60nan with numerical
  gaps. Supported if a signal on 13 or more under K and H and none against under K; refuted if 10 or
  fewer under K or any against; mixed otherwise. E75's other measures descriptive.
- **Sources:** `docs/tickets/imputation-protocol/29-remask-development.md`;
  `scripts/experiments/remask_ensemble.py --study e76`, `run_remask_queue.sh` (`STUDY=e76`).
- **Results:** 63 of 63. Within-column `num_rank` signals on 14 of 15 up to 60nan (K and H), none
  against; ρ 0.11–0.50; credit-g_60nan +0.005. At 80nan, spambase signals, credit-g does not. Vote
  share signals on 9 of 9 categorical variants, below the single pass's confidence on all 9.
  Remask − single better 6 / worse 5 (K; all losses at 20nan); dispersion lower 17 of 17.
- **Conclusion:** supported. ADR 0030's scope (a numerical rank up to 60nan) replicates on other
  tables and seeds, pre-registered.

### E77 · Does the re-masking spread make intervals narrower at the same coverage? (2026-10-25)

- **Status:** done, refuted (2026-10-25, 09:59 GMT-3). Pre-registered before the reading ran (2026-10-25, on item 4 of the plan
  the user accepted). Offline, on E75's ledgers. T36; ADR 0030 (proposed).
- **Hypothesis:** scaled to a 90% target, the spread gives narrower intervals than a constant width
  at the same coverage.
- **Scenarios:** E75's 15 variants × 3 seeds × 5 folds; per numerical column, a spread interval and a
  constant one, each fitted on the other four folds; centred on the headline fill (K) and on H's
  passes (descriptive).
- **Measures and decision rule:** (spread − constant) / constant mean width, 1% SESOI. Supported if
  narrower on 10 or more under K and wider on at most 1; refuted if narrower on 5 or fewer or wider
  on 4 or more; mixed otherwise. Disclosure: the self-check saw two folds of one E75 cell before this
  entry (ticket).
- **Sources:** `docs/tickets/imputation-protocol/30-remask-conformal.md`;
  `scripts/experiments/remask_ensemble.py --conformal`.
- **Amendment (before the reading):** zero spreads (passes that agree; 10–32% of cells at 80nan)
  floored at the column's smallest positive spread.
- **Results:** narrower on 0 / wider on 15 under K; H wider on 14, no difference on 1; coverage
  0.84–0.90 for both. At 40nan the spread interval is 9–144% wider; the 60–80nan magnitudes reflect
  the floor.
- **Conclusion:** refuted. The spread ranks errors within a column but too weakly to adapt an
  interval; ADR 0030 stays a rank.

### E78 · Which columns does the decoder fill each column from? An occlusion map (2026-10-26)

- **Status:** done, supported (2026-10-27, 03:14 GMT-3). Pre-registered before the first cell, on the user's go ("sim, vamos!",
  2026-10-26, before 22:45 GMT-3). T38. No `src/` change; the model (K) is read in place after each
  fold, with the random states restored. A smoke run outside the study reproduced K to 0.0.
- **Hypothesis:** hiding one column's observed cells as `[MASK]` and measuring the change in each
  gap's fill gives a column-dependency map. The map is faithful to the decoder: hiding a target's
  top sources hurts more than hiding random ones. On a table with known structure, it recovers that
  structure.
- **Scenarios:** today's default with `--score_remask`, 40nan, 30 cells:
  - `synthblock_40nan` (three independent nonlinear blocks of four columns plus three noise
    columns; `datasets/generate_synthblock.py`) at 707/808/909;
  - E44's six tables at 707/808/909;
  - kr-vs-kp, spambase and credit-g at 101/202/303.
- **Measures and decision rule:**
  - **B, primary:** sources are ranked on the validation gaps. On test, D is
    (top-3 hidden error − random-3 hidden error, 20 draws) / unhidden error, averaged over targets.
    A variant is faithful if D's 95% interval over 15 folds lies above the 1% SESOI with every seed
    above 0, and not faithful if it lies below. **Supported** if faithful on 7 or more of 9 and not
    faithful on none; **refuted** if faithful on 4 or fewer; **mixed** otherwise.
  - **C, gate:** the AUROC with which the test map separates in-block sources, averaged over the 12
    block columns. It recovers the blocks if the interval lies above 0.8 with every seed above 0.8.
    It is inconclusive (floor) if K is not below `mean_mode` on synthblock.
  - **Descriptive:** the map's top sources; its seed stability; its agreement with |Spearman|;
    attention against occlusion; D with the top 1; K against the earlier runs.
- **Sources:** `docs/tickets/imputation-interpretability/01-occlusion-map.md`;
  `scripts/experiments/occlusion_map.py`, `run_occlusion_queue.sh`; MLflow tag
  `experiment=occlusion-map-2026-10-26`.
- **Results:**
  - 30 of 30 cells; K reproduced the earlier runs to 0.0 on 27.
  - **B:** faithful on 9 of 9.
    - D (top 3) is +0.21 to +0.41 on pendigits, letter, electricity, vehicle, biodeg and kr-vs-kp.
    - It is +0.07 to +0.08 on spambase and credit-g, and +0.036 [+0.015, +0.058] on kc2.
  - **C:** AUROC 0.979 [0.972, 0.987], K 0.724 against `mean_mode` 1.0. Pairs with Pearson ≈ 0
    are found (a2 ← a4, a1). The same reading from |Spearman| gives 0.847.
  - **Descriptive:** seed stability 0.87–0.997 (kc2 0.80); attention agrees with occlusion
    0.75–0.95 (kc2 0.60).
- **Conclusion:** supported. At 40nan under MCAR, the occlusion map is faithful to K and recovers
  known nonlinear structure. It is reported descriptively, with no default changed. E79 tests it at
  60nan.

### E79 · Does the occlusion map hold at 60nan? (2026-10-27)

- **Status:** done, supported at the bar (2026-10-27, 07:00 GMT-3). Pre-registered before its first cell and before any E78 result was read,
  on the user's go to use the GPU until 07:30 (2026-10-26, before 23:22 GMT-3). T38.
- **Hypothesis:** E78's map stays faithful, and recovers the synthetic blocks, at 60nan, where a
  target has fewer observed sources a row.
- **Scenarios:** E78's ten tables at 60nan, 30 cells:
  - `synthblock_60nan`, pendigits, letter and electricity at 707/808/909;
  - vehicle, biodeg, kc2, kr-vs-kp, spambase and credit-g at 101/202/303.
  - Each queue starts when E78's queue of the same number ends. No cell starts after 2026-10-27,
    07:00 GMT-3; the reading waits for all 30.
- **Measures and decision rule:** E78's, unchanged. B is primary: supported if faithful on 7 or more
  of 9 and not faithful on none; refuted if faithful on 4 or fewer. C, the AUROC above 0.8, is the
  gate.
- **Sources:** `docs/tickets/imputation-interpretability/02-occlusion-map-60nan.md`;
  `occlusion_map.py --study e79`, `run_occlusion_queue.sh` (`STUDY=e79`); MLflow tag
  `experiment=occlusion-map-60nan-2026-10-27`.
- **Results:**
  - 30 of 30 cells by 06:57 GMT-3; K reproduced to 0.0 on 27.
  - **B:** faithful on 7 of 9, with D (top 3) +0.04 to +0.24. kc2 (+0.012) and credit-g (+0.019)
    are inconclusive; none is against.
  - **C:** AUROC 0.914 [0.901, 0.926], against 0.864 from |Spearman|.
  - Every D is smaller than at 40nan: by 29–43% on pendigits, letter, electricity, vehicle and
    biodeg, and by 67–74% on kc2, kr-vs-kp and credit-g.
- **Conclusion:** supported, exactly at the bar. With E78, the map is faithful at 40 and 60nan
  under MCAR. At 60nan it is not shown on kc2 and credit-g, and the effect shrinks with
  missingness. No default changed.

### E80 · Does the spread grow when a cell's top sources are missing? (2026-10-27)

- **Status:** done, mixed (2026-10-27, 08:33 GMT-3). Pre-registered before the reading, on the user's go ("otimo, quero fazer
  E e F agora, vá", 2026-10-27, before 08:29 GMT-3). Offline on E78/E79's cells. T38.
  - Disclosure: E78/E79's maps had been read; no spread measure had been computed.
- **Hypothesis:** a numerical cell's re-masking spread (ADR 0030) is higher when its top 3 sources
  (the validation map's) are missing in its row, beyond the row missing more.
- **Scenarios:** the 16 real variants with numerical gaps at 40nan and 60nan (kr-vs-kp out), 15
  folds each, K.
- **Measures and decision rule:** within-column Spearman(spread, top-3 missing count) minus the same
  for 3 random sources (20 draws), averaged over targets.
  - A variant is specific if the 95% interval lies above 0 with every seed above 0, and against if
    the interval lies below 0.
  - **Supported** if specific on 12 or more of 16 and against on none; **refuted** if specific on
    6 or fewer; **mixed** otherwise.
  - The total-gap and error correlations, and synthblock with the true blocks, are descriptive.
- **Sources:** `docs/tickets/imputation-interpretability/03-spread-and-missing-sources.md`;
  `scripts/experiments/occlusion_spread.py`.
- **Results:**
  - **Specific on 7:** pendigits, letter and vehicle at both rates, and biodeg_40nan.
  - **Against on 6:** kc2 and credit-g at both rates, electricity_60nan and spambase_60nan.
  - **Descriptive:** the error's ρ with the top-3 missing count is positive on all 16 (+0.02 to
    +0.19). The spread's ρ with the row's gaps is negative on all 16 (−0.04 to −0.47).
- **Conclusion:** mixed. The two outputs are separate signals.
  - The spread runs against the error along a row's missingness: the passes agree most where the
    model knows least (post-hoc reading: there are fewer observed cells to re-mask).
  - This is a limit on ADR 0030, for the user to record or not.

### E81 · Does a decoder that can tell a real gap from its own masks read the gap pattern under MNAR? (2026-10-27)

- **Status:** done, mixed (2026-10-27, 12:29 GMT-3). Pre-registered before the first cell, on the same go. T38.
- **Hypothesis:** under the default (`DECODE_GAP_TOKEN mask`) the question cannot be asked: a gap
  and a hidden cell are one token. A decoder trained with `--decode_gap_token null` reads `[NULL]`
  at a correlated column as "that column was large" under self-masking MNAR, and not under MCAR.
- **Scenarios:**
  - biodeg at 60nan, at MCAR and at probit slopes 0.25, 0.5, 1.0 and 2.0;
  - vehicle, kc2 and spambase probit_60nan with their MCAR twins;
  - arms null and mask; seeds 101/202/303; 66 cells.
- **Measures and decision rule:** S, the signed fill shift when a correlated gap's `[NULL]`
  (|ρ| ≥ 0.2) is swapped for `[MASK]`, aligned with sign(ρ), on arm null.
  - **Supported** if S at slope 2.0 lies above +0.01 with every seed above 0 and S at MCAR does not
    lie above +0.01; **refuted** if S at slope 2.0 does not lie above 0; **mixed** otherwise.
  - The dial shape, the pairs and the accuracy of null − mask (K, KC) are descriptive.
- **Sources:** `docs/tickets/imputation-interpretability/04-gap-reliance.md`;
  `scripts/experiments/gap_reliance.py`, `run_gap_reliance_queue.sh`; MLflow tag
  `experiment=gap-reliance-2026-10-27`.
- **Results:**
  - 66 of 66; mask-arm K reproduced E79 to 0.0 on 12.
  - **S at slope 2.0:** +0.0049 [+0.0015, +0.0083], not above the SESOI. At MCAR: −0.0022.
  - **The dial:** −0.002, +0.020, +0.035, +0.070, +0.005: rising to slope 1.0, then collapsing.
  - **The pairs:** above under MNAR on vehicle and kc2, and on neither MCAR twin; spambase below on
    both.
  - **Accuracy:** null worse than mask on 11 of 11, under K and KC.
- **Conclusion:** mixed. The default cannot read the gap pattern by construction. A null decoder
  reads it under moderate self-masking, but not measurably at the strongest tilt (post-hoc
  candidates: a truncated observed range, fewer correlated pairs). Reading it costs accuracy
  everywhere, so ADR 0014 stands under MNAR.

### E82 · Can the hybrid's weights be chosen without the complete table? (2026-10-27)

- **Status:** done, refuted (2026-10-27, 18:42 GMT-3). Pre-registered before the first cell, on the user's go ("vamos no 1
  agora então", 2026-10-27, before 13:30 GMT-3). T39; tests ADR 0031's deployable route.
- **Hypothesis:** per-column weights chosen on observed validation cells hidden on purpose (no
  complete table), with H as the model side, keep the hybrid's gain.
- **Scenarios:** E74's 10 hard variants at 1212/2323/3434, 30 cells.
  - Training: `--decode_checkpoint loss --decode_calibration none`.
  - The validation observed cells are dealt into 5 groups and hidden in turn; TabPFN is refitted
    per fold.
  - Five fills: H, TabPFN, equal, deployable (selection-cell weights) and oracle (other folds'
    induced weights, H side).
- **Measures and decision rule:** `impute_score`, 15 fold pairs, the 1% SESOI.
  - **Supported** if the deployable hybrid is better than H on 8 or more of 10, worse than H on
    none, and worse than TabPFN on 2 or fewer.
  - **Refuted** if it is better than H on 5 or fewer, worse than H on 2 or more, or worse than
    TabPFN on 5 or more.
  - **Mixed** otherwise.
  - The price of deployability (deployable − oracle, weight agreement) is secondary. The
    comparisons with KC and E74's hybrid are descriptive.
- **Sources:** `docs/tickets/imputation-protocol/31-deployable-hybrid.md`;
  `scripts/experiments/deployable_hybrid.py`, `run_deployable_hybrid_queue.sh`; MLflow tag
  `experiment=deployable-hybrid-2026-10-27`.
- **Results:**
  - 30 of 30.
  - **Against H:** better on 10 and worse on none.
  - **Against TabPFN:** worse on 5 (vehicle_80, biodeg_80, kr-vs-kp_60/80, credit-g_60) and better
    on 2 (electricity).
  - **Against the oracle:** worse on 6. The deployable and oracle weights agree on 27–62%.
  - **Against KC (descriptive):** better on 7, worse on none.
  - **Post hoc:** the oracle H hybrid is at TabPFN's level (worse on 2 only), so the loss is the
    selection.
- **Conclusion:** refuted. Weights chosen on the validation split's observed cells beat H
  everywhere and KC on 7, without the complete table. They fall short of TabPFN where a column
  has few selection cells or is categorical. ADR 0031 stays a benchmark output.

### E83 · TabPFN v2's classifier against TRIDENT's classification, on E71's folds (2026-10-27)

- **Status:** done (2026-10-27, 20:05 GMT-3). Pre-registered before the first fit, on the user's go ("vamos para o
  T40", 2026-10-27, before 19:40 GMT-3). T40.
- **Hypothesis:** none directional; a first strong-baseline reading for classification.
- **Scenarios:** TabPFN v2's classifier, untuned (E55's settings), on E71's 3-fold `build_folds`
  at seeds 42 and 7. That is 8 tables × 5 MCAR levels, 80 pairs.
  - Context: the training split, capped at 10,000 rows.
  - letter is out, since v2 allows 10 classes.
- **Measures and decision rule:** per level, TabPFN − TRIDENT (E71 arm A) test macro-F1, fold-paired
  and pooled over tables (48 pairs), with the verdict rule and a SESOI of 0.01. It is descriptive.
  It informs T40's choice of step zero's bar or a separate tier.
- **Sources:** `docs/tickets/classification-step-zero/03-tabpfn-classifier.md`;
  `scripts/experiments/tabpfn_classification.py`.
- **Results:**
  - 80 of 80.
  - **TabPFN − TRIDENT macro-F1:** +0.021, +0.019, +0.017, +0.024 and +0.024 at 0–80nan, "TabPFN
    ahead" at every level with both seeds agreeing.
  - **TRIDENT leads** on credit-g from 20nan and electricity from 60nan. Post hoc, there TabPFN
    predicts the majority class (credit-g accuracy 0.70 at 60–80nan), and TRIDENT's class-weighted
    loss trades accuracy for macro-F1.
- **Conclusion:** untuned TabPFN v2 is the stronger classifier on 8 of 9 tables. It qualifies as
  T40's strong baseline; where it joins is the user's call. A fair macro-F1 comparison should
  class-balance TabPFN too (step zero's design).

### E84 · Does the re-masking spread still rank errors under MNAR and MAR? (2026-10-27)

- **Status:** done, supported on the full pre-registered scope (2026-10-28, 01:42 GMT-3); it was partial from 2026-10-27, 22:56 GMT-3, until its remaining cells ran. The amended 8 variants read supported at 22:34 GMT-3; 4 of the 12 pre-registered variants did not run. Pre-registered before the first cell, on the user's go (2026-10-27,
  before 20:40 GMT-3). ADR 0030's follow-up.
- **Hypothesis:** the spread's within-column ranking of errors (E76) holds under self-masking MNAR
  and MAR.
- **Scenarios:**
  - **12 shifted variants at 60nan:** biodeg probit at slopes 0.25/0.5/1/2; vehicle, kc2 and
    spambase probit; `marf` for biodeg, kc2, vehicle, spambase and credit-g.
  - **Controls:** E79's MCAR twins, and the `marfctl` controls run here.
  - Seeds 101/202/303; 51 new cells with `--score_checkpoints --score_remask`.
- **Measures and decision rule:** within-column `num_rank`, a signal where the 95% interval over 15
  folds lies above 0 with seed agreement.
  - **Supported** with a signal on 10 or more of 12 under K and H and none against under K.
  - **Refuted** with 7 or fewer under K or any against.
  - **Mixed** otherwise.
  - Shifted minus control is descriptive.
- **Sources:** `docs/tickets/imputation-protocol/32-spread-mechanisms.md`;
  `scripts/experiments/spread_mechanisms.py`, `run_spread_mechanisms_queue.sh`; MLflow tag
  `experiment=spread-mechanisms-2026-10-27`.
- **Amendment (2026-10-27, 20:44 GMT-3, before any reading):** the study was cut so it ends before a
  store migration at about 23:00.
  - **Scope:** 8 shifted variants (MNAR: biodeg at slopes 0.5 and 2.0, vehicle, kc2; MAR: biodeg,
    kc2, vehicle, credit-g), 36 cells.
  - **The rule, scaled:** supported with a signal on 7 or more of 8 under K and H and none against;
    refuted with 4 or fewer or any against.
  - **Running:** four spambase cells already running are let finish, unread. No cell starts after
    22:45 GMT-3.
- **Results:** 36 of 36 in scope.
  - The within-column `num_rank` signals on 8 of 8 under K and H, ρ +0.10 to +0.52; none against.
  - **Against the control:** weaker on biodeg MNAR (−0.05 at slope 0.5, −0.11 at 2.0) and kc2 MAR
    (K); stronger on kc2 MNAR and vehicle MAR.
- **Conclusion at the partial stage (2026-10-27, 22:56 GMT-3, superseded below):** not complete.
  - On the 8 variants that ran, the ranking holds under MAR and self-masking MNAR at 60nan
    (biodeg, kc2, vehicle and credit-g).
  - The pre-registered study had 12 variants. spambase (MNAR and MAR) and biodeg's slopes 0.25 and
    1.0 did not run, so the study carries no verdict on its own scope; 11 cells remain.
  - ADR 0030 is not amended from it.
  - The user's instruction (2026-10-27): a study is not marked complete unless the evidence is
    undeniable.
- **Second amendment (2026-10-28, 00:30 GMT-3):** the full 12-variant scope is restored on the user's go, and the
  original rule will be read. The 11 remaining cells run under torch 2.11.0 (the first 40 ran
  under 2.5.1); no cell starts after 08:30 GMT-3 on 2026-10-28.
- **Results on the full scope:** 51 of 51 cells.
  - A signal on 12 of 12 under K and 12 of 12 under H, with none against; ρ +0.10 to +0.52 and
    the lowest lower bound +0.084.
  - **On biodeg the ranking weakens with the tilt:** shifted minus MCAR is −0.023, −0.049, −0.077
    and −0.111 at slopes 0.25 to 2.0.
  - **Conclusion:** supported. The spread's within-column ranking holds under one MAR draw and
    self-masking MNAR at 60nan on five tables, weakening as the tilt grows. Extending ADR 0030 is
    the user's decision. **Extended 2026-10-31 on the user's decision (ADR 0030, decision 7).**


### E85 · Does the occlusion map hold at 20nan and 80nan? (2026-10-27)

- **Status:** done (2026-10-28, 11:47 GMT-3): 20nan supported, 80nan refuted; all 60 cells ran. It was partial from 09:14 GMT-3, with 20nan at 10 of 30. Pre-registered before the first cell, on the same go. T38.
- **Hypothesis:** E78's map stays faithful, and recovers the synthetic blocks, at 20nan and 80nan.
- **Scenarios:** the ten tables at 20nan (real tables at 101/202/303) and at 80nan (E44's six at
  707/808/909; kr-vs-kp, spambase and credit-g at 101/202/303); synthblock at 707/808/909; 60
  cells. Each queue starts when E84's same-numbered queue ends.
- **Measures and decision rule:** E78's, applied to each rate separately. B is primary:
  **supported** if faithful on 7 or more of 9 and not faithful on none; **refuted** if faithful on
  4 or fewer. C, the AUROC above 0.8, is the gate. Thin support at 80nan reads inconclusive, as
  fixed in the ticket.
- **Sources:** `docs/tickets/imputation-interpretability/05-occlusion-map-grid.md`;
  `occlusion_map.py --study e85`, `run_occlusion_queue.sh` (`STUDY=e85`); MLflow tag
  `experiment=occlusion-map-grid-2026-10-27`.
- **Amendment (2026-10-27, 20:44 GMT-3):** not run tonight. Its chained waiters were stopped before
  any cell started, for the user's store migration. It stays pre-registered and waits for the
  user's go.
- **Second amendment (2026-10-28, 00:30 GMT-3):** running on the user's go, under torch 2.11.0, with each queue's
  80nan cells first and no cell after 08:30 GMT-3 on 2026-10-28. A rate that does not finish stays
  partial, with no verdict.
- **Results:** 40 of 60 cells, torch 2.11.0, the last one ending at 09:11 GMT-3.
  - **80nan (complete): refuted.** Faithful on 4 of 9 (pendigits, letter, electricity, vehicle;
    D +0.03 to +0.08). Not faithful on biodeg, kc2, spambase and credit-g; kr-vs-kp inconclusive.
  - **C at 80nan:** AUROC 0.853, above the bar, but below |Spearman|'s 0.878.
  - **20nan:** 10 of 30 cells, not read.
- **Conclusion:** the map's faithfulness holds up to 60nan (E78, E79). At 80nan it holds only on
  pendigits, letter, electricity and vehicle. The 20nan rate waits for its remaining 20 cells on the user's go.
- **Third amendment (2026-10-28, 10:00 GMT-3):** the 20nan rate's remaining 20 cells run on the
  user's go, under torch 2.11.0, with no deadline. The 20nan rule is read when all 30 have run.
- **Results on all 60 cells:**
  - **20nan: supported.** Faithful on 8 of 9 (kc2 inconclusive), none against; synthetic AUROC
    0.994.
  - **80nan: refuted,** as above.
  - **Faithful of 9 by rate:** 8, 9, 7 and 4 at 20, 40, 60 and 80nan (E85, E78, E79, E85).
- **Conclusion:** the occlusion map is faithful from 20 to 60nan (MCAR, K) and not at 80nan.

### E86 · Do gorgona8 and medusa1 give the same fold scores for the same cell? (2026-10-28)

- **Status:** done
- **Hypothesis:** the machine (RTX 3090 Ti against RTX 5090, same commit, torch 2.11.0+cu128 and
  packages) adds no systematic shift to a cell's fold scores. Bit identity is not expected across
  GPU architectures; the question is a zero-mean difference within the SESOI. If it holds, later
  studies may split their cells across the two by seed.
- **Scenarios:** MLflow off on both machines, so no run or mirror reaches the store.
  - Imputation, today's default, five folds: credit-g_20nan, kc2_60nan, vehicle_40nan,
    biodeg_40nan × seeds 101/202/303.
  - Classification, E71's arm A, three folds: vehicle_40nan, kc2_40nan, credit-g_20nan,
    biodeg_60nan × seeds 42/7/13.
  - One duplicate per task on each machine (credit-g_20nan s101, vehicle_40nan s42).
  - 26 cells a machine, two queues each, about 1 h.
- **Measures and decision rule:** per fold, medusa − gorgona8.
  - Imputation: relative, on the default output's induced `impute_score`, 60 pairs, SESOI 1%.
  - Classification: macro-F1, 36 pairs, SESOI 0.01.
  - The project's rule. *Equivalent* allows splitting by seed (both arms of a pair on one machine).
    *Better or worse* keeps each study on one machine. *None* is broken by the largest per-fold
    |difference| against the seed spread (E12's 0.007–0.014; E70's 0.0002–0.009).
  - Descriptive: the duplicates, the masked score, and the knn5 and hgb baselines (hgb's last
    digits differ between machines by design).
- **Results (2026-10-28, 15:55 GMT-3):** no verdict on either task.
  - Imputation: medusa − gorgona8 +0.59% [−0.61%, +1.78%] over 60 fold pairs.
    Classification: +0.0039 [−0.0066, +0.0145] over 36.
  - The largest per-fold |difference| is 0.164 (imputation) and 0.074 (classification), far
    outside the seed spread.
  - Both machines are bit-identical run to run, and the CPU baselines agree (hgb 0, knn5
    ≤0.0007).
- **Conclusion:** by the pre-registered tie-break, each study runs whole on one machine. The
  machine acts like another random draw of the same seed, so two studies can run in parallel,
  one per machine, but one study is not split across them. Splitting by seed would need a larger
  check that shows equivalence; the user decides.
- **Sources:** [cross-machine/01](tickets/cross-machine/01-gorgona8-medusa1.md);
  `scripts/experiments/cross_machine.py`, `run_cross_machine_queue.sh`; state in
  `/scratch2/diogoneiss/trident-2026-10-28-cross-machine/` and medusa1's
  `/scratch/diogoneiss/trident-2026-10-28-cross-machine/`.

### E87 · Does pre-training help classification with ten folds and five seeds? (2026-10-28 – 2026-10-29)

- **Status:** done
- **Hypothesis:** the paper's Table 4 pre-training gain (about +1.7 macro-F1 points) shows once the
  power is there. E71 found none with three folds and two seeds. This is T41's old-sweep half.
- **Scenarios:** E71's arms A (the old sweep's hyperparameters, `cosine_legacy`) and B
  (`EPOCHS_PRE 0`).
  - 9 tables × 5 levels × seeds 42/7/13/101/202, `--cv_folds 10`: 450 cells.
  - All on medusa1, eight queues; about 16–24 h.
- **Measures and decision rule:** per level, B − A on test macro-F1, pooled over the tables with
  one array per seed (450 fold pairs), the project's rule with SESOI 0.01.
  - **Supported** if A is higher at 3 or more of the 5 levels and B at none.
  - **Refuted** if A is higher at 1 level or none.
  - **Mixed** otherwise.
  - Read only with every cell done.
- **Results (2026-10-29, 03:37 GMT-3):** equivalent at every level.
  - B − A runs from −0.0035 [−0.0070, +0.0000] (60nan) to +0.0022 [−0.0006, +0.0049] (20nan), 450
    fold pairs a level. Every interval lies inside ±0.01.
  - A is higher at no level and B at no level: refuted.
- **Conclusion:** no pre-training gain on classification under the old sweep configuration. A
  gain of the paper's size (about +1.7 points) is excluded at every rate. T41's paper-parameters
  half is the open route.
- **Sources:** [classification-step-zero/04](tickets/classification-step-zero/04-tenfold-pretraining.md);
  `scripts/experiments/cls_tenfold.py`, `run_cls_tenfold_queue.sh`; MLflow
  `experiment=cls-tenfold-2026-10-28`.

### E88 · Does the occlusion map hold under MNAR and MAR? (2026-10-28)

- **Status:** done
- **Hypothesis:** the map, faithful from 20 to 60nan under MCAR (E78, E79, E85), stays faithful on
  E84's 12 MNAR and MAR variants at 60nan.
- **Scenarios:** 7 MNAR (biodeg at four slopes; vehicle, kc2 and spambase) and 5 MAR (`marf`)
  variants × seeds 101/202/303: 36 cells.
  - Today's default, read in place as E78.
  - No synthetic table, since C is MCAR-only.
  - All on gorgona8, four queues; about 3–4 h.
- **Measures and decision rule:** B, D on top 3, per variant over 15 folds (SESOI 0.01).
  - **Supported** if faithful on 10 or more of 12 and not faithful on none.
  - **Refuted** if faithful on 5 or fewer.
  - **Mixed** otherwise.
  - Descriptive: D against the MCAR twins (E79).
- **Results (19:48 GMT-3):** faithful on 11 of 12, not faithful on none (kc2_probit inconclusive)
  → supported.
  - Against the MCAR twins: self-masking weakens D on biodeg as the slope grows (−0.029 to −0.094),
    and MAR strengthens it on biodeg, vehicle and kc2 (+0.086 to +0.194).
- **Conclusion:** the occlusion map is faithful at 60nan under MNAR and MAR as well as MCAR. Its
  claim is "20–60nan MCAR, and 60nan MNAR/MAR, at K"; the 80nan limit stands.
- **Sources:** [imputation-interpretability/06](tickets/imputation-interpretability/06-occlusion-map-mechanisms.md);
  `occlusion_map.py --study e88`; MLflow `experiment=occlusion-mechanisms-2026-10-28`.

### E89 · Can fewer or better-fed choices close the deployable hybrid's gap to TabPFN? (2026-10-28)

- **Status:** done
- **Hypothesis:** E82's deployable hybrid lost to TabPFN on 5 of 10 because its per-column choices
  were noisy. Choosing less, or on more cells, closes that gap. This is a development read: the
  rules were written after E82, and E89 scores them on E82's seeds and H runs.
- **Scenarios:** E82's 30 cells, with TabPFN refit and no training. Four rules, none reading the
  complete table:
  - `column` (E82's own; the reproduction check);
  - `table` (one weight and one categorical pick per table);
  - `shrunk` (the primary: toward the equal blend with N0 = 50);
  - `pooled` (per column, on all five folds' validation cells).
- **Measures and decision rule:** E82's rule per rule: supported if better than H on 8 or more of
  10, worse on none, and worse than TabPFN on 2 or fewer; refuted if better than H on 5 or fewer,
  worse on 2 or more, or worse than TabPFN on 5 or more. If supported, the next step is a
  fresh-seed confirmation in E82's shape, with the user's go.
- **Results (22:44 GMT-3):** supported (development).
  - `column` reproduces E82: worse than TabPFN on 5, refuted.
  - **`shrunk` (primary):** better than H on 10 of 10, and worse than TabPFN on 2 (kr-vs-kp at 60
    and 80nan).
  - **`table`:** better than H on 10, and worse than TabPFN on none.
  - **`pooled`:** mixed, worse than TabPFN on 3.
- **Conclusion:** fewer choices close most of the deployable hybrid's gap to TabPFN. Shrinking
  closes the thin tables; one pick per table also closes kr-vs-kp. On E82's own seeds this is a
  development result, so ADR 0031 is unchanged. A fresh-seed confirmation with one pre-registered
  rule (`table` or `shrunk`) waits on the user.
- **Sources:** [imputation-protocol/33](tickets/imputation-protocol/33-hybrid-selection-rules.md);
  `scripts/experiments/hybrid_selection_rules.py`, `run_hybrid_selection_rules_queue.sh`.

### E90 · Does the deployable hybrid's `table` rule hold on fresh seeds? (2026-10-28 – 2026-10-29)

- **Status:** done
- **Hypothesis:** E89's `table` rule (one weight and one categorical pick per table, chosen on
  hidden observed validation cells) keeps the deployable hybrid at TabPFN's level on fresh seeds.
- **Scenarios:** E82's exact shape (H with the selection read, then TabPFN refit) on E82's 10 hard
  variants × seeds 4545/5656/6767: 30 cells, gorgona8.
- **Measures and decision rule:** `table` − H and `table` − TabPFN over 15 fold pairs (SESOI 1% of
  the opponent's mean).
  - **Supported** if better than H on 8 or more, worse on none, and worse than TabPFN on 2 or
    fewer.
  - **Refuted** if better than H on 5 or fewer, worse on 2 or more, or worse than TabPFN on 5 or
    more.
  - **Mixed** otherwise.
  - The other three rules are secondary. No cell starts after 07:00 (training) or 08:40 (refits)
    GMT-3 on 10-29, and a study cut there is partial.
- **Amendment 2026-10-29, 06:45 GMT-3 (E90 and E91, before any result was read):** the training
  deadline moves from 07:00 to 08:00. The queues ran slower than planned, and small E91 cells would
  have missed 07:00. A rescue runner trains the leftover cells once the four queues stop.
- **Results (2026-10-29, 07:37 GMT-3):** `table`: better than H on 9 of 10 (electricity_40nan no
  verdict), worse on none, and worse than TabPFN on none. Supported.
  - It is better than TabPFN on electricity_80nan, equivalent on 4, and without verdict on 5.
  - Secondary: `column` worse than TabPFN on 7 (refuted), `shrunk` on 4 (mixed), `pooled` on 4
    (mixed).
- **Conclusion:** the deployable hybrid with one weight and one categorical pick per table holds
  on fresh seeds: never worse than H or TabPFN on the 10 hard variants, with no complete table.
  E89's primary (`shrunk`) does not replicate. Adding a deployable output to ADR 0031 is the
  user's decision.
- **Sources:** [imputation-protocol/34](tickets/imputation-protocol/34-hybrid-confirmation.md);
  `scripts/experiments/hybrid_confirmation.py --study e90`, `run_hybrid_confirmation_queue.sh`.

### E91 · Does the deployable hybrid cost anything where it is not needed? (2026-10-28 – 2026-10-29)

- **Status:** done
- **Hypothesis:** on confirmation variants where E60's equal blend already beat TabPFN, the
  `table` hybrid costs nothing against H or TabPFN.
- **Scenarios:** E90's shape on biodeg_40nan, kc2_40nan, kc2_80nan, pendigits at 40/60/80nan and
  vehicle_40nan × seeds 4545/5656/6767: 21 cells, gorgona8, sharing E90's queues.
- **Measures and decision rule:**
  - **Supported** if worse than H on none and worse than TabPFN on 1 or fewer of 7.
  - **Refuted** if worse than H on 2 or more, or worse than TabPFN on 3 or more.
  - **Mixed** otherwise.
- **Results (2026-10-29, 07:37 GMT-3):** `table`: worse than H on none of 7 (better on 5),
  and worse than TabPFN on none (better on 6). Supported.
- **Conclusion:** the hybrid costs nothing where it is not needed. With E90 it is never worse
  than H or TabPFN on 17 variants.
- **Sources:** as E90, `--study e91`.

### E92 · Does TabPFN v2's classification lead hold on ten folds, and does class balancing close credit-g and electricity? (2026-10-28)

- **Status:** done, supported for both arms (2026-10-29, 21:50 GMT-3).
- **Hypothesis:** E83's lead (about +2 macro-F1 points at every level, 3 folds, 2 seeds) holds on
  E87's ten folds and five seeds. A class-balanced TabPFN also wins on credit-g and electricity,
  where E83's TabPFN predicted the majority class. T40.
- **Scenarios:** untuned TabPFN v2 (E83's settings), one fit per fold, predicted twice: plain and
  with `balance_probabilities`. It runs on E87's folds (`build_folds`, 10 folds, seeds
  42/7/13/101/202).
  - 8 tables (letter is out) × 5 levels × 5 seeds: 200 pairs, 2,000 fits.
  - medusa1, two GPU queues that start when E87's queues end.
- **Measures and decision rule:** per level, each arm − E87 arm A on test macro-F1, fold-paired,
  pooled over the 8 tables with one array per seed (400 fold pairs), the project's rule with SESOI 0.01.
  - Per arm: **supported** if TabPFN is ahead at 4 or more of 5 levels and TRIDENT at none;
    **refuted** if TabPFN is ahead at 1 level or none; **mixed** otherwise.
  - Balanced − plain per level, and per-table means: descriptive.
  - Read only with all 200 pairs and E87 done.
- **Amendment 2026-10-29:** GPU0 failed at 04:52 GMT-3 and CUDA is down on both GPUs. 85 pairs
  finished on the GPU and stand; 61 written from the CPU fallback are quarantined, unread (E86); the
  script now refuses to run without CUDA. The 115 missing pairs wait for the GPU; design unchanged.
- **Results:** 200 of 200 pairs, finished 2026-10-29 at 21:41 GMT-3, all on the GPU (115 rerun on
  GPU1 after the reboot). TabPFN − E87 arm A, test macro-F1, 400 fold pairs a level:
  - **plain:** +0.017, +0.010, +0.011, +0.012, +0.011 at 0–80nan, TabPFN ahead at 5 of 5, every seed
    agreeing: **supported**.
  - **balanced:** +0.018, +0.021, +0.020, +0.028, +0.037, ahead at 5 of 5: **supported**.
  - **balanced − plain:** +0.002 (equivalent) at 0nan, then +0.011, +0.009, +0.016, +0.026, ahead at
    every level with gaps.
  - **credit-g and electricity:** balancing removes TRIDENT's edge. credit-g balanced 0.669, 0.635,
    0.592, 0.573 against TRIDENT 0.641, 0.637, 0.569, 0.520 at 20–80nan (plain 0.619 to 0.454).
    electricity balanced 0.736, 0.678, 0.604 against TRIDENT 0.734, 0.678, 0.602 at 40–80nan, a tie.
  - TRIDENT is ahead on no level; per table it leads only kr-vs-kp at 0nan (0.995 against 0.994) and
    pendigits at 80nan (0.534 against 0.530).
- **Conclusion:** E83's lead holds with E87's power, and class balancing widens it as gaps grow:
  about +2 macro-F1 points at 20–40nan, +3.7 at 80nan. TRIDENT's only wins in E83 came from its
  class-weighted loss against an unbalanced TabPFN; balanced, TabPFN matches or beats it on every
  table. ADR 0032's strong tier for classification should use the balanced arm; that is the user's
  call.
- **Sources:** [classification-step-zero/05](tickets/classification-step-zero/05-tabpfn-tenfold.md);
  `tabpfn_classification.py --study e92`, `run_tabpfn_tenfold_queue.sh`; no MLflow runs.

### E93 · Does the deployable `table` hybrid hold under MNAR and MAR? (2026-10-29)

- **Status:** done
- **Hypothesis:** ADR 0031 decision 6's hybrid (H + TabPFN, one weight and one categorical pick per
  table, chosen on hidden observed validation cells) holds beyond MCAR.
- **Scenarios:** E84's 12 variants at 60nan (7 self-masking MNAR, 5 MAR) × seeds 4545/5656/6767,
  so 36 cells. This is E90's pipeline, on gorgona8.
- **Measures and decision rule:** E90's.
  - **Supported** if better than H on 8 or more of 12, worse on none, and worse than TabPFN on 2 or
    fewer.
  - **Refuted** if better than H on 5 or fewer, worse on 2 or more, or worse than TabPFN on 5 or
    more.
  - **Mixed** otherwise.
  - Descriptive: the MNAR and MAR splits.
  - Deadlines: training 18:00, refits 19:00 GMT-3.
- **Amendment 2026-10-29, 14:49 GMT-3 (before any result was read):** four cells failed on the
  leader's MLflow API while medusa1 rebooted (14:22–14:32). They are retrained once with the same
  seeds by a rescue runner, under the same deadline.
- **Results (16:03 GMT-3):** mixed.
  - `table` is better than H on 6 of 12 (the rule needed 8).
  - It is worse than H on spambase_probit (+0.0090) and worse than TabPFN on credit-g_marf
    (+0.0184).
  - It is better than TabPFN on 10 of 12. Under MNAR and MAR, H already leads TabPFN on most
    variants.
- **Conclusion:** decision 6's scope stays MCAR. Off MCAR the hybrid stays within 1% of H and beats
  TabPFN on 10 of 12, but it adds little over H.
- **Sources:** [imputation-protocol/35](tickets/imputation-protocol/35-hybrid-mechanisms.md);
  `hybrid_confirmation.py --study e93`, `run_hybrid_confirmation_queue.sh`.

### E94 · Is the machine's shift inside the SESOI? (2026-10-29)

- **Status:** done
- **Hypothesis:** the gorgona8 − medusa1 shift that E86 could not bound (+0.59%, +0.0039) lies
  inside the SESOI once there are enough fold pairs. If it does, a study's cells may be split
  between the machines by seed.
- **Scenarios:** MLflow off.
  - Imputation (default, five folds): 7 small-table variants × seeds 1–10, so 350 fold pairs.
  - Classification (E71's arm A, three folds): 5 variants × seeds 1–10, so 150 fold pairs.
  - 120 cells on each machine.
- **Measures and decision rule:** per fold, medusa − gorgona8, relative on imputation (SESOI 1%)
  and absolute macro-F1 (SESOI 0.01).
  - **Equivalent:** the split is allowed for that task.
  - **Anything else:** each study stays on one machine.
- **Results (17:53 GMT-3):**
  - **Classification:** +0.0009 [−0.0056, +0.0073], 150 pairs: equivalent.
  - **Imputation:** +0.54% [−0.06%, +1.13%], 350 pairs: no verdict. The upper bound passes 1%, and
    kc2_20nan carries the heavy tail.
- **Conclusion:** classification studies may be split between the servers by seed. Imputation
  studies still run whole on one machine.
- **Sources:** [cross-machine/02](tickets/cross-machine/02-equivalence.md);
  `cross_machine.py --study e94`, `run_cross_machine_e94_queue.sh`.

### E95 · Does the deployable `table` hybrid hold at 20nan? (2026-10-29)

- **Status:** done
- **Hypothesis:** at 20nan, where the model usually leads TabPFN, decision 6's hybrid costs
  nothing.
- **Scenarios:** the nine tables at 20nan × seeds 4545/5656/6767, so 27 cells. This is E90's
  pipeline, all on medusa1 GPU0.
- **Measures and decision rule:** E91's.
  - **Supported** if worse than H on none and worse than TabPFN on 1 or fewer of 9.
  - **Refuted** if worse than H on 2 or more, or worse than TabPFN on 3 or more.
  - **Mixed** otherwise.
  - Deadlines: training 02:00, refits 03:00 GMT-3 on 10-30.
- **Results (19:36 GMT-3):** supported. `table` is worse than H on none of 9 (better on 6) and
  worse than TabPFN on none (better on 6). All four rules are supported.
- **Conclusion:** the deployable hybrid costs nothing at 20nan. Extending decision 6 to 20nan is
  the user's decision. **Extended 2026-10-31 on the user's decision (ADR 0031).**
- **Sources:** [imputation-protocol/36](tickets/imputation-protocol/36-hybrid-20nan.md);
  `hybrid_confirmation.py --study e95`.

### E96 · Is the imputation shift inside the SESOI once kc2 is left out? (2026-10-29)

- **Status:** done
- **Hypothesis:** without kc2, whose folds made E94's imputation tail, the machine shift lies
  inside ±1%. A post hoc read of E94 gives −0.02% [−0.30%, +0.26%] on these five variants; this
  study re-runs them on fresh seeds.
- **Scenarios:** MLflow off. credit-g at 20/60nan, vehicle at 40/80nan and biodeg_40nan × seeds
  11–20, so 50 cells on each machine and 250 fold pairs.
- **Measures and decision rule:** medusa − gorgona8, relative, SESOI 1%. If equivalent, imputation
  studies on these tables may be split by seed; kc2 stays excluded.
- **Results (19:36 GMT-3):** equivalent, +0.04% [−0.30%, +0.38%] over 250 fold pairs.
- **Conclusion:** imputation studies on credit-g, vehicle and biodeg may split between the servers
  by seed. kc2 and the unchecked tables stay on one machine.
- **Sources:** [cross-machine/03](tickets/cross-machine/03-equivalence-without-kc2.md);
  `cross_machine.py --study e96`.

### E97 · Step zero Stage 1: the CPU bar on the sweep's folds (2026-10-29)

- **Status:** done
- **Hypothesis:** descriptive. How far untuned GBDTs with native NaN, and impute-then-learn arms,
  sit from TRIDENT's classification on the same folds, before Stage 4 tunes any of them.
- **Scenarios:** the sweep's 3 folds at seed 42 on all 45 variants. 20 arms a fold:
  - native NaN with HGB and LightGBM;
  - three imputers (mode+LightGBM, mean/mode, missForest), each with and without indicators, each
    followed by HGB, LightGBM and RandomForest.
  - All balanced and untuned, on gorgona8's CPU.
- **Measures:** (arm − TRIDENT) macro-F1 per level, against E71's arm A at seed 42 (the headline
  reference) and the old sweep (descriptive). Descriptive only, with no call.
- **Results (22:14 GMT-3, descriptive):** native/hgb − TRIDENT (E71 A, s42) is +0.007 (00nan), +0.015,
  +0.019, +0.033 and +0.032 (20–80nan), every interval with gaps above zero. The best arm is
  missForest + indicators + HGB at 20–60nan (up to +0.037), and native HGB at 80nan. The
  indicator contrast is a null-to-small MCAR control.
- **Conclusion:** untuned GBDTs lead the fork's TRIDENT classification by 1.5–3.3 points wherever
  there are gaps. Stage 4 tunes native HGB/LightGBM and missForest+ind+HGB as the bar.
- **Sources:** [classification-step-zero/06](tickets/classification-step-zero/06-cpu-bar.md);
  `scripts/experiments/cls_stage1_bar.py`.

### E98 · Step zero proper (H1c): does TRIDENT's classification lead survive a fair rerun? (2026-10-29 – 2026-10-30)

- **Status:** refuted
- **Hypothesis:** H1c. Tuned on validation only, TRIDENT leads the best tuned native-NaN GBDT at
  40, 60 and 80nan.
- **Scenarios:** all 45 variants, ten folds.
  - **TRIDENT:** an ADR 0029 study per variant, 20 trials of the `full` profile (20–60 epochs),
    ranked on mean validation macro-F1 at seed 42, then evaluated at seeds 42/7/13.
  - **The bar:** HGB and LightGBM, tuned the same way (20 trials, spaces in the ticket). Per
    variant, the one with the better validation score is used.
  - **References:** E87's arm A, the untuned fork budget; E92's TabPFN, the strong tier.
  - **Running:** six GPU queues over gorgona8 and medusa1; the cap is 2026-10-31 08:00.
- **Measures and decision rule:** tuned TRIDENT − bar, per level over 270 fold pairs, with the
  project's rule.
  - **Refuted** if the bar is higher at any of 40/60/80nan.
  - **Supported** if TRIDENT is higher at all three.
  - **Unconfirmed** otherwise.
- **Sources:** [classification-step-zero/07](tickets/classification-step-zero/07-step-zero.md);
  `scripts/experiments/stage4_trident.py`, `run_stage4_queue.sh`, `stage4_gbdt.py`, `stage4_tally.py`.
- **Results (2026-10-30 15:59 GMT-3):** all 45 variants, 270 fold pairs a level. Tuned TRIDENT − the bar:
  00nan −0.017 [−0.023, −0.011], 20nan −0.025 [−0.029, −0.020], 40nan −0.024 [−0.029, −0.019],
  60nan −0.032 [−0.039, −0.026], 80nan −0.030 [−0.035, −0.025]; every seed below zero at every level.
  - Against the untuned fork budget (E87 A): no verdict at 20–80nan, −0.004 at 00nan.
  - Against TabPFN: behind at every level (plain −0.010 to −0.020, balanced −0.020 to −0.035).
  - TRIDENT's mean is above the bar only on kc2 00/20nan, credit-g 40nan and kr-vs-kp 60nan.
  - 15 of 1350 folds collapsed.
- **Conclusion:** refuted. With validation-only tuning and the same budget, the GBDT bar leads at
  40, 60 and 80nan, and tuning leaves TRIDENT where the fork budget had it. What H1c becomes is the
  user's decision; no ADR changed.

### E100 · Does a steps-aware training batch help the small tables? (T14) (2026-10-30)

- **Status:** refuted
- **Hypothesis:** at BATCH 256 an epoch takes 2–3 steps on kc2, credit-g, vehicle and biodeg; a
  batch shrunk to give at least 8 steps (`--min_steps_per_epoch 8`) imputes them better.
- **Scenarios:** 16 variants (those four tables at 20–80nan) × seeds 42/7/13 × arms M (default)
  and S8, five folds, MLflow off; seed 42 on gorgona8, 7 and 13 on medusa1.
- **Measures and decision rule:** S8 − M on the induced `impute_score`, relative, 15 fold pairs a
  variant, 1% SESOI. Supported if better on 4 or more and worse on at most 1; refuted if better on
  at most 1; mixed otherwise.
- **Sources:** [imputation-protocol/37](tickets/imputation-protocol/37-steps-rule.md);
  `scripts/experiments/steps_rule.py`, `run_steps_rule_queue.sh`.
- **Results (2026-10-30 18:41 GMT-3):** all 96 cells. S8 − M: better on 0, equivalent on 1 (credit-g_80nan), no
  verdict on 11, worse on 4: credit-g_40nan +1.99%, credit-g_60nan +1.17%, biodeg_20nan +5.32%,
  biodeg_60nan +1.85%. The masked score is higher under S8 on 14 of 16.
- **Conclusion:** refuted. More steps at a smaller batch, with the learning rates unchanged, do not
  help the small tables. T14 closes; BATCH stays one value for every table, and the flag stays off.

### E101 · Does pendigits still gain from batch 1024 with the learning rates x4, and from a longer decode? (T11) (2026-10-30)

- **Status:** supported
- **Hypothesis:** E28's Q4 still helps pendigits on today's defaults, and a 600-epoch decode adds
  to it.
- **Scenarios:** pendigits 20–80nan × seeds 42/7/13 × arms M, P (BATCH 1024, LR x4) and P600 (P with
  EPOCHS_DECODE 600), five folds, MLflow off; seed 42 on gorgona8, 7 and 13 on medusa1.
- **Measures and decision rule:** P600 − M on the induced `impute_score`, relative, 15 fold pairs,
  1% SESOI. Supported if better on 2 or more of 4 and worse on none; refuted if better on none.
- **Sources:** [imputation-protocol/38](tickets/imputation-protocol/38-large-batch.md);
  `scripts/experiments/large_batch.py`, `run_large_batch_queue.sh`.
- **Results (2026-10-30 23:13 GMT-3):** all 36 cells. P600 − M: 20nan −5.37%, 40nan −4.27%, 60nan −1.19% (better),
  80nan +0.16% (equivalent). P − M: better at 20–60nan (−3.39%, −2.53%, −0.88%), worse at 80nan
  (+0.37%).
- **Conclusion:** supported. On today's defaults pendigits still gains from batch 1024 with the
  learning rates x4, and more with a 600-epoch decode. A fresh-seed confirmation comes before any
  ADR; no default changed.

### E102 · Does E101's pendigits gain replicate on fresh seeds? (2026-10-30 – 2026-10-31)

- **Status:** not replicated
- **Hypothesis:** P600 (BATCH 1024, LR x4, EPOCHS_DECODE 600) stays better than the default on
  pendigits on seeds E101 never saw.
- **Scenarios:** pendigits 20–80nan × seeds 7878/8989/9090 × arms M and P600, five folds, MLflow off;
  7878 on gorgona8, 8989 and 9090 on medusa1.
- **Measures and decision rule:** P600 − M on the induced `impute_score`, relative, 15 fold pairs,
  1% SESOI. Replicated if better on 2 or more of 4 and worse on none; not replicated if better on
  none or worse on any; partial otherwise.
- **Sources:** [imputation-protocol/39](tickets/imputation-protocol/39-large-batch-confirmation.md);
  `scripts/experiments/large_batch.py --study e102`.
- **Results (2026-10-31 01:09 GMT-3):** all 24 cells. P600 − M: 20nan −5.84%, 40nan −4.21%, 60nan −1.18% (better), 80nan
  +0.42% (worse, every seed above zero, under the 1% SESOI).
- **Conclusion:** not replicated by the pre-registered rule (worse on one). The 20–60nan gains
  replicate at E101's sizes; at 80nan the large batch costs a little. No ADR proposal follows from
  this rule.

### E103 · Does the large batch and longer decode help letter and electricity? (2026-10-31)

- **Status:** letter mixed; electricity refuted
- **Hypothesis:** E101's P600 (BATCH 1024, LR x4, EPOCHS_DECODE 600) beats the default on the other
  two tables where batch 1024 keeps enough steps an epoch.
- **Scenarios:** letter and electricity 20–80nan × seeds 42/7/13 × arms M and P600, five folds,
  MLflow off; 42 on gorgona8, 7 and 13 on medusa1; no cell starts after 2026-10-31 09:00 GMT-3.
- **Measures and decision rule:** P600 − M on the induced `impute_score`, relative, 15 fold pairs,
  1% SESOI; per table, supported if better on 2 or more of 4 and worse on none, refuted if better
  on none, mixed otherwise.
- **Sources:** [imputation-protocol/40](tickets/imputation-protocol/40-large-batch-large-tables.md);
  `scripts/experiments/large_batch.py --study e103`.
- **Results (2026-10-31 07:36 GMT-3):** all 48 cells, inside the cap. letter: 20nan −2.90%, 40nan −1.46% (better),
  60nan −0.13% (equivalent), 80nan +0.21% (worse). electricity: 20nan +0.09%, 40nan +0.80% (no
  verdict), 60nan −0.09%, 80nan −0.02% (equivalent).
- **Conclusion:** letter mixed, electricity refuted. With E101 and E102: the large batch helps
  pendigits and letter at 20–40nan and fades or costs a little by 60–80nan; it does nothing on
  electricity. No default change follows; the user decides whether anything does.

### E104 · Does the large batch hold on pendigits and letter at 20–40nan, on fresh seeds? (2026-10-31)

- **Status:** replicated
- **Hypothesis:** the scope E101–E103 suggest, chosen after those results, holds on unseen seeds:
  P600 beats the default on pendigits and letter at 20 and 40nan.
- **Scenarios:** those 4 variants × seeds 1357/2468/3579 × arms M and P600, five folds, MLflow off;
  1357 on gorgona8, 2468 and 3579 on medusa1.
- **Measures and decision rule:** P600 − M on the induced `impute_score`, relative, 15 fold pairs,
  1% SESOI. Replicated if better on 3 or more of 4 and worse on none; not replicated if better on 1
  or fewer or worse on any; partial otherwise.
- **Sources:** [imputation-protocol/41](tickets/imputation-protocol/41-large-batch-rule.md);
  `scripts/experiments/large_batch.py --study e104`.
- **Results (2026-10-31 12:58 GMT-3):** all 24 cells. P600 − M: pendigits_20nan −5.93%, pendigits_40nan −4.10%,
  letter_20nan −3.25%, letter_40nan −1.54%, all better with every seed below zero.
- **Conclusion:** replicated. The rule chosen from E101–E103 holds on unseen seeds; an ADR proposal
  for these four variants goes to the user. **ADR 0036 accepted 2026-10-31; the four promoted files carry P600.**

### E105 · Does the re-masking spread still rank errors under MNAR and MAR at 40nan? (2026-10-31)

- **Status:** supported
- **Hypothesis:** E84's result (the spread's within-column ranking holds under MAR and self-masking
  MNAR) holds at 40nan too.
- **Scenarios:** E84's 12 shifted variants at 40nan (new data files), their MCAR twins and `marfctl`
  controls, seeds 101/202/303, 63 cells, MLflow off, medusa1.
- **Measures and decision rule:** E84's: a signal on 10 or more of 12 under K and H and none against
  → supported; 7 or fewer under K or any against → refuted; mixed otherwise.
- **Sources:** [imputation-protocol/42](tickets/imputation-protocol/42-spread-40nan.md);
  `scripts/experiments/spread_40nan.py`, `run_spread_40nan_queue.sh`.
- **Results (2026-10-31 12:11 GMT-3):** all 63 cells. Signal on 12 of 12 under K and under H, none against; ρ
  +0.11 to +0.54 under K, +0.10 to +0.53 under H. On biodeg, shifted minus MCAR is +0.002, +0.001, −0.021, −0.080 at slopes 0.25–2.0.
- **Conclusion:** supported. The spread's ranking holds under MAR and self-masking MNAR at 40nan as
  at 60nan, weakening with the tilt. Extending ADR 0030's decision 7 to 40nan is the user's decision. **Extended 2026-10-31 on the user's decision (ADR 0030, decision 7).**

### E99 · Does TRIDENT generally beat MLP, SAINT and TabNet on classification at 40–80nan? (2026-10-31 – 2026-11-01)

- **Status:** supported (numbered when drafted on 2026-10-30; pre-registered 2026-10-31).
- **Hypothesis:** the user's claim: TRIDENT, tuned on validation (E98), beats deep tabular models
  trained per dataset (MLP, SAINT, TabNet), tuned the same way, at 40, 60 and 80nan.
- **Scenarios:** 27 variants × 3 models, each a 20-trial TPE study on seed 42's validation macro-F1
  and evaluations at seeds 42/7/13 on ten folds; TRIDENT's folds from E98. pytorch-widedeep 1.5.0;
  medusa1 and gorgona8 by unit; no unit starts after 2026-11-01 08:00 GMT-3.
- **Measures and decision rule:** TRIDENT − baseline test macro-F1, 270 fold pairs a level, the
  project's rule. TRIDENT leads a baseline if higher at 2 or more of 3 levels and lower at none.
  Supported if it leads all three; refuted if any baseline is higher at 2 or more levels; mixed
  otherwise.
- **Sources:** [classification-step-zero/08](tickets/classification-step-zero/08-deep-baselines.md);
  `scripts/experiments/deep_baselines.py`, `run_deep_baselines_queue.sh`.
- **Results (2026-11-01 05:57 GMT-3):** all 81 units. TRIDENT − MLP +0.013, +0.008, −0.001 (no verdict) at 40/60/80nan;
  − SAINT +0.036, +0.036, +0.029; − TabNet +0.111, +0.106, +0.091. TabNet is the weakest baseline by
  far (mean 0.47–0.64), though not collapsed.
- **Conclusion:** supported: TRIDENT leads all three by the majority rule. The margin over MLP is about
  a point and vanishes at 80nan; a report states it and does not lean on the TabNet margin.

### E107 · The deep baselines at 00 and 20nan (descriptive) (2026-11-01)

- **Status:** done (descriptive)
- **Question:** does TRIDENT also lead MLP, SAINT and TabNet with few gaps (E99 covered 40–80nan)?
- **Scenarios:** E99's 3 models × the 18 variants at 00 and 20nan, E99's recipe; TRIDENT from E98;
  both machines; no unit starts after 2026-11-02 08:00 GMT-3.
- **Measures:** TRIDENT − baseline test macro-F1, 270 fold pairs a level, the project's rule;
  descriptive, no primary call.
- **Sources:** [classification-step-zero/10](tickets/classification-step-zero/10-deep-baselines-low-missingness.md);
  `deep_baselines.py --study e107`.
- **Results (2026-11-01 16:15 GMT-3):** all 54 units. TRIDENT − MLP −0.012 (00nan, MLP higher), +0.009 (20nan); − SAINT
  +0.006, +0.029; − TabNet +0.055, +0.108; every call with seed agreement.
- **Conclusion (descriptive):** with E99, TRIDENT leads all three from 20 to 60nan, ties MLP at
  80nan, and trails MLP on the complete tables.

### E106 · Was E99's TabNet undertrained? Its configuration with a bigger budget (2026-11-01)

- **Status:** holds (E99's TabNet reading)
- **Hypothesis to rule out:** E99's TabNet margin (+0.09 to +0.11) is a budget artefact.
- **Scenarios:** E99's best TabNet configuration per variant (27 at 40–80nan), retrained with batch
  256, up to 400 epochs and patience 50, seeds 42/7/13, ten folds; no new search (the user's
  choice, on a probe pricing a re-tune at ~190 GPU-hours).
- **Measures and decision rule:** TRIDENT − TabNet-B, 270 fold pairs a level; E99's TabNet reading
  holds if TRIDENT leads by E99's rule. TabNet-B − TabNet is descriptive.
- **Sources:** [classification-step-zero/09](tickets/classification-step-zero/09-tabnet-budget.md);
  `deep_baselines.py --study e106`.
- **Results (2026-11-01 14:39 GMT-3):** all 27 units. TRIDENT − TabNet-B +0.096, +0.098, +0.076 at 40/60/80nan, every
  seed above zero. TabNet-B − TabNet +0.015, +0.008, +0.016.
- **Conclusion:** E99's TabNet margin is not a budget artefact; TRIDENT still leads by about 0.08–0.10.

### E108 · The thesis tables' cells ADR 0036 changed, rerun on today's default (2026-11-01 – 2026-11-02)

- **Status:** done (a rerun for reporting, not a hypothesis test).
- **Scenarios:** pendigits_20nan and letter_20nan at 101/202/303 and 42/7/13; pendigits_40nan and
  letter_40nan at 707/808/909; today's default, five folds, `--score_checkpoints
  --score_calibrated`, MLflow tag `experiment=adr36-thesis-2026-11-01`.
- **Measures:** the thesis tables (`thesis_table.py`, `tabpfn_report.py`) rebuilt with these runs,
  before and after.
- **Sources:** [imputation-protocol/43](tickets/imputation-protocol/43-adr36-thesis-cells.md).
- **Results (2026-11-02 02:49 GMT-3):** 21 cells on gorgona8 (medusa1's first 18 set aside: its kNN baselines differ
  from E41's). K − TabPFN on pendigits_20nan +0.012 → −0.008 (101/202/303) and +0.025 → −0.007 (42/7/13);
  letter_20nan −0.021 → −0.033 and +0.005 → −0.032. Development K vs TabPFN 8/6/7 → 9/6/6; the 42/7/13 set
  grows to 18 variants. No other variant moved.

### E109 · Does the large batch help pendigits_60nan on fresh seeds? (2026-11-01)

- **Status:** supported
- **Hypothesis:** E101's and E102's −1.2% on pendigits_60nan under P600 replicates on unseen seeds.
- **Scenarios:** pendigits_60nan × seeds 2121/3232/4343 × arms M and P600, five folds, MLflow off,
  medusa1.
- **Measures and decision rule:** P600 − M on the induced `impute_score`, relative, 15 fold pairs, 1%
  SESOI; supported if better.
- **Sources:** [imputation-protocol/44](tickets/imputation-protocol/44-large-batch-pendigits-60nan.md);
  `large_batch.py --study e109`.
- **Results (2026-11-01 22:42 GMT-3):** P600 − M −1.34% [−1.66%, −1.02%], seeds −0.99%, −1.49%, −1.54%: better.
- **Conclusion:** supported; adding pendigits_60nan to ADR 0036 is the user's decision. **Added 2026-11-02 on the user's decision (ADR 0036 amended; verified identical to E109's P600 cell).**

### E110 · Does the re-masking spread still rank errors under MNAR and MAR at 20nan? (2026-11-01 – 2026-11-02)

- **Status:** supported
- **Hypothesis:** E84's and E105's result holds at 20nan.
- **Scenarios, measures and rule:** E105's at 20nan (63 cells, medusa1, MLflow off); no cell starts after
  2026-11-02 08:30 GMT-3. **Cap removed 2026-11-02 00:04 GMT-3 on the user's word, before any result.**
- **Sources:** [imputation-protocol/45](tickets/imputation-protocol/45-spread-20nan.md);
  `spread_40nan.py --level 20`.
- **Results (2026-11-02 05:04 GMT-3):** 63 cells; a signal on 12 of 12 under K and H, none against; ρ +0.14 to +0.55.
  On biodeg the ranking does not weaken with the tilt at 20nan.
- **Conclusion:** supported; extending ADR 0030's decision 7 to 20nan is the user's decision. **Extended 2026-11-03 on the user's decision (ADR 0030, decision 7).**

### E111 · E99 on fresh seeds: does TRIDENT still lead MLP and SAINT at 40–80nan? (2026-11-02)

- **Status:** replicated
- **Hypothesis:** E99's reading holds on seeds 5151/6262/7373, with no re-tuning of either side.
- **Scenarios:** 27 variants at 40–80nan; TRIDENT (E98's configurations) and MLP and SAINT (E99's)
  evaluated at the three seeds, ten folds; both machines; no item starts after 2026-11-02 08:30 GMT-3. **Cap removed 2026-11-02 00:04 GMT-3 on the user's word, before any result.**
- **Measures and decision rule:** E99's; replicated if TRIDENT leads both MLP and SAINT.
- **Sources:** [classification-step-zero/11](tickets/classification-step-zero/11-deep-baselines-fresh-seeds.md).
- **Results (2026-11-02 05:04 GMT-3):** TRIDENT − MLP +0.009, +0.007, −0.000 (no verdict) at 40/60/80nan; − SAINT +0.035,
  +0.035, +0.029.
- **Conclusion:** replicated; E99's reading holds on seeds it never used.

### E112 · Does an EMA target make classification pre-training help? (T13) (2026-11-02)

- **Status:** mixed
- **Hypothesis:** with an EMA teacher as the target (`PRETRAIN_OBJECTIVE embedding_ema`), pre-training
  beats no pre-training on classification, where E87 found the legacy objective gave nothing.
- **Scenarios:** E87's protocol (old sweep configuration, ten folds, 45 variants, seeds
  42/7/13/101/202); arm E new, arms A and B from E87 (B rerun on gorgona8 at seed 202, beside its E).
- **Measures and decision rule:** E − B per level, 450 fold pairs, SESOI 0.01; supported if E is
  higher at 3 or more of 5 levels and lower at none, refuted if higher at 1 or fewer. E − A descriptive.
- **Sources:** [classification-step-zero/12](tickets/classification-step-zero/12-ema-target.md). **Amended 2026-11-02 11:28 GMT-3:** a NaN bug (the teacher read gaps as NaN) fixed and the study relaunched from scratch under tag `cls-ema-v2-2026-11-02`; design and rule unchanged. **Second amendment 2026-11-02 14:31 GMT-3:** seed 202 moved whole to medusa1 (gorgona8 about 3x slower an E cell), against E87's B there; gorgona8's cells unread.
- **Results (2026-11-02 22:34 GMT-3):** 225 E cells. E − B: 00nan +0.0012, 20nan +0.0014 (equivalent), 40nan +0.0050, 60nan
  +0.0085 (E higher), 80nan +0.0036 (equivalent). E − A: E higher at 40nan (+0.004), equivalent elsewhere.
- **Conclusion:** mixed. The EMA target is the first pre-training to move classification (40–60nan), by
  less than the SESOI; the user decides between a fresh-seed check and closing T13.

### E113 · Does the bigger encoder still help pendigits and letter at 40–60nan on today's defaults? (T32) (2026-11-02 – 2026-11-03)

- **Status:** supported
- **Hypothesis:** ADR 0018's bigger encoder improves pendigits and letter at 40 and 60nan over today's
  defaults (ADR 0036's P600 included), as E59 saw over the older ones.
- **Scenarios:** those 4 variants × seeds 42/7/13 × arms M and BIG, five folds, MLflow off, gorgona8.
- **Measures and decision rule:** BIG − M on the induced `impute_score`, relative, 15 fold pairs, 1%
  SESOI; supported if better on 2 or more of 4 and worse on none, refuted if better on none.
- **Sources:** [imputation-protocol/46](tickets/imputation-protocol/46-bigger-encoder-large-tables.md);
  `large_batch.py --study e113`.
- **Results (2026-11-03 01:44 GMT-3):** BIG − M: pendigits_40nan −6.04%, pendigits_60nan −3.14%, letter_40nan −5.47%,
  letter_60nan −1.12%, all better with every seed below zero.
- **Conclusion:** supported; a fresh-seed confirmation (E116) before an ADR for the user.

### E114 · Does the EMA target's gain at 40–60nan replicate on fresh seeds? (2026-11-02 – 2026-11-03)

- **Status:** partial
- **Hypothesis:** E112's E − B gains at 40 and 60nan hold on seeds 3131/4141/5252.
- **Scenarios:** 18 variants at 40/60nan × 3 seeds × arms E and B, E87's protocol, medusa1.
- **Measures and decision rule:** E − B per level, 270 fold pairs, SESOI 0.01; replicated if E higher at
  both levels, not replicated if at neither or B higher at either, partial otherwise.
- **Sources:** [classification-step-zero/13](tickets/classification-step-zero/13-ema-target-confirmation.md).
- **Results (2026-11-03 02:14 GMT-3):** E − B 40nan +0.0086 (no verdict, seed 5252 −0.0005), 60nan +0.0083 (E higher).
- **Conclusion:** partial; T13 closes for classification (a small, sub-SESOI gain at 40–60nan), no ADR.

### E115 · TRIDENT against MLP and SAINT under MAR and MNAR at 60nan (descriptive) (2026-11-03)

- **Status:** done (descriptive)
- **Question:** does E99's MCAR picture (TRIDENT ahead of MLP and SAINT at 60nan) hold under MAR and
  self-masking MNAR?
- **Scenarios:** 4 MNAR and 6 MAR variants at 60nan, each side with its MCAR sibling's tuned
  configuration (E98, E99), seeds 42/7/13, ten folds, medusa1.
- **Measures:** per mechanism, TRIDENT − baseline test macro-F1, the project's rule; descriptive.
- **Sources:** [classification-step-zero/14](tickets/classification-step-zero/14-deep-baselines-mar-mnar.md).
- **Results (2026-11-03 01:19 GMT-3):** TRIDENT − SAINT +0.045 (MNAR), +0.043 (MAR), TRIDENT higher; − MLP +0.011 (MAR, TRIDENT
  higher), +0.006 (MNAR, no verdict: one seed below zero).

### E116 · Does the bigger encoder's gain on pendigits and letter at 40–60nan replicate on fresh seeds? (2026-11-03)

- **Status:** replicated
- **Hypothesis:** E113's BIG − M gains hold on seeds 6161/7171/8181.
- **Scenarios:** the 4 variants × 3 seeds × arms M and BIG, five folds, MLflow off; 6161 on gorgona8,
  7171/8181 on medusa1.
- **Measures and decision rule:** BIG − M, relative, 15 fold pairs, 1% SESOI; replicated if better on 3 or
  more of 4 and worse on none.
- **Sources:** [imputation-protocol/47](tickets/imputation-protocol/47-bigger-encoder-confirmation.md).
- **Results (2026-11-03 04:37 GMT-3):** BIG − M pendigits_40nan −6.26%, pendigits_60nan −3.09%, letter_40nan −5.45%, letter_60nan
  −1.23%, all better, every seed below zero.
- **Conclusion:** replicated; ADR 0037 is proposed for the user.

### E117 · Does the bigger encoder help pendigits and letter at 80nan? (2026-11-03)

- **Status:** mixed
- **Hypothesis:** BIG beats today's default at 80nan too (ADR 0037's proposal stops at 60nan).
- **Scenarios:** pendigits_80nan and letter_80nan × seeds 42/7/13 × M and BIG, five folds; 42 on gorgona8,
  7/13 on medusa1.
- **Measures and decision rule:** BIG − M, relative, 15 fold pairs, 1% SESOI; supported if better on both,
  refuted if on neither.
- **Sources:** [imputation-protocol/48](tickets/imputation-protocol/48-bigger-encoder-80nan.md).
- **Results (2026-11-03 06:09 GMT-3):** BIG − M pendigits_80nan −0.39% (better), letter_80nan +0.37% (worse).
- **Conclusion:** mixed, both under the SESOI; ADR 0037 keeps its 40–60nan scope.

### E118 · Does pre-training help classification under the upstream code's defaults? (2026-11-03)

- **Status:** refuted
- **Hypothesis:** the paper's Table 4 pre-training gain (about +1.7 macro-F1) shows under the upstream
  code's built-in defaults (40/40 epochs), where E87's old sweep (300/150) showed none. The paper's tuned
  per-dataset values are not in the repository and stay untested.
- **Scenarios:** arms A (`EPOCHS_PRE 40`) and B (`EPOCHS_PRE 0`), both `EPOCH_FINE 40`, `cosine_legacy`;
  9 tables × 5 levels × seeds 42/7/13/101 (medusa1) and 202 (gorgona8), ten folds; 450 cells.
- **Measures and decision rule:** E87's: B − A on test macro-F1, 450 fold pairs a level, SESOI 0.01;
  supported if A is higher at 3 or more of 5 levels and B at none, refuted if at 1 or none.
- **Sources:** [classification-step-zero/15](tickets/classification-step-zero/15-upstream-defaults-pretraining.md), T41.
- **Results (2026-11-03 14:26 GMT-3):** B − A equivalent at every level (inside ±0.01), from −0.0009 (60nan) to +0.0023
  (00nan); A higher at no level, B at none. 450 cells, none failed.
- **Conclusion:** refuted; no pre-training gain under the upstream defaults, as under E87's old sweep. The
  paper's tuned per-pair values stay untested.

### E119 · Does ADR 0037's bigger encoder help pendigits and letter under MAR and MNAR? (2026-11-03)

- **Status:** holds (MAR and MNAR)
- **Hypothesis:** BIG's MCAR gain (E113, E116) holds on MAR (`marf`) and MNAR (`probit`) variants at 40–60nan.
- **Scenarios:** 8 new variants × arms M (sibling's configuration, encoder undone) and BIG × seeds 42
  (gorgona8), 7/13 (medusa1), five folds, MLflow off.
- **Measures and decision rule:** BIG − M, relative, 15 fold pairs, 1% SESOI; per mechanism, holds if better on
  3 or more of 4 and worse on none, does not hold if better on 1 or fewer or worse on any.
- **Sources:** [imputation-protocol/49](tickets/imputation-protocol/49-bigger-encoder-mar-mnar.md).
- **Amendment (2026-11-03 18:56 GMT-3):** the pair `letter_probit_60nan` seed 42 moved from gorgona8 to medusa1
  (both arms there) to finish sooner; same cells and rule.
- **Results (2026-11-03 19:54 GMT-3):** BIG − M better on 4 of 4 MAR variants (−3.6% to −5.9%) and 4 of 4 MNAR (−1.8% to
  −6.9%), worse on none; every seed mean negative.
- **Conclusion:** ADR 0037's encoder helps pendigits and letter at 40–60nan under MAR and MNAR as under MCAR;
  the ADR's scope is the user's decision.

### E120 · Does TRIDENT lead MLP under MNAR on fresh seeds? (2026-11-03)

- **Status:** no verdict
- **Hypothesis:** TRIDENT − MLP test macro-F1 under MNAR is positive, as under MCAR and MAR (E115 left it
  without a verdict).
- **Scenarios:** E115's 10 variants at 60nan, seeds 5151/6262/7373, ten folds, MCAR siblings' tuning, medusa1.
- **Measures and decision rule:** TRIDENT − MLP under MNAR, 120 fold pairs, SESOI 0.01: supported if TRIDENT
  higher, refuted if MLP higher, tie if equivalent.
- **Sources:** [classification-step-zero/16](tickets/classification-step-zero/16-trident-mlp-mnar-fresh-seeds.md).
- **Results (2026-11-03 16:03 GMT-3):** TRIDENT − MLP under MNAR +0.0025 [−0.0090, +0.0141], seeds all positive, no
  verdict; SAINT under MNAR, and both under MAR, TRIDENT higher as in E115.
- **Conclusion:** no verdict; with E115, no lead over MLP can be claimed under MNAR.

### E121 · Does ADR 0018's bigger encoder help pendigits and letter at 20nan under MAR and MNAR? (2026-11-03)

- **Status:** holds (MAR and MNAR)
- **Hypothesis:** the bigger encoder's MCAR gain at 20nan (E38) holds on MAR (`marf`) and MNAR (`probit`), as
  E119 found at 40–60nan.
- **Scenarios:** 4 variants × arms M (sibling's configuration, encoder undone) and BIG × seeds 42 (gorgona8),
  7/13 (medusa1), five folds, MLflow off.
- **Measures and decision rule:** BIG − M, relative, 15 fold pairs, 1% SESOI; per mechanism, holds if better on
  both and worse on none, does not hold if better on neither or worse on any.
- **Sources:** [imputation-protocol/50](tickets/imputation-protocol/50-bigger-encoder-20nan-mar-mnar.md).
- **Amendment (2026-11-03 22:03 GMT-3):** the pair `letter_probit_20nan` seed 42 moved from gorgona8 to medusa1
  (both arms there) to finish sooner; same cells and rule.
- **Results (2026-11-03 22:47 GMT-3):** BIG − M better on 2 of 2 MAR variants (−4.6%, −5.8%) and 2 of 2 MNAR (−5.0%, −6.5%),
  worse on none; every seed mean negative.
- **Conclusion:** ADR 0018's encoder helps pendigits and letter at 20nan under MAR and MNAR as under MCAR; the
  ADR's scope is the user's decision.

### E122 · C15 Stage 0: which MNAR variants carry informative missingness (gate G2)? (2026-11-03)

- **Status:** invalid (G2's positive controls fail on 2 of 3)
- **Hypothesis:** the indicators lower a GBDT's validation log loss by at least 2% on the positive controls (F5)
  and on some self-masking (F1) and outcome-dependent (F3) variants, which then form C15's primary set P.
- **Scenarios:** 19 candidates (F1 7, F2 3, F3 6, F5 3) × 15 cells (seeds 42/7/13 × 5 folds, the decision mode's
  folds), missForest fills fitted on training rows, CPU on gorgona8; plus the driving-column table.
- **Measures and decision rule:** relative drop in validation log loss with the indicators; informative if the
  mean is ≥ 0.02 with the 95% t interval above 0; every F5 must pass or C15 stops.
- **Sources:** [c15-mnar-prediction/01](tickets/c15-mnar-prediction/01-stage0.md),
  [plan](plans/2026-11-03-c15-mnar-prediction.md).
- **Results (2026-11-03 23:45 GMT-3):** F5 controls: spambase passes, biodeg (+0.038 [−0.022, +0.097]) and kc2 (+0.102
  [−0.020, +0.224]) do not; F1 passes on biodeg_probit_60nan only; F3 and F2 all pass (descriptive, since G2 is invalid).
- **Conclusion:** by the pre-registered rule C15 stops at Stage 0; a continuation needs a new pre-registration.

### E123 · C15's gate G2 again, read out of fold over every training and validation row (2026-11-03)

- **Status:** valid; P = 5 variants
- **Hypothesis:** with about 8 times the rows per cell, the positive controls (F5) clear G2's rule, and the gate
  defines C15's primary set P.
- **Scenarios:** E122's 19 candidates × 15 cells; per cell, missForest fitted on the training and validation rows'
  features, the GBDT pair and the probe read on 5 inner folds, test rows unread. A deviation chosen after E122.
- **Measures and decision rule:** as E122 (mean drop ≥ 0.02, 95% t interval above 0; every F5 must pass); if the
  controls fail again, C15 stops at Stage 0 for good.
- **Sources:** [c15-mnar-prediction/02](tickets/c15-mnar-prediction/02-g2-out-of-fold.md).
- **Results (2026-11-04 00:12 GMT-3):** F5 controls pass 3 of 3 (+0.043, +0.055, +0.085); P = biodeg_probit_60nan,
  vehicle_probit_60nan and the odds-3 outcome variants of biodeg, kc2, spambase; F2 passes at slopes 1.0 and 2.0.
- **Conclusion:** G2 holds; C15's primary set is fixed. Five of seven self-masking variants carry too little
  signal for prediction; the outcome-dependent family carries a lot (+0.76 to +0.85 at odds 3).

### E124 · C15 Stage 1: gate G1 on the positive controls, and A1 against A2 on the development set (2026-11-04)

- **Status:** done: G1 failed (1 of 3); Stage 1b descriptive
- **Hypothesis:** on F5 the indicator arm beats MICE without one and A1's direct contrast on the noise column is
  positive (G1); the development set gives A1 − A2 estimates before confirmation.
- **Scenarios:** 1a: A1, A2, A4:0–4 on F5's three controls, seed 42 (21 cells); 1b: A1, A2 on 23 development
  variants × seeds 42/7/13 (138 cells); five folds, `embedding_normalized`, gorgona8 seed 42, medusa1 the rest.
- **Measures and decision rule:** G1 passes if, on at least 2 of 3 controls, A2 − A4 relative log loss is below 0
  and A1's noise-column contrast above 0 (Nadeau–Bengio corrected intervals); 1b descriptive.
- **Sources:** [c15-mnar-prediction/03](tickets/c15-mnar-prediction/03-stage1.md).
- **Amendment (2026-11-04 01:10 GMT-3):** seed 42 of the development set moves to medusa1 except spambase and kc2 (whole pairs, every stage), to balance the machines.
- **Results, G1 (2026-11-04 01:16 GMT-3):** A1's noise-column contrast positive on 3 of 3 (+1.78, +3.80, +1.75 logit; interval above 0 on 2); A2 beats A4 on log loss only on spambase (−0.33); biodeg and kc2 intervals wide over 5 cells. G1 fails, C15 stops before Stage 2.
- **Results, Stage 1b (2026-11-04 01:34 GMT-3):** A1 − A2 inferior on 5 of 23 development variants (vehicle 60nan, both vehicle
  self-masking levels, biodeg_60nan, biodeg's dial at 0.25), non-inferior on none; the deficit shows under MCAR too.
- **Conclusion:** G1 fails, so C15 stops before Stage 2; on development, `[NULL]` trails missForest + indicator in
  the same encoder, MCAR included. The next step is the user's.

### E125 · C15 Stage 2: A4 (MICE, no indicator), the complete and MAR tables; H2-c2, H2.2 and H2b on development (2026-11-04)

- **Status:** withdrawn unrun (G1 failed)
- **Hypothesis:** A1 beats A4 on P's development counterparts (H2-c2); the direct contrast grows on driving columns
  under MNAR (H2.2 dry run, E63's MAR the negative control); mask-reading arms lose more than A4 under shifted test
  patterns (H2b).
- **Scenarios:** A4:0–4 on F0, F1, F3 × seeds 42/7/13 (300 cells); A1 on F7 (12) and F6 (18).
- **Measures and decision rule:** the protocol's, in [c15-mnar-prediction/04](tickets/c15-mnar-prediction/04-stage2.md).
- **Sources:** [c15-mnar-prediction/04](tickets/c15-mnar-prediction/04-stage2.md).

### E126 · C15 Stage 3: H2's confirmation, A1 against A2 on fresh draws of P (2026-11-04)

- **Status:** withdrawn unrun (G1 failed)
- **Hypothesis (H2):** `[NULL]` tokens are non-inferior to missForest + indicator, pooled over P (−0.01 macro-F1,
  +2% relative log loss), and inferior on no variant.
- **Scenarios:** A1, A2 on P's fresh draws (5) and their MCAR siblings (4), data seed 4848, model seeds 1515/2626/3737,
  54 cells on medusa1.
- **Measures and decision rule:** pooled D_c over P, Nadeau–Bengio corrected; supported / reversed / inconclusive as
  in [c15-mnar-prediction/05](tickets/c15-mnar-prediction/05-stage3.md).
- **Sources:** [c15-mnar-prediction/05](tickets/c15-mnar-prediction/05-stage3.md).

### E127 · C15 Stage 4 (optional): A4 on the dial, the sign arm, A3 and the null model A5 (2026-11-04)

- **Status:** withdrawn unrun (G1 failed)
- **Hypothesis:** none decides H2; H2-dial (A4's loss against A1's grows along the tilt), the sign arm's contrast
  signs, what the indicator adds over the same fill (A2 − A3), and the null model's exact-zero contrast.
- **Scenarios:** A4 on F2 (45 cells), A1/A2 on F4 (36), A3 on the 60nan self-masking and MCAR pairs (24), A5 on the
  four self-masking 60nan variants (12); seeds 42/7/13.
- **Measures and decision rule:** descriptive, in [c15-mnar-prediction/06](tickets/c15-mnar-prediction/06-stage4.md).
- **Sources:** [c15-mnar-prediction/06](tickets/c15-mnar-prediction/06-stage4.md).

### E128 · C15's gate G1 again: A2 against A3 in decision mode (2026-11-04)

- **Status:** done: G1 failed again (1 of 3); C15 stopped for good
- **Hypothesis:** on F5 the indicator arm beats the same missForest fill without one (A2 − A3 below 0) and A1's direct
  contrast on the noise column is positive, now over 15 cells. A deviation after E124's failure (the user's choice);
  if it fails, C15 stops for good.
- **Scenarios:** A3 at seeds 42/7/13 and A1, A2 at seeds 7/13 on F5's three controls (21 cells; E124's seed-42 A1 and
  A2 reused), five folds, `embedding_normalized`; gorgona8 biodeg's and kc2's seed 13, medusa1 the rest.
- **Measures and decision rule:** passes if, on at least 2 of 3 controls, A2 − A3 relative log loss is below 0 and
  A1's contrast above 0 (Nadeau–Bengio corrected intervals over 15 cells).
- **Sources:** [c15-mnar-prediction/07](tickets/c15-mnar-prediction/07-g1-a3-decision-mode.md).
- **Results (2026-11-04 08:26 GMT-3):** A1's noise-column contrast above 0 on 3 of 3 (+1.78, +2.89, +1.68 logit, every
  interval above 0); A2 beats A3 on log loss only on spambase (−0.098 [−0.153, −0.044]); biodeg (−0.045) and kc2
  (−0.021) below 0 in point but their corrected intervals (about ±0.14) include 0. G1 passes on 1 of 3: fails.
- **Conclusion:** by the binding clause C15 stops for good before Stage 2 (E125–E127 stay withdrawn, T45 closed), H2
  undecided. Descriptively, `[NULL]` reads an informative gap on every control; the indicator's gain over the same fill
  is measurable only on the largest table.

### E129 · C1 cut 1: gate G1, the indicators-only probe on the primary MNAR files and their MCAR siblings (2026-11-04)

- **Status:** done: G1 passes (4 of 4)
- **Hypothesis:** the gaps of the four MNAR 60nan files carry outcome information their MCAR siblings' gaps do not
  (the manipulation check; it conditions only C1's Null row).
- **Scenarios:** logistic regression on the 0/1 gap matrix, fitted on the training rows and scored on the validation
  rows of the decision mode's 15 folds (seeds 42/7/13 × 5), on `{biodeg,kc2,vehicle,spambase}_probit_60nan` and
  `_60nan`; CPU only.
- **Measures and decision rule:** MNAR − MCAR validation AUROC, pooled over the four tables per replicate; passes if
  the plain 95% t interval is above 0 and no table's mean is negative.
- **Sources:** [c1-split/01](tickets/c1-split/01-g1-probe.md); [plan](plans/2026-11-04-c1-split.md).
- **Results (2026-11-04 12:50 GMT-3):** MNAR − MCAR validation AUROC above 0 on every table (biodeg +0.16, kc2 +0.11,
  vehicle +0.10, spambase +0.13; MCAR probes at chance); pooled +0.126 [+0.107, +0.144].
- **Conclusion:** G1 passes; the primary files' gap patterns carry outcome information their MCAR siblings' do not,
  kc2 and spambase included (E123's GBDT gain measured something else: the indicators' value beyond a fill).

### E130 · C1 cut 2: the integrity smoke, S, T, B and BT on biodeg_probit_60nan, deterministic (2026-11-04)

- **Status:** done: passes
- **Hypothesis:** under no pre-training, S's and T's code paths give bit-identical results (integrity check 1), so
  the tied arm differs from S only through pre-training.
- **Scenarios:** S, T, B and BT (B through T's path) on `biodeg_probit_60nan`, seed 42, five folds, deterministic
  algorithms forced; gorgona8.
- **Measures and decision rule:** B's and BT's test probabilities and kept states identical on all five folds; no S − T
  contrast is read.
- **Sources:** [c1-split/02](tickets/c1-split/02-integrity-smoke.md).
- **Results (2026-11-04 12:55 GMT-3):** B and BT identical on all five folds (largest probability difference 0, kept states
  equal); S and T ran end to end.
- **Conclusion:** integrity check 1 holds; cut 3 starts.

### E131 · C1 cut 3: S against T on the four MNAR 60nan files and their MCAR siblings; G2; the anchor (2026-11-04)

- **Status:** done: Inconclusive (G2 fails, no pre-training channel)
- **Hypothesis (C1):** per-column `[NULL]` apart from `[MASK]` (S) beats one tied token per column (T) on macro-F1,
  pooled over the four MNAR files; the MCAR files, read second, say whether the gain is specific to informative
  missingness.
- **Scenarios:** S reused from E124's A1 cells; T (`PRETRAIN_HOLE_TOKEN null`) and B (`EPOCHS_PRE 0`) on
  `{biodeg,kc2,vehicle,spambase}_probit_60nan` and `_60nan`, seeds 42/7/13 × 5 folds (48 cells); ANCHOR (S with
  `embedding`) on the four MNAR files (12); S_GEOM at seed 42 for the token dump (4). `embedding_normalized` by
  override; gorgona8 seed 42 of kc2 and spambase, medusa1 the rest (ADR 0035).
- **Measures and decision rule:** pooled S − T macro-F1 over the 15 replicates, plain 95% t interval: Supported above
  0 (relevant at ≥ +0.010, real but small below), Reversed below 0, Null inside ±0.010 with G1 and G2 passing,
  Inconclusive otherwise; per-file verdicts are flags; G2 = S − B interval off 0; Nadeau–Bengio beside; log loss the
  same rule without a margin; anchor and token cosines descriptive.
- **Sources:** [c1-split/03](tickets/c1-split/03-primary.md); [plan](plans/2026-11-04-c1-split.md).
- **Results (2026-11-04 13:26 GMT-3):** pooled S − T on the MNAR files −0.0034 [−0.0110, +0.0042] macro-F1 (no per-file verdict,
  no flags); G2 S − B +0.0040 [−0.0077, +0.0157] fails; MCAR −0.0024 [−0.0107, +0.0060], interaction 0 on every table;
  anchor +0.005 [−0.003, +0.013]; token cosines at the initialisation reference (|median| ≤ 0.02).
- **Conclusion:** Inconclusive, reason "no pre-training channel": with S ≈ B (E71 again), the split, which acts only in
  pre-training, has nowhere to act; S and T tie within about ±0.01 on every file and the model does not tie the
  tokens itself. The reserve and cut 4 are not proposed; the next step is the user's.

### E132 · C1's channel probe: a frozen pre-trained encoder against a frozen random one, head only (2026-11-04)

- **Status:** done: content present, small (washout)
- **Hypothesis:** none directional. If pre-training leaves label-relevant structure (FP − FR above 0), E131's S ≈ B is
  washout and the fix is on the fine-tuning side; if a random frozen encoder serves the head as well (inside ±0.010),
  the lever is pre-training itself.
- **Scenarios:** FP (S's pre-training, encoder frozen in fine-tuning, head alone trains) and FR (`EPOCHS_PRE 0`, same
  freeze) on `{biodeg,kc2,vehicle,spambase}_probit_60nan` and `_60nan`, seeds 42/7/13 × 5 folds (48 cells); S and B
  from E124/E131.
- **Measures and decision rule:** FP − FR macro-F1 pooled over the four MNAR files, plain 95% t interval: content
  present above 0, absent inside ±0.010, no verdict otherwise; MCAR second step, S − FP and B − FR descriptive.
- **Sources:** [c1-split/04](tickets/c1-split/04-channel-probe.md).
- **Results (2026-11-04 18:34 GMT-3):** FP − FR pooled over the MNAR files +0.0092 [+0.0013, +0.0171] (NB reaches −0.009); MCAR
  +0.0160 [+0.0043, +0.0277], *better* on kc2 and spambase; S − FP +0.098 and B − FR +0.103 pooled.
- **Conclusion:** pre-training leaves label-relevant structure worth about one macro-F1 point to a frozen head, and
  full fine-tuning adds ten times that from either start: washout, the imputation side's diagnosis. A fine-tuning-side
  fix is bounded near +0.01; the user decides whether to run it.

### E133 · C1's fine-tuning fix: encoder at a tenth of the rate, or frozen for 50 epochs, against S; the probe with a converging head (2026-11-04)

- **Status:** done: neither arm helps (no verdict, means negative)
- **Hypothesis:** a gentler fine-tuning keeps what pre-training left (E132: about +0.01 to a frozen head) without losing
  what full fine-tuning adds, so LRS or FRZ beats S on macro-F1; the ceiling is about +0.01.
- **Scenarios:** LRS (`FINETUNE_ENCODER_LR_SCALE 0.1`) and FRZ (`FINETUNE_FREEZE_EPOCHS 50`) on
  `{biodeg,kc2,vehicle,spambase}_probit_60nan` and `_60nan`, seeds 42/7/13 × 5 folds (48 cells); FP10 and FR10 (E132's
  frozen arms with the head at ten times the rate) on the four MNAR files (24 cells).
- **Measures and decision rule:** X − S macro-F1 pooled over the four MNAR files, plain 95% t interval, Holm over the
  two arms: helps / hurts / no verdict; MCAR second step, X − B and FP10 − FR10 descriptive.
- **Sources:** [c1-split/05](tickets/c1-split/05-finetuning-fix.md).
- **Results (2026-11-04 19:31 GMT-3):** LRS − S −0.0013 [−0.0067, +0.0041], FRZ − S −0.0027 [−0.0142, +0.0088] on the MNAR files
  (Holm p 1.0); MCAR +0.003 / +0.000; X − B within +0.013 everywhere. Kept epochs move from 14–25 (S) to 52–137 (LRS)
  and 74–109 (FRZ) at the same scores. FP10/FR10 diverged at the higher head rate (spambase at chance): no reading.
- **Conclusion:** a gentler fine-tuning keeps nothing measurable of pre-training; the fine-tuning side of C1's channel is
  closed, and the +0.01 ceiling from E132 was not reached. E131 stays Inconclusive.

### E134 · The fine-tuning budget: 30 and 50 epochs against 150 under cosine_legacy (2026-11-04)

- **Status:** done 2026-11-04 (96 of 96 cells, 0 failed; read 21:21 GMT-3)
- **Hypothesis:** none directional; fine-tuning's validation minimum falls by epoch 13–24 (E132's curves), so a shorter
  budget may match or beat 150 epochs at a third of the cost.
- **Results:** S30 − S −0.0081 [−0.0153, −0.0010], p 0.029, Holm 0.058 → no verdict, vehicle worse on both files
  (−0.041, −0.047; its validation minimum sits at epoch 30–35, so 30 truncates it), kc2 better on both (+0.021,
  +0.019); S50 − S −0.0009 [−0.0049, +0.0031], p 0.64 → no verdict, no file better or worse. S(k) − B(k) small and of
  both signs on every file.
- **Conclusion:** no budget is better; S30 is not a cost argument (two files worse); S50 is a cost argument only (a
  third of fine-tuning's time, within ±0.005 pooled of 150), the user's call, with a caveat: vehicle's kept epoch
  still reaches the 50 cap on some replicates and both vehicle files lean −0.013/−0.016. No ADR change.
- **Scenarios:** S30, S50, B30, B50 (`EPOCH_FINE` 30/50, with and without pre-training) on
  `{biodeg,kc2,vehicle,spambase}_probit_60nan` and `_60nan`, seeds 42/7/13 × 5 folds (96 cells); S and B at 150 reused.
- **Measures and decision rule:** S(k) − S(150) macro-F1 pooled over the eight files, plain 95% t interval, Holm over
  the two budgets: better / worse / no verdict; S(k) − B(k) and log loss descriptive. A default change needs an ADR and
  a 21-variant confirmation, not done here.
- **Sources:** [c1-split/06](tickets/c1-split/06-finetuning-budget.md).

### E135 · Fine-tuning's schedule: cosine, warmup_cosine, plateau and constant against cosine_legacy (2026-11-04)

- **Status:** done 2026-11-04 (144 of 144 cells, 0 failed; read 21:21 GMT-3)
- **Hypothesis:** none directional; `cosine_legacy` is a per-batch sawtooth (ADR 0003) never measured on
  classification, and the user asked for the best schedule to be studied apart from the budget.
- **Results:** every arm no verdict (Holm p ≥ 0.85): COS150 −0.0023 [−0.0054, +0.0009], COS50 −0.0017 [−0.0064,
  +0.0030], WUC150 −0.0007 [−0.0078, +0.0064], WUC50 +0.0014 [−0.0043, +0.0072], PLAT150 −0.0025 [−0.0059, +0.0009],
  CONST150 −0.0026 [−0.0062, +0.0011]; no file better anywhere, COS150 worse on vehicle_probit, PLAT150/CONST150
  worse on spambase_60nan. Single annealings keep earlier epochs (medians 8–25 vs 11–32); COS50 keeps the same epochs
  as COS150. PLAT150 equals CONST150 on five of eight files (the kept state precedes the first halving).
- **Conclusion:** `cosine_legacy` stays fine-tuning's default; the schedule question is closed at this base rate and
  budget; no ADR proposal. `FINETUNE_LR_SCHEDULER` stays, default "".
- **Scenarios:** `FINETUNE_LR_SCHEDULER` (new, "" = shared schedule) at cosine 150/50, warmup_cosine 150/50, plateau
  150, constant 150, S's pre-training, on the eight files, seeds 42/7/13 × 5 folds (144 cells); S under cosine_legacy
  reused.
- **Measures and decision rule:** X − S macro-F1 pooled over the eight files, plain 95% t interval, Holm over the six
  arms: better / worse / no verdict; log loss and kept epochs descriptive; a winner goes to an ADR proposal with a
  21-variant confirmation.
- **Sources:** [c1-split/07](tickets/c1-split/07-finetuning-scheduler.md).

### E136 · Label-scarce fine-tuning: does pre-training open a channel at a tenth or a quarter of the labels? (2026-11-04)

- **Status:** done 2026-11-04 (144 of 144 cells, 0 failed; read 23:23 GMT-3)
- **Results:** gate S(f) − B(f): 0.10 +0.011 [−0.005, +0.026] (Holm 0.15, closed); 0.25 +0.016 [+0.007, +0.024]
  (Holm 0.003, OPEN; better on 4 files, worse on none; every seed positive). Primary at 0.25, S25 − T25 MNAR −0.002
  [−0.012, +0.007] → Inconclusive; MCAR −0.012 [−0.023, −0.001] descriptive (T ahead, vehicle worse −0.020);
  interaction +0.010 [−0.008, +0.027]. Cost of scarcity S25 − S −0.094, S10 − S −0.154. labelled_rows audited equal
  across arms.
- **Conclusion:** pre-training reaches the head at a quarter of the labels (the first positive S − B under full
  fine-tuning on classification here; E132's frozen-head +0.009 was the hint); the split S vs T still does not separate (Inconclusive under MNAR, T ahead under MCAR): no evidence for
  C1's claim where it could be tested. T is never worse than S. Next steps are the user's.
- **Hypothesis:** with few labels the encoder (pre-trained on every row) carries content the head cannot rebuild, so
  S − B > 0; if so, the `[NULL]`/`[MASK]` split (S − T) becomes testable where E131 could not.
- **Scenarios:** S10/T10/B10 (`FINETUNE_LABEL_FRACTION` 0.1) and S25/T25/B25 (0.25) on
  `{biodeg,kc2,vehicle,spambase}_probit_60nan` and `_60nan`, seeds 42/7/13 × 5 folds (144 cells); the full-label
  arms are E124's and E131's cells. Validation and test keep every label (a shared oracle selector, stated).
- **Measures and decision rule:** gate S(f) − B(f) macro-F1 pooled over the eight files, plain 95% t interval, Holm
  over the two fractions (open if Holm p < 0.05 with a positive mean); past the gate, S(f) − T(f) on the MNAR files
  with C1's verdicts (±0.010 band), MCAR second, interaction beside; S(f) − S(1.0) descriptive.
- **Sources:** [c1-split/08](tickets/c1-split/08-label-scarce.md).

### E137 · TabPFN v2 under informative missingness: native and explicit-mask arms beside A1 (2026-11-04)

- **Status:** done 2026-11-04 (69 of 69 pairs; read 23:21 GMT-3)
- **Results:** balanced, arm − A1 macro-F1: native +0.028 on MCAR controls, +0.036 on probit MNAR, +0.048 on the probit
  scales, −0.003 [−0.009, +0.003] on outcome-dependent MNAR; mask within 0.003 of native everywhere (mask − native
  +0.0003 [−0.002, +0.003]). Interaction MNAR − MCAR: native +0.0076 [−0.0014, +0.0166] (Holm 0.18), mask +0.0038
  [−0.0034, +0.0110] (Holm 0.27): no verdict for both.
- **Conclusion:** TabPFN's lead is robust to value-dependent MNAR (it leans larger, not smaller) and the explicit
  mask adds nothing; the lead disappears only where the gap carries the label directly (outcome-dependent F3, A1 ahead
  on kc2), the regime where H2 could be tested with a sibling design. ADR 0032 unchanged. T44 done.
- **Hypothesis:** none directional (T44): TabPFN's MCAR lead over TRIDENT (E83, E92) may shrink, hold or grow when
  missingness carries the label, which no published study tests; an explicit 0/1 mask may recover what its
  MCAR-trained indicator leaves unused.
- **Scenarios:** two offline arms (native NaNs; mask columns appended), balanced probabilities primary and plain
  beside, one fit a fold, context = training split, on E124's 69 A1 pairs (F0–F3 × seeds 42/7/13, 5 folds).
- **Measures and decision rule:** interaction (arm − A1) MNAR − MCAR macro-F1 over the seven probit/MCAR sibling
  pairs, pooled per replicate, plain 95% t interval, Holm over the two arms: shrinks / grows / holds (±0.01) / no
  verdict; leads per group, F2/F3 per file and mask − native descriptive.
- **Sources:** [c15-mnar-prediction/08](tickets/c15-mnar-prediction/08-tabpfn-arm.md).

### E138 · The quarter-label pre-training channel on fresh seeds, validation scarce too (2026-11-04)

- **Status:** done 2026-11-05 (48 of 48 cells, 0 failed; read 00:29 GMT-3)
- **Results:** S25V − B25V pooled +0.0218 [+0.0090, +0.0346] (NB [−0.0077, +0.0512]), p 0.0026 → HOLDS; better on
  spambase ×2 and vehicle_60nan, worse on none; MNAR half +0.018, MCAR half +0.026; log loss favours S on 8 of 8; row
  counts identical between arms.
- **Conclusion:** the quarter-label channel is a deployable result on the four 60nan tables; stage 2 (E141, 21
  variants) follows by the rule.
- **Hypothesis:** E136's S25 − B25 +0.016 holds when the kept epoch is chosen on a quarter of the validation labels
  and the seeds are fresh (1515/2626/3737).
- **Scenarios:** S25V vs B25V (`FINETUNE_LABEL_FRACTION` 0.25, `FINETUNE_SCARCE_VALIDATION` on, new, default off) on
  the eight C1 files, 3 seeds × 5 folds, 48 cells on medusa1.
- **Measures and decision rule:** S25V − B25V macro-F1 pooled over the eight files, plain 95% t interval: holds if
  above 0, else does not hold; halves and log loss flags; rows audited. Holds → stage 2 proposal (21 variants, 630
  cells) for the user's go.
- **Sources:** [c1-split/09](tickets/c1-split/09-scarce-confirmation.md).

### E139 · H2 under outcome-dependent MNAR: F3 against same-seed MCAR siblings, TabPFN beside A1 (2026-11-04)

- **Status:** done 2026-11-05 (9 A1 cells, 9 TabPFN pairs; read 00:34 GMT-3)
- **Results:** interaction (arm − A1) F3 − sibling, balanced: native −0.0451 [−0.0555, −0.0347], mask −0.0364
  [−0.0472, −0.0256], Holm < 0.0001, all twelve per-file intervals below zero → the lead SHRINKS for both arms. On the
  siblings TabPFN leads by +0.03 to +0.05; on the outcome files it is within ±0.013 and behind A1 on kc2. Plain
  probabilities: native shrinks (−0.020), mask no verdict. Both models gain from outcome-dependent gaps; A1 gains more.
- **Conclusion:** the first positive H2 reading: TRIDENT's per-column `[NULL]` gains ground where the gap carries the
  label, and an explicit mask does not give TabPFN the same. E142 (fresh draw s4848, confirmation seeds) runs now.
- **Hypothesis:** TabPFN's lead over A1 shrinks where the gap carries the label (E137's F3 reading, −0.003, made
  paired by MCAR siblings of the same seed).
- **Scenarios:** new files `{biodeg,kc2,spambase}_mcar_s2060_60nan`; A1 on them (9 cells, seeds 42/7/13); TabPFN native
  and mask arms offline on the 9 pairs; F3's cells reused.
- **Measures and decision rule:** interaction (arm − A1) F3 − sibling macro-F1 pooled over the six F3 files, plain 95%
  t interval, Holm over the two arms: shrinks / grows / holds (±0.01) / no verdict; each model's own F3 − sibling
  descriptive.
- **Sources:** [c15-mnar-prediction/09](tickets/c15-mnar-prediction/09-h2-outcome-siblings.md).

### E140 · The label-fraction curve under a scarce validation split: a tenth and a half (2026-11-05)

- **Status:** done 2026-11-05 (96 of 96 cells, 0 failed; read 01:25 GMT-3)
- **Results:** 10% +0.0290 [+0.0165, +0.0416] (Holm 0.0004, OPEN; kc2_60nan and vehicle_60nan better, none worse);
  50% +0.0157 [+0.0075, +0.0239] (Holm 0.0010, OPEN; no file better or worse); 25% from E138 +0.022; 100% from E131
  +0.004 closed.
- **Conclusion:** the curve is monotone: pre-training is worth more the scarcer the labels (+0.03 at a tenth, +0.004 at
  every label). A tenth is open under a scarce selector where E136's oracle selector read it closed (hypothesis: B's
  epoch selection suffers more from few validation rows). Descriptive for the thesis; no ADR.
- **Hypothesis:** the channel E138 confirmed at a quarter opens somewhere between a tenth (closed in E136) and a half.
- **Scenarios:** S10V/B10V and S50V/B50V on the eight C1 files, seeds 1515/2626/3737 × 5 folds, 96 cells.
- **Measures and decision rule:** S(f)V − B(f)V pooled over the eight files, plain 95% t interval, Holm over the two
  fractions: open / closed; E138's quarter beside.
- **Sources:** [c1-split/10](tickets/c1-split/10-label-fraction-curve.md).

### E141 · Stage 2: the quarter-label channel on the 21 confirmatory variants, five seeds (2026-11-05)

- **Status:** done 2026-11-05 (210 of 210 cells, 0 failed; read 02:43 GMT-3)
- **Results:** pooled over 21: +0.0101 [+0.0045, +0.0157] (NB [−0.0060, +0.0262]) → HOLDS; 8 variants better
  (spambase ×4, pendigits, letter, electricity, kr-vs-kp_40nan), none worse. Groups: categorical +0.009, small numeric
  +0.008 [−0.004, +0.020], spambase +0.012, large +0.016 [+0.013, +0.019].
- **Conclusion:** the quarter-label channel holds on the confirmatory set: smaller than on the four 60nan tables
  (+0.010 against +0.022, the 21 being mostly 20–40nan and large), tightest on the large tables, NB interval crossing 0
  (caveat for the sentence). Thesis-claim proposal and optional ADR for the label-scarce path put to the user; no
  default change.
- **Hypothesis:** S25V − B25V > 0 pooled over E30's 21 variants (E138 held on the four 60nan tables).
- **Scenarios:** 21 variants × seeds 42/7/13/101/202 × S25V/B25V = 210 cells (gorgona8 seed 42, medusa1 the rest).
- **Measures and decision rule:** pooled over the 21 per replicate (25 replicates), plain 95% t interval: holds if
  above 0; per-variant flags, four groups descriptive. Holds → thesis claim proposal; no default change.
- **Sources:** [c1-split/11](tickets/c1-split/11-stage2-21-variants.md).

### E142 · H2's fresh-draw confirmation (conditional on E139 reading "shrinks") (2026-11-05)

- **Status:** done 2026-11-05 (18 A1 cells, 18 TabPFN pairs; read 01:24 GMT-3)
- **Results:** interaction (arm − A1) odds-3 − sibling, balanced: native −0.0394 [−0.0513, −0.0275], mask −0.0278
  [−0.0398, −0.0159], Holm ≤ 0.0002 → SHRINKS for both; plain also shrinks (−0.027, −0.022). A1 gains +0.15 to
  +0.27 from the label-bearing gaps, TabPFN +0.12 to +0.24.
- **Conclusion:** E139 confirmed on a fresh draw and fresh seeds: TRIDENT's `[NULL]` gains 0.03–0.05 macro-F1 of ground
  on TabPFN v2 under outcome-dependent MNAR relative to MCAR; the explicit mask does not close it. Thesis sentence the
  user's call; ADR 0032 unchanged.
- **Scenarios:** A1 on `{biodeg,kc2,spambase}_outcome3p0_s4848_60nan` and `_mcar_s4848_60nan`, seeds 1515/2626/3737 (18
  cells); TabPFN arms offline on the same pairs.
- **Measures and decision rule:** E139's interaction rule on the three odds-3 files, Holm over the two arms.
- **Sources:** [c15-mnar-prediction/10](tickets/c15-mnar-prediction/10-h2-fresh-draws.md).

### E143 · The quarter-label channel at 20, 40 and 80% missingness (2026-11-05)

- **Status:** done 2026-11-05 (72 of 72 cells, 0 failed; read 02:43 GMT-3)
- **Results:** 20nan +0.0246 [+0.0048, +0.0445] (Holm 0.039, OPEN); 40nan +0.0234 [+0.0057, +0.0410] (Holm 0.039,
  OPEN; kc2_40nan better); 80nan +0.0040 [−0.0164, +0.0245] (Holm 0.68, closed; spambase_80nan better); E138's 60nan
  MCAR half beside +0.0258 [+0.0083, +0.0432]. No table worse at any level.
- **Conclusion:** the channel is flat at +0.023…+0.026 from 20 to 60% missingness and closes at 80%, where only
  spambase still gains; it does not grow with the missingness level. Descriptive for the thesis; no ADR.
- **Hypothesis:** none directional; the channel's size may grow or shrink with the missingness level.
- **Scenarios:** `{biodeg,kc2,vehicle,spambase}_{20,40,80}nan` × seeds 1515/2626/3737 × S25V/B25V = 72 cells.
- **Measures and decision rule:** per level pooled over the four tables, plain 95% t interval, Holm over three levels:
  open / closed; E138's 60nan MCAR half beside.
- **Sources:** [c1-split/12](tickets/c1-split/12-missingness-levels.md).

### E144 · The selector × seeds squares at a tenth and a quarter of the labels (2026-11-05)

- **Status:** done 2026-11-05 (168 of 168 cells, 0 failed; read 09:40 GMT-3)
- **Results:** selector effect 10% −0.0056 [−0.0194, +0.0081] (Holm 0.57), 25% −0.0056 [−0.0161, +0.0050] (Holm 0.57)
  → not supported at both; 16 of 16 file lines no difference. Over six seeds S − B is +0.017 scarce / +0.023 oracle at
  a tenth, +0.014 / +0.020 at a quarter.
- **Conclusion:** the scarce selector does not widen S − B; E140's hypothesis is withdrawn and the E136 / E140
  difference at a tenth is the seeds (kc2's 36 labelled rows swing ±0.1 by seed). The deployable readings
  E138/E140/E141/E143 need no selector caveat. No ADR.
- **Hypothesis:** the scarce-validation selector widens S − B relative to the whole-validation selector (E140's
  reading of why a tenth opened where E136 read it closed).
- **Scenarios:** cut 13: S10/B10 × seeds 1515/2626/3737 and S10V/B10V × seeds 42/7/13 on the eight C1 files (96 cells);
  cut 14: S25/B25 × 1515/2626/3737 and S25V/B25V on the four probit files × 42/7/13 (72 cells; MCAR reused from
  E141). Pairs sit with their earlier arms' machine (two reused MCAR pairs cross machines, stated).
- **Measures and decision rule:** per fraction (S(f)V − B(f)V) − (S(f) − B(f)) paired per (file, seed, fold), pooled
  over the eight files (30 replicates), plain 95% t interval, Holm over the two fractions: supported / not supported.
  E136's and E140's verdicts stand as written. No ADR.
- **Amendment 2026-11-05 08:15 GMT-3:** medusa1's GPUs held by another user's job since ~02:40; its 92 cells moved to
  gorgona8 on the user's decision. Within-pair differences stay on one machine; the second-order contrast crosses
  machines for every medusa1-sibling pair (stated threat).
- **Sources:** [c1-split/13](tickets/c1-split/13-selector-squares.md).

### E145 · Choosing the decode checkpoint by a distributional score (2026-11-05)

- **Status:** done 2026-11-05 (72 of 72 cells on medusa1, 0 failed; read 20:22 GMT-3)
- **Results:** B − A pooled over the 12 variants: `dist_score` −0.1875 [−0.1941, −0.1808] (better on 12 of 12; Wasserstein
  −0.096, total variation −0.107, dispersion +0.148 toward 1); `impute_score` +0.0397 [+0.0374, +0.0421], worse on 7
  (kr-vs-kp and spambase at 60/80nan, credit-g at 40/60/80nan; up to +0.162), no different on 5 → improves the
  distribution at a cost in point accuracy.
- **Conclusion:** the selector does what it is asked, at four times the margin in point accuracy. At 80nan
  `impute_score` keeps an epoch near the start (10 to 56 of 450) whose fills are almost the mean/mode fill (credit-g:
  dispersion 0.07, `impute_score` 1.007), and `dist_score` a late one whose fills spread like the truths but lose to
  the mean/mode fill cell by cell (about 1.17): ADR 0025's caveat on the 80nan wins, measured. A trade-off, recorded;
  the flag stays off by default, no ADR. Open: a criterion between the two, KC, the large tables, fresh seeds.
- **Hypothesis:** keeping the decode epoch whose validation gaps score best by `dist_score` (per-column Wasserstein
  distance and category total variation, as a ratio to the mean/mode fill) improves the test fills' distribution
  without a relevant cost in `impute_score`.
- **Scenarios:** E40's 12 development variants at 40nan+ × seeds 42/7/13 × arms A (`impute_score`, today's K) and B
  (`--decode_metric dist_score`), `--decode_calibration none` in both, 72 cells (gorgona8 seed 42, medusa1 seeds 7/13), MLflow off; K's induced
  fills from the five fold ledgers.
- **Measures and decision rule:** B − A pooled over the 12 variants per replicate (15), plain 95% t interval:
  supported if `dist_score` is below 0 and `impute_score`'s upper bound is below +0.01; "at a cost" if only the
  first; else not supported. No default change, no ADR; ADR 0025 stands (`score_cells` untouched).
- **Amendment 2026-11-05 19:29 GMT-3:** gorgona8's queues stopped on the user's decision (30 minutes a cell there);
  all 72 cells on medusa1, gorgona8's three finished arm-A cells discarded and their pairs trained whole on medusa1.
- **Sources:** [imputation-protocol/51](tickets/imputation-protocol/51-decode-metric.md).

### E146 · Which fills serve a downstream classifier: the checkpoint by `impute_score` or by `dist_score`? (pilot, 2026-11-05)

- **Status:** done 2026-11-05 (36 of 36 files; read 21:12 GMT-3); a pilot, pre-registered and read on a local branch
  on the user's instruction and kept on the record on their decision of 2026-11-06
- **Results:** classifier fitted on complete rows: F1(B) − F1(A) +0.0141 [+0.0107, +0.0175], B better on 5 variants,
  A on none; `dist_score` on the right side on 5 of 5 verdicts, `impute_score` on 0; Spearman +0.42 against −0.23.
  Fitted on each fill's own table: +0.0029 [−0.0011, +0.0069], no difference.
- **Conclusion:** the checkpoint chosen by `dist_score` gives fills a classifier trained on real rows reads better,
  most where `impute_score` charged the most; under impute-then-learn the two are not separable. Exploratory; a claim
  needs a pre-registered rerun on fresh seeds.
- **Hypothesis:** none directional; the vault's review expects imputation quality to couple weakly to downstream
  accuracy.
- **Scenarios:** E145's 12 variants × seeds 42/7/13 × 5 folds, K's fills under both selectors; logistic regression and
  a small MLP fitted on the truth-filled rows outside the test fold, scored on the test fold filled with the truth,
  arm A's fills, arm B's and the mean/mode; an impute-then-learn protocol beside. CPU on medusa1, no store write.
- **Measures and decision rule:** F1(B) − F1(A), mean of the two learners, pooled over the 12 variants per replicate,
  plain 95% t interval; per variant, which score favoured the more useful arm; replicate-level Spearman correlations.
- **Sources:** [imputation-protocol/52](tickets/imputation-protocol/52-downstream-utility.md).

### E147 · Which score orders imputers as a classifier does, across TRIDENT, the strong baselines and three mechanisms? (pilot, 2026-11-05 – 2026-11-06)

- **Status:** done 2026-11-06 06:27 GMT-3, mixed; a pilot, pre-registered, run and read as E149 on a local branch, kept on
  the record and renumbered on the user's decision of 2026-11-06 (E148 and E149 went to T50's experiments the same
  day, so "E149" in this pilot's tallies and logs is this entry)
- **Hypothesis:** from E146's sign, `dist_score` orders imputers more like a downstream classifier than `impute_score`.
- **Scenarios:** MCAR (E145's 12 variants), MAR (`marf_60nan`, six tables) and MNAR (`probit_60nan`, four tables),
  seeds 42/7/13 × 5 folds; 60 new TRIDENT cells for MAR and MNAR under E145's two arms; per fold TRIDENT A and B, the
  mean/mode, knn5, knn10, hgb, lgbm, missForest, condexp, SoftImpute, ICE, the sequential missForest and TabPFN v2,
  each with `impute_score`, `dist_score` and the macro-F1 of logistic regression and an MLP fitted on complete rows.
- **Measures and decision rule:** per mechanism, rho(`dist_score`) − rho(`impute_score`), each the within-fold
  Spearman correlation with the macro-F1 across the imputers, pooled over the variants per replicate, plain 95% t
  interval, Holm over the mechanisms read complete. Secondary: the F1 lost by each score's best imputer; TRIDENT
  against the best strong baseline on `dist_score`; B against A a mechanism.
- **Amendment 2026-11-05 22:39 GMT-3:** on the user's decision the 60 MAR/MNAR cells and everything after them run
  on gorgona8 (four queues), without waiting for medusa1's GPUs; the MCAR CPU imputers had already finished on medusa1.
- **Results:** complete, 60 of 60 cells and 396 of 396 files, none failed; twelve imputers a fold, not thirteen
  (the sequential missForest was listed but no group fitted it, my error). Primary, rho(`dist_score`) −
  rho(`impute_score`): MCAR +0.1543 [+0.0983, +0.2103], Holm 0.0001, `dist_score`; MAR −0.1195 [−0.1830, −0.0559],
  Holm 0.0012, `impute_score`; MNAR −0.2206 [−0.2538, −0.1873], Holm 0.0000, `impute_score`; beside, MCAR at 60nan
  +0.0475 [−0.0208, +0.1157], no difference. Taking each score's best imputer, `impute_score` loses less F1 in every
  mechanism (0.030 against 0.042, 0.016 against 0.025, 0.014 against 0.032). B against A on F1: MCAR +0.0141, MNAR
  +0.0050, MAR +0.0020 (no difference). Against the best strong baseline of each variant on F1, A trails in all
  three mechanisms (−0.015, −0.007, −0.011) and B ties under MCAR (−0.001) and trails under MAR (−0.005) and MNAR
  (−0.006); on `dist_score` B leads under MCAR only (+0.054). Post hoc, descriptive: inside MCAR the primary is −0.110
  at 40nan, +0.048 at 60nan and +0.632 at 80nan, where `impute_score`'s correlation with the F1 is negative (−0.18).
- **Conclusion:** mixed; the hypothesis is not supported as a general statement. The MCAR verdict is a matter of the
  level, not the mechanism: at 60nan there is no difference under MCAR and `impute_score` orders the imputers better
  under MAR and MNAR. `dist_score`'s ordering is steadier (+0.45 to +0.53 everywhere) and `impute_score`'s is higher
  at moderate levels and breaks at 80nan, the regime of E145's near-naive fills. Nothing argues for replacing
  `impute_score` as the reported score (ADR 0025). MAR and MNAR at one level, one seed set. Whether the pilots are
  kept is the user's verdict.
- **Sources:** [imputation-protocol/53](tickets/imputation-protocol/53-imputer-utility.md).

### E148 · Observed cells hidden on MIMIC-IV tables with natural gaps (pre-registered 2026-11-05; 2026-11-06)

- **Status:** done 2026-11-06 10:27 GMT-3, supported on both tables; ran 2026-11-06 07:20 to 10:14 GMT-3; pre-registered
  2026-11-05 as E150 (renumbered 2026-11-06 to
  keep the ids contiguous, the user's decision)
- **Hypothesis:** on a clinical table whose gaps are natural, the decoder's fills of hidden observed cells (the
  masked population; the natural gaps stay `[NULL]` inputs) are better than the best baseline of the bar's.
- **Scenarios:** `mimic-cardio_natural` and `mimic-sofa_natural` (the kg-impute cohort, 11,082 ICU stays; about a
  fifth of the cardio table's measured cells missing by the probe) × seeds 42/7/13, five folds, imputation defaults
  with `--decode_checkpoint masked` (ADR 0015's criterion needs a sibling), 6 runs.
- **Measures and decision rule:** per table, the masked population's `impute_score` minus the best baseline's,
  paired per (seed, fold), 15 replicates, plain 95% t interval, Holm over the two tables: better, worse or no
  different. The hidden cells are draws among measured values; the true gaps are not scored.
- **Amendment 2026-11-06 07:20 GMT-3:** the cells share gorgona8's GPU with kg-impute's training queue (the user:
  "Comece a rodar em paralelo com o kg impute") instead of waiting for a free one; the design is unchanged. They carry
  `--export_gap_fills`, the fills E150 reads, which changes no score. Cost from the store: about 40 minutes a run
  on `pendigits`, a table of this size; one to two hours a cell expected beside the other trainers. Measured on the
  first two cells: 33 and 36 minutes.
- **Results:** complete, 6 of 6 runs, none failed. Decoder minus the bar's best baseline (`hgb` in every run), 15
  replicates: `mimic-cardio_natural` 0.8072 against 0.8199, −0.0127 [−0.0177, −0.0076], Holm p 0.0002, better;
  `mimic-sofa_natural` 0.8848 against 0.8984, −0.0137 [−0.0202, −0.0072], Holm p 0.0005, better. Descriptive: the
  decoder has the lowest mean score of every imputer the runs scored, the strong tier's four included (nearest: ICE
  0.8191 on the cardio table, `hgb` on the SOFA one); on the eight sparse columns it has the lowest RMSE of the
  bar's on seven (not PaO2/FiO2: `lgbm` 0.797, decoder 0.820), and ICE is lower on three of the cardio table's five;
  troponin is near the mean fill for every imputer (best 1.007 z). By a row's count of natural gaps (a form chosen
  after the primary: numerical cells, RMSE over the training-mean fill's) the ratio shows no trend, 0.76 to 0.85 and
  0.87 to 0.89. TabPFN (offline pass, same cells; added 2026-11-06 after it ended at 11:41 GMT-3): the decoder's
  score is lower on both, −0.0387 [−0.0443, −0.0331] and −0.0108 [−0.0165, −0.0052] (TabPFN 0.8459 and 0.8956); the
  lead is in RMSE (0.812 against 0.852, 0.886 against 0.900), not in MAE (0.451 both; 0.493 against TabPFN's 0.467).
- **Conclusion:** supported on both tables, by about 1.5% of the bar's score. The first reading of the decoder on
  clinical data with natural gaps left in the input. It says nothing of the true gaps: the hidden cells are a draw
  among measured values, and E150 is the only reading of what is done with the unmeasured ones. One seed set, two
  views of one cohort; no default change, no ADR.
- **Sources:** [mimic/03](tickets/mimic/03-masked-cells-natural-gaps.md); tables in
  [mimic/02](tickets/mimic/02-tables.md); runner `scripts/experiments/mimic_run.py`, report `mimic_report.py e148`;
  MLflow tag
  `experiment = mimic-natural-gaps-2026-11-06`; state `/scratch2/diogoneiss/trident-2026-11-06-mimic-e148`.

### E149 · Real gap patterns transplanted onto complete rows (pre-registered 2026-11-05)

- **Status:** pre-registered 2026-11-05 as E151 (renumbered 2026-11-06 to keep the ids contiguous, the user's
  decision); the variants were cut on 2026-11-06 07:27 GMT-3 (30 and 29 distinct row patterns, 12.9% and 10.5% of
  feature cells, named `_20nan`); started 2026-11-06 10:15 GMT-3 by `run_mimic_chain.sh` when E148's queues ended;
  **done 2026-11-06 15:14 GMT-3, supported on both donor tables**
- **Hypothesis:** under gap patterns copied from real ICU stays onto rows that have every value, the decoder's fills
  are better than the best baseline of the bar's.
- **Scenarios:** donor tables `mimic-cardio-donor` (1,292 complete rows) and `mimic-sofa-donor` (2,143), run only
  at 1,000 rows or more × variants `tmatch` (the pattern of the nearest incomplete stay), `trand`
  (the same patterns permuted) and `mcar` (the same count per column, uniform) × seeds 42/7/13, five folds,
  imputation defaults, 18 runs.
- **Measures and decision rule:** per donor table, on `tmatch`, the induced cells' `impute_score` minus the best
  baseline's, paired per (seed, fold), 15 replicates, plain 95% t interval, Holm over the two tables. Descriptive:
  `tmatch − trand`, `trand − mcar`, TabPFN on `tmatch`. Threats stated: the donors are the sicker patients, and a
  transplant carries where gaps fall, not the missing values.
- **Amendment 2026-11-06 10:26 GMT-3:** one cell (`mimic-cardio-donor_tmatch_20nan`, seed 42) failed at its start,
  before any training: both queues asked the tracking server to create the table's experiment in the same second.
  The queues are relaunched when the first pass ends and run it again; nothing in the design changes.
- **Results:** complete, 18 of 18 runs (17 on the first attempt, the failed cell on its second, 14:37 to 15:06
  GMT-3). Decoder minus the bar's best baseline on `tmatch`'s induced cells, 15 replicates: `mimic-cardio-donor`
  0.8606 against 0.9061, −0.0455 [−0.0604, −0.0307], Holm p below 0.0001, better; `mimic-sofa-donor` 0.9209 against
  0.9481, −0.0272 [−0.0423, −0.0122], Holm p 0.0017, better. Descriptive: on `tmatch` the decoder has the lowest mean
  of every imputer the runs scored (nearest: the strong tier's `condexp`, 0.8616 on the cardio table, not told
  apart by levels, and 0.9305 on the SOFA one); on `mimic-sofa-donor_mcar` missForest's mean is lower (0.9151
  against 0.9237). `trand − mcar`: the decoder's score is higher under the real blocks on the cardio table (+0.0660
  [+0.0465, +0.0854]) and its gap to the bar is not (−0.0161 [−0.0374, +0.0052]); both hold zero on the SOFA table.
  `tmatch − trand`: every interval holds zero, with opposite signs for the decoder's score on the two tables.
  TabPFN on `tmatch` (offline pass, same cells; added 2026-11-06 15:44 GMT-3): the two tables disagree, the decoder
  lower on the cardio table (−0.0600 [−0.0698, −0.0503], TabPFN 0.9206) and TabPFN lower on the SOFA one (+0.0265
  [+0.0155, +0.0375], TabPFN 0.8944), in RMSE and in MAE alike. Cost: 19 to 33 minutes for 16
  cells and 57 and 59 for two, against an estimate of 5 to 15; 4 h 51 min of wall time.
- **Conclusion:** supported on both donor tables, by about 5% and 3% of the bar's score: under gap patterns copied
  from real stays, with a ground truth, the decoder is better than the bar's best baseline. The stated threats
  stand (sicker donors; a transplant carries where gaps fall, not the missing values), and the two descriptive
  contrasts support no reading of a mechanism. Against TabPFN the decoder leads on one donor table and trails on
  the other, so the claim is against the bar alone. One seed set, two views of one cohort; no default change, no
  ADR.
- **Sources:** [mimic/04](tickets/mimic/04-pattern-transplant.md); runner `mimic_transplant_run.py`, report
  `mimic_report.py e149`; MLflow tag `experiment = mimic-pattern-transplant-2026-11-06`; state
  `/scratch2/diogoneiss/trident-2026-11-06-mimic-e149`.

### E150 · Fills and gap patterns judged by a mortality classifier (pre-registered 2026-11-05; 2026-11-06)

- **Status:** pre-registered 2026-11-05 as E152 (renumbered 2026-11-06 to keep the ids contiguous, the user's
  decision); done 2026-11-06 10:27 GMT-3: (i) not supported, (ii) holds on the SOFA table only
- **Hypothesis:** (i) a logistic regression fed the decoder's fills of the natural gaps predicts death in hospital
  better than one fed the mean/mode fill; (ii) the mean/mode fill with one indicator per column does better than
  without them (the pattern carries signal: deaths 19.9% with a lactate measured, 7.9% without, by the probe).
- **Scenarios:** the two natural tables × seeds 42/7/13 × five folds × inputs `N`, `NI`, `T`, `TI`; one fixed
  logistic regression; fills from E148's runs, fold k from fold k's decoder alone; no new training.
- **Measures and decision rule:** `T − N` and `NI − N` in macro-F1 per table, paired per (seed, fold), 15
  replicates, Holm over the four tests; each holds with Holm p < 0.05 and a mean above 0. Descriptive: `TI − NI`,
  AUROC, AUPRC, and as levels TRIDENT's classifier and TabPFN on the natural table.
- **Results:** complete, 120 fits from E148's six runs. Macro-F1 levels `N`, `NI`, `T`, `TI`: cardio 0.6566, 0.6581,
  0.6580, 0.6588; SOFA 0.6629, 0.6716, 0.6649, 0.6701. `T − N`: +0.0014 [−0.0012, +0.0040] and +0.0020 [−0.0006,
  +0.0046], Holm p 0.35 both, does not hold. `NI − N`: cardio +0.0014 [−0.0005, +0.0034], Holm p 0.35, does not
  hold; SOFA +0.0087 [+0.0047, +0.0126], Holm p 0.0012, holds. Descriptive: `TI − NI` +0.0008 [−0.0007, +0.0023]
  and −0.0014 [−0.0032, +0.0003]; AUROC 0.802 to 0.812 (cardio) and 0.815 to 0.825 (SOFA), ordered `N`, `T`, `NI`,
  `TI` on both. The two levels (TRIDENT's classifier, TabPFN) were not run: new GPU work beside E149.
- **Conclusion:** the decoder's fills of the natural gaps do not help a logistic regression predict death over the
  mean/mode fill, and add nothing once the pattern is given; the pattern itself helps on the SOFA table only, by
  0.009 of macro-F1. Every effect is under 0.01. One linear reader, one seed set; a better or equal classifier says
  nothing of how close the fills are to the unmeasured values. No default change, no ADR.
- **Sources:** [mimic/05](tickets/mimic/05-downstream-mortality.md); reader `scripts/experiments/mimic_mortality.py`;
  per fold in `/scratch2/diogoneiss/trident-2026-11-06-mimic-e148/mortality.csv`.

### E151 · Intervals calibrated per bin of a row's gaps (pre-registered 2026-11-06)

- **Status:** done 2026-11-06 13:05 GMT-3: Q1 supported, Q2 refuted. Pre-registered 2026-11-06 on the user's go ("vou na sua sugestão, vá"). T43. Offline on
  E75's, E76's and E84's fold ledgers; no training. Disclosure: E77's and E80's results are known and motivate it.
- **Hypothesis:** (Q1) E77's per-column constant 90% interval under-covers the rows that miss the most, and
  calibrating per column and per tertile of the row's gap count (Mondrian conformal, Zaffran et al. 2023) fixes it;
  (Q2) inside a bin, where E80's confound is held fixed, the re-masking spread adapts a width better than a constant.
- **Scenarios:** primary E75's 15 confirmation variants (MCAR, 707/808/909, five folds), numerical gaps, K's fill
  with K's spread; E76's 17 development variants with numerical gaps by the same rules, reported beside; E84's MNAR
  and MAR variants and H descriptive. Four arms cross-fitted on the same seed's other folds at the split-conformal
  level: C and S per column (E77's constant and spread-scaled), MC and MS per column and bin (groups under 30 fit
  cells fall back to the column's).
- **Measures and decision rule:** Q1, per fold, worst-bin under-coverage u(MC) − u(C), SESOI 0.01; Q2, per fold,
  (width MS − width MC) / width MC, SESOI 0.01; lower is better; per variant the project's verdict rule over 15 fold
  differences. Each question: supported if better on 10 or more of 15 and worse on at most 1, refuted if better on 5
  or fewer or worse on 4 or more, mixed otherwise. Oracle calibration (other test folds' gaps), as E77.
- **Results:** Q1 better on 11 of 15 under K, worse on none (H 11); Q2 better on 0, worse on 15 (H worse on 13).
  Development: Q1 7 of 17 better, worse on credit-g_80nan (+0.007), mixed; Q2 0 better, 15 worse. The per-column
  constant covers 0.81 to 0.87 in the top tertile of the row's gaps on pendigits, letter, electricity and vehicle
  (0.92 to 0.94 in the bottom one); binned, 0.900 to 0.905. On biodeg, kc2, spambase and credit-g under MCAR it already
  covers (0.88 to 0.91). E84, descriptive: better on all 7 self-masking variants (kc2_probit_60nan 0.776 against
  0.907), C already covers under MAR. Post hoc width: binning costs −0.022 to +0.001 on the large tables, 1 to 12% on
  the small. Inside a bin the spread interval is still wider than a constant everywhere (+0.06 to +1.57 at 40nan).
- **Conclusion:** a 90% interval around the fill, calibrated per column and per tertile of the row's gaps, restores
  coverage on the rows that miss the most, at no width cost on the large tables; the spread still does not adapt a
  width. Oracle calibration as E77. ADR 0030 stays a rank for the spread. **ADR 0030 amended 2026-11-06 16:55
  GMT-3 on the user's decision (decision 8): the binned interval, without the spread, is the fill's interval.**
- **Sources:** [imputation-protocol/54](tickets/imputation-protocol/54-conformal-by-row-gaps.md); reader
  `scripts/experiments/conformal_row_gaps.py`.

### E152 · C15's positive-control gate on the SOFA table's natural gaps (pre-registered 2026-11-06)

- **Status:** done 2026-11-06 16:34 GMT-3: G1 fails (condition 2 holds, condition 1 does not). Pre-registered
  2026-11-06 on the user's go ("vou na sua sugestão, vá"); ran on gorgona8 after E149's cells, 9 of 9 cells. T50, and
  RQ2 after T45. Disclosure: E150's result and the cohort's death rates by gap are known.
- **Hypothesis:** on `mimic-sofa_natural`, where E150 found the gap pattern informative for death in hospital, the
  pipeline sees it: the indicator arm beats the plain fill, and the `[NULL]` arm reads the bilirubin gap with the
  cohort's sign.
- **Scenarios:** `mimic-sofa-num_natural` (the three categorical columns made numerical, as the C15 arms need); C15's
  A1 (`[NULL]`), A2 (missForest fill + indicator), A3 (missForest fill) × seeds 42/7/13 × five folds, 9 cells; the
  table's classification defaults with `embedding_normalized`, MLflow off.
- **Measures and decision rule:** E128's G1 on one table. Passes if both hold over 15 cells with Nadeau–Bengio
  corrected 95% t intervals: (1) (LL_A2 − LL_A3) / LL_A3 below 0; (2) A1's direct contrast on `bilirubin_max` (`[NULL]`
  against the mean over 20 MICE draws) below 0. Passing leads to H2's A1-against-A2 test on fresh seeds, for the
  user's go; failing stops RQ2 at the gate on natural gaps too.
- **Sources:** [mimic/06](tickets/mimic/06-sofa-positive-control.md); `datasets/make_mimic_numeric.py`,
  `scripts/experiments/sofa_g1.py`.
- **Results:** (1) A2 − A3 relative test log loss −0.0153, corrected 95% interval [−0.1066, +0.0760] (plain [−0.0550,
  +0.0244]); per seed s42 +0.0311, s7 −0.0399, s13 −0.0371. (2) A1's `bilirubin_max` contrast −0.651 logit, corrected
  [−0.851, −0.452]; per seed −0.644, −0.695, −0.615. Macro-F1, descriptive: A1 0.6568, A2 0.6684, A3 0.6664.
- **Conclusion:** G1 fails, with E128's split: the `[NULL]` arm reads the gap with the cohort's sign, and the
  indicator arm is not shown to beat the plain fill on log loss. By the rule RQ2 stops at the gate on natural gaps too;
  H2's A1-against-A2 test is not pre-registered.

### E153 · ADR 0030's binned interval under real gap patterns (pre-registered 2026-11-06)

- **Status:** done 2026-11-06 17:13 GMT-3: refuted, one width per column already covers. Pre-registered 2026-11-06
  on the user's go ("vamos no 1, faça pull antes"); offline. T43
  after ADR 0030's decision 8, on T50's E149 ledgers. Disclosure: E149's scores and E151's results are known; one
  ledger per donor table was opened to see what it holds, no coverage computed.
- **Hypothesis:** under gap patterns copied from real ICU stays, one width per column under-covers the rows with the
  most gaps, and decision 8's per-tertile width fixes it.
- **Scenarios:** E149's 18 runs (`mimic-cardio-donor`, `mimic-sofa-donor` × `tmatch`, `trand`, `mcar` × seeds
  42/7/13, five folds), the `induced` numerical cells; arms C (per column) and MC (per column and tertile of the row's
  gaps), cross-fitted as E151.
- **Measures and decision rule:** E151's Q1, u(MC) − u(C) per fold, SESOI 0.01, `report_common.verdict` per variant.
  On `tmatch`: supported if better on both tables, mixed if better on one and worse on neither, refuted otherwise.
  Q2 is not read (no `spread` in these ledgers). Supported leads to proposing decision 8's scope include real
  transplanted patterns, for the user's decision.
- **Sources:** [mimic/07](tickets/mimic/07-conformal-real-patterns.md); `scripts/experiments/conformal_real_patterns.py`.
- **Results:** on `tmatch`, u(MC) − u(C) cardio −0.0016 [−0.0075, +0.0044], SOFA +0.0009 [−0.0052, +0.0070], both
  equivalent. C's top tertile 0.900 and 0.909, u(C) 0.027 and 0.018. Width (MC − C) / C +0.030 and +0.006, worse.
  `trand` and `mcar` the same, none better or worse; fallback 0.01 to 0.07.
- **Conclusion:** refuted, on the "u(C) near 0" branch: on these tables near 20nan one width per column covers every
  tertile, and the tertiles only cost width. Proposed: decision 8 states it, for the user's decision; ADR 0030 not
  edited.

### E154 · ADR 0030's binned interval on the natural gaps' rows (pre-registered 2026-11-06)

- **Status:** done 2026-11-06 18:08 GMT-3: refuted, one width per column already covers. Pre-registered 2026-11-06 on the
  user's go ("ok va"); offline. T43 after ADR 0030's
  decision 8, on T50's E148 ledgers. Disclosure: E148's error by the row's natural gaps is known (highest in rows with
  none); E151 and E153 known.
- **Hypothesis:** on the cohort's own rows, whose natural gaps vary widely, one width per column under-covers some
  tertile of the row's gaps, and decision 8's per-tertile width fixes it.
- **Scenarios:** E148's 6 runs (`mimic-cardio_natural`, `mimic-sofa_natural` × seeds 42/7/13, five folds), the
  `masked` numerical cells; b = the row's natural gaps plus its masked cells; arms C and MC as E153.
- **Measures and decision rule:** E151's Q1, u(MC) − u(C) per fold, SESOI 0.01, `report_common.verdict` per table.
  Supported if better on both tables, mixed if better on one and worse on neither, refuted otherwise. Supported leads
  to proposing decision 8's scope include MIMIC-IV's natural gaps, for the user's decision.
- **Sources:** [mimic/08](tickets/mimic/08-conformal-natural-gaps.md); `scripts/experiments/conformal_natural_gaps.py`.
- **Results:** u(MC) − u(C) cardio +0.0006 [−0.0035, +0.0048], SOFA −0.0000 [−0.0036, +0.0036], both equivalent.
  u(C) 0.009 and 0.008; C's worst bin mostly the rows with the fewest gaps (9 and 11 of 15 folds), top tertile 0.898
  and 0.905. Width (MC − C) / C +0.012 and +0.013, worse.
- **Conclusion:** refuted, on the "u(C) near 0" branch. With E153: on MIMIC-IV one width per column already covers;
  proposed that decision 8 states it, for the user's decision; ADR 0030 not edited.

### E155 · H2 behind an external gate: A1 against A2 on fresh seeds (pre-registered 2026-11-06)

- **Status:** done 2026-11-06 21:48 GMT-3: inconclusive on both primaries, secondary *gains*. Pre-registered
  2026-11-06 on the user's go ("vamos no 1"). T51. **A deviation:** E128's
  binding stop (C15 ends if G1 fails again) and E152's leads-to are overridden; the gate moves outside the pipeline
  (E123's G2 for P, E150's logistic regression for the SOFA table, its null on cardio as the negative control).
  Disclosure: E124's Stage 1b (A1 inferior on 5 of 23 development variants, non-inferior on none) and E152's SOFA
  macro-F1 (A1 −0.012 against A2) lean against A1.
- **Hypothesis (H2):** under informative missingness, `[NULL]` tokens (A1) are non-inferior to missForest + indicator
  (A2) in the same encoder.
- **Scenarios:** A1 and A2 at seeds 8282/8383/9292 (new), five folds, E124's configuration. Synthetic: P's fresh draws
  (s4848: biodeg and vehicle probit 0.5, biodeg/kc2/spambase outcome odds 3) and four MCAR siblings, 54 cells. Natural:
  `mimic-sofa-num_natural`, `mimic-cardio-num_natural`, 12 cells. All on gorgona8.
- **Measures and decision rule:** margins −0.01 macro-F1, +2% relative log loss, Nadeau–Bengio corrected. Two
  primaries with Holm (97.5% first): (1) E126's pooled H2 over P, supported / reversed / inconclusive; (2) the SOFA
  table's per-variant call, non-inferior / inferior / inconclusive. Secondary: E139's interaction, (A1 − A2) informative
  minus MCAR sibling, gains / loses / holds / no verdict. Cardio descriptive. Read once with all 66 cells.
- **Sources:** [c15-mnar-prediction/11](tickets/c15-mnar-prediction/11-h2-external-gate.md); `C15_STAGE=5 c15_run.py`,
  `scripts/experiments/h2_natural.py`, `c15_report.py --h2`.
- **Results:** all 66 cells, read once 21:46 GMT-3. Primary 1, pooled over P: F1 −0.0269 [−0.0463, −0.0076]
  (97.5% corrected; plain [−0.0341, −0.0197]), LL ratio noise (spambase odds 3 +20.8); A1 inferior on vehicle probit
  (F1 −0.098, LL +22%), inconclusive on the other four. Primary 2, SOFA: F1 +0.0021 [−0.0285, +0.0326], LL −0.7%
  [−9.3%, +7.9%] (E152 at seeds 42/7/13: −0.012). Secondary: +0.0155 [+0.0018, +0.0291] plain (NB [−0.0160, +0.0469]);
  outcome files +0.041/+0.061/+0.011, probit files −0.015/−0.021. Cardio: F1 +0.0083 [−0.0124, +0.0290], inconclusive.
- **Conclusion:** inconclusive on both primaries (Holm's second step never opened); H2 has no confirmatory answer at
  this power, and no seeds are added. Primary 1 leans against A1: point estimate 2.7 times the margin, *reversed*
  missed by 0.0024. The secondary reads *gains* by the plain interval the rule named (the corrected one crosses 0): A1
  trails A2 under MCAR on all four siblings and reaches parity on the outcome-dependent files, not on the probit ones.
  Thesis sentence the user's call; no ADR. [Outcome](tickets/c15-mnar-prediction/11-h2-external-gate.md).

### E156 · Does A1 close on A2 where the gap depends on the outcome? MIMIC-IV complete tables, known mechanisms (pre-registered 2026-11-06)

- **Status:** done 2026-11-07 03:53 GMT-3, **not confirmed** (every call no verdict). Pre-registered 2026-11-06 on the user's go
  ("Vamos fazer o 1 e 3 até amanhã a tarde"). T52. Confirms on new tables the split E155's secondary found in its own
  data.
- **Hypothesis:** A1 (`[NULL]`) trails A2 (missForest + indicator) under MCAR and closes the gap where missingness
  depends on the outcome, not where it depends on the value (self-masking).
- **Scenarios:** `mimic-sofa-semi` (10,553 rows, 6 columns) and `mimic-cardio-semi` (10,795 rows, 8 columns), cut
  complete from the natural tables by `datasets/make_mimic_complete.py`; gaps injected at 60% by `mnar_family.py`
  (data seed 5858): outcome odds 3, probit slope 0.5, MCAR. A1 and A2 at seeds 2525/4747/6969, five folds, 36 cells on
  gorgona8; E123's G2 on the six files (90 CPU cells).
- **Measures and decision rule:** macro-F1 differences of differences per (seed, fold), Nadeau–Bengio corrected 95%;
  gains / loses / holds (±0.01) / no verdict. Primary: (A1 − A2) outcome minus MCAR, pooled over the tables whose
  outcome file passes G2, predicted gains. Secondary 1: probit minus MCAR, predicted not gains. Secondary 2: outcome
  minus probit, predicted gains. Read once with all cells in.
- **Sources:** [c15-mnar-prediction/12](tickets/c15-mnar-prediction/12-mechanism-split.md);
  `scripts/experiments/mechanism_split.py`, `run_e156_chain.sh`.
- **Results:** 36 cells and 90 G2 cells. G2: both outcome files informative (+7.7%, +21.9%), probit and MCAR files
  not (+0.2% to +0.8%). Primary outcome − MCAR pooled +0.0069 [−0.0212, +0.0350], no verdict (sofa +0.0061, cardio
  +0.0078). Secondary 1 probit − MCAR +0.0059 [−0.0191, +0.0309], no verdict (probit files are non-informative
  controls by G2). Secondary 2 outcome − probit +0.0010 [−0.0283, +0.0303], no verdict. A1 − A2 macro-F1 per file
  +0.0002 / −0.0007 on MCAR, +0.0062 / +0.0070 on outcome, +0.0045 / +0.0067 on probit; log loss lower for A1 on the
  outcome files (−0.012).
- **Conclusion:** not confirmed. E155's split does not replicate here because its premise is absent: A1 does not trail
  A2 under MCAR on these small clinical tables, so there is nothing for the outcome mechanism to close. The H2 sentence
  keeps only E155's inconclusive primaries; no ADR changes. The corrected interval (about ±0.03) could not resolve
  effects of 0.007 either way.

### E157 · ReMasker as an external deep baseline (pre-registered 2026-11-06)

- **Status:** done 2026-11-07 06:12 GMT-3; external deep baseline only (strong-tier rule 1 of 9); 60–80nan readings flagged
  (the arm barely trained there). Pre-registered 2026-11-06 on the user's go ("Vamos fazer o 1 e 3 até amanhã a
  tarde"). T53.
- **Hypothesis:** none directional; E48's measurement for MaCoDE repeated for ReMasker (Du, Melis and Wang, ICLR 2024),
  the nearest masked-autoencoder imputer.
- **Scenarios:** ReMasker at the reference code's settings (600 epochs, batch 64), written in `src/training/remasker.py`
  (the reference has no licence; departures stated: inductive, gaps never visible, batched fill, own streams). E44's
  confirmation set at seeds 707/808/909, its numerical variants that fit a night: pendigits 40/60/80nan, vehicle,
  biodeg, kc2 at 40/80nan; 27 pairs. Letter (about 25 process-hours) and electricity (categorical) out.
- **Measures and decision rule:** E48's: K − ReMasker per variant (primary), ReMasker − strong tier / bar / tuned bar,
  K − best of all, fit time; induced `impute_score`, verdict rule, 1% SESOI. Strong-tier proposal if better than its
  best on at least 3 of 9. Read once with all pairs in, by 14:00 GMT-3 on 2026-11-07, else partial.
- **Sources:** [imputation-protocol/55](tickets/imputation-protocol/55-remasker.md); `remasker_run.py`,
  `run_remasker_lanes.py`, `remasker_report.py`.
- **Results:** 27 pairs. K − ReMasker better on 9/9. ReMasker − the strong tier's best: better 1 (pendigits_40nan
  −0.075), no difference 1, worse 7. ReMasker − the bar: better 1, no difference 2, worse 6; the same against the
  tuned bar. K − best of all: better 7, worse 2 (vehicle_80nan, biodeg_80nan; missForest). At 80nan ReMasker is worse
  than the mean fill by 0.58–1.11. Found at the read: the reference's keep count of `int(L·0.5)` tokens re-masks
  0.0–0.1% of observed cells at 80% missing and 1–4% at 60%, against 19–22% at 40%. The paper defines the ratio over
  observed values (§4.4).
- **Conclusion:** an external deep baseline only; no ADR. Only the 40nan readings describe ReMasker (K better on 4/4,
  ReMasker above the strong tier on pendigits only). The 60–80nan readings measure an arm with almost no
  reconstruction signal. A per-row observed-cell re-mask rerun is proposed for the user's decision.

### E158 · ReMasker with the paper's re-mask count (pre-registered 2026-11-07 08:15 GMT-3)

- **Status:** done 2026-11-07 11:42 GMT-3; external deep baseline only (strong-tier rule 2 of 9). Pre-registered 2026-11-07 08:15
  GMT-3 on the user's go ("Rode de novo com a regra do artigo para vermos"). T53.
- **Hypothesis:** none directional; E157 repeated with the re-mask ratio counted over each row's observed cells, as
  the paper states (§4.4), since E157's reference-code count re-masks almost nothing at 60–80% missing.
- **Scenarios:** E157's 9 variants × 707/808/909, 27 pairs; `remask="paper"`, everything else E157's. medusa1 runs
  `pendigits_80nan` × 3 and `pendigits_60nan` s909, gorgona8 the other 23 (ADR 0035). Toy check before launch:
  RMSE at 80% missing, paper rule 0.648, reference 0.896, mean fill 0.750.
- **Measures and decision rule:** E157's: K − ReMasker (primary), ReMasker − strong / bar / tuned bar, K − best of all,
  strong-tier proposal at 3 of 9; paper − reference descriptive. Read once with all pairs in.
- **Sources:** [imputation-protocol/56](tickets/imputation-protocol/56-remasker-paper-rule.md); `remasker_run.py`
  (`REMASKER_REMASK`), `run_remasker_lanes.py --rule paper --host`, `remasker_report.py --paper --against`.
- **Results:** 27 pairs (4 on medusa1), none failed. K − ReMasker better on 9/9. ReMasker − strong tier: better 2
  (pendigits 40/60nan), no difference 2, worse 5. ReMasker − bar and − tuned bar: better 3, no difference 2, worse 4. K − best
  of all better 7, worse 2 (vehicle_80nan, biodeg_80nan; missForest). Paper − reference rule: better on the four 80nan
  variants (−0.52 to −1.07) and pendigits_60nan (−0.14), worse on pendigits_40nan (+0.006) and biodeg_40nan (+0.066).
- **Conclusion:** an external deep baseline only, no ADR. The paper's rule fixes E157's 80nan collapse; K beats
  ReMasker on every variant under both rules. E158 is the thesis's ReMasker comparison. The thesis sentence was accepted
  2026-11-07 12:00 GMT-3 ("aprovo a formulação"); it is in ticket 56.

### E159 · ReMasker on letter, the paper's rule (pre-registered 2026-11-07 21:43 GMT-3)

- **Status:** done 2026-11-08 02:38 GMT-3 (pre-registered 2026-11-07 21:43 GMT-3 on the user's go, "De acordo, va"). T53.
- **Hypothesis:** none directional; E158 extended to `letter_{40,60,80}nan`, the numerical confirmation table left out
  for cost.
- **Scenarios:** ReMasker paper rule × 707/808/909, 9 pairs; medusa1 letter 60/80nan, gorgona8 letter 40nan (ADR 0035).
- **Measures and decision rule:** E158's; strong-tier proposal if better than its best on at least 4 of the 12 numerical
  variants (E158's nine with these). Read once with all pairs in.
- **Sources:** [imputation-protocol/57](tickets/imputation-protocol/57-remasker-letter.md); `run_remasker_lanes.py
  --variants --gpus`, `remasker_report.py --variants --remasker DIR...`.
- **Results:** K better than ReMasker on 3/3 letter variants (−0.040, −0.012, −0.054), so on 12/12 numerical variants.
  ReMasker better than the strong tier's best on letter 40nan (−0.047) and 60nan (−0.072), worse at 80nan (+0.040):
  4 of 12 overall (pendigits and letter at 40/60nan), the pre-registered threshold. medusa1's CSVs SHA-256 6/6 OK.
- **Conclusion:** an ADR amending 0021 to admit ReMasker to the strong tier is proposed for the user's decision (not
  written); against it, every win is on the two large tables at 40–60nan, and a fold costs 58 min on letter_40nan. The
  accepted sentence's count becomes 12, with letter added beside pendigits; wording the user's.

### E160 · ReMasker off MCAR: the MAR and MNAR families (pre-registered 2026-11-07 21:46 GMT-3)

- **Status:** done 2026-11-08 02:38 GMT-3 (pre-registered 2026-11-07 21:46 GMT-3 on the user's go, "De acordo, va"). T53.
- **Hypothesis:** does ReMasker (paper rule) gain ground on TRIDENT off MCAR, as its paper's robustness claim would
  suggest?
- **Scenarios:** MAR: E64's `{biodeg,kc2,vehicle}_{marf,marfctl}_{20,60}nan` × 404/505/606; MNAR: E45/E46's
  `{biodeg,kc2,vehicle}_probit_{20,60}nan` and MCAR controls × 42/7/13; 72 pairs on gorgona8.
- **Measures and decision rule:** per variant H/K − ReMasker, ReMasker − strong/bar; (H − ReMasker) mechanism minus
  control per table-rate; primary over 12 table-rates, supported if worse on ≥4 and better on ≤1, refuted if worse on
  ≤1, mixed otherwise. Read once with all pairs in.
- **Sources:** [imputation-protocol/58](tickets/imputation-protocol/58-remasker-off-mcar.md);
  `remasker_offmcar_report.py`, `run_remasker_lanes.py --seeds`.
- **Amendment 2026-11-08 10:50 GMT-3:** the pre-launch fold check compared mean/mode's `impute_score`, which is 1 by
  construction, so it proved nothing. Redone on `rmse_num_z` and `mae_num_z` for the same five variants, it holds
  (max |diff| 4e-16): the rebuilt folds are the runs' own.
- **Results:** primary refuted: (H − ReMasker), mechanism minus control, worse on 1 of 12 table-rates (biodeg probit
  60nan, +0.059), better on 5. MAR: TRIDENT's lead grows on 4/6 (−0.07 to −0.22), none worse; MNAR: 4 no difference, 1
  better, 1 worse. H better than ReMasker on 11/12 mechanism variants (kc2_probit_60nan no difference); ReMasker worse
  than the strong tier on 10/12.
- **Conclusion:** ReMasker does not gain ground on TRIDENT off MCAR; a sentence for the user, no default, bar or tier
  change.

### E161 · ReMasker on the MIMIC-IV tables with natural gaps (pre-registered 2026-11-08 10:50 GMT-3)

- **Status:** done 2026-11-08 13:46 GMT-3, primary better on both tables but the arm is in doubt (pre-registered 2026-11-08 10:50 GMT-3 on the user's go, "Execute d e c"). T53.
- **Hypothesis:** none directional. E148's comparison gets a deep baseline on gaps a clinician left.
- **Scenarios:** ReMasker (paper rule) on E148's masked cells, `mimic-{cardio,sofa}_natural` × 42/7/13, 6 pairs.
  ReMasker sees the numerical columns only and mode-fills the categorical ones. Cardio runs on medusa1, SOFA on
  gorgona8 (ADR 0035).
- **Measures and decision rule:** per table, decoder − ReMasker `rmse_num_z`, 15 fold pairs, t interval, Holm over two
  tables. Better or worse at adjusted p < 0.05 by sign. Descriptive: `mae_num_z`, `impute_score` (with the mode
  caveat), ReMasker − the best fixed baseline and − TabPFN on `rmse_num_z`. Read once with all pairs in.
- **Sources:** [mimic/09](tickets/mimic/09-remasker-natural-gaps.md); `remasker_run.py` (categorical mode fill),
  `remasker_mimic_report.py`.
- **Results:** decoder − ReMasker `rmse_num_z` −0.809 [−0.970, −0.648] on cardio and −0.875 [−1.106, −0.644] on SOFA,
  Holm p < 0.0001, both better. ReMasker scores 1.620 and 1.761, against mean fill's 1.01–1.04 and 1.00–1.02 on the same
  cells: +0.80 and +0.86 above the best fixed baseline, +0.77 and +0.86 above TabPFN. All 600 epochs ran.
- **Conclusion:** better by the rule, but ReMasker is worse than the mean on these tables, so the comparison says
  nothing about a competent deep baseline and no sentence is drawn. A diagnostic follows off the record; a changed arm
  would be a new E-id.
- **Diagnostic and sentence (2026-11-08 20:24 GMT-3):** a fold-1 diagnostic per column, explanatory, put ReMasker's
  error in the columns whose values pile at an end of the min-max scale: vasopressor doses, `gcs_min`, troponin and
  lactate, 1.3–4.3 against the mean's ~1. On correlated columns it scores 0.39–0.71 against the mean's ~1. The error
  is not over-fitting. Thesis sentence accepted: "Nas tabelas da MIMIC-IV, o ReMasker como publicado fica abaixo até
  do preenchimento pela média; o erro se concentra nas colunas cujos valores se acumulam no limite da escala, como as
  doses de vasopressor." biodeg and kc2 have such columns too; E157–E160 stand as read.

### E162 · The deployable hybrid with missForest where TRIDENT trails it (pre-registered 2026-11-08 11:01 GMT-3)

- **Status:** done 2026-11-08 11:46 GMT-3, supported (pre-registered 2026-11-08 11:01 GMT-3 on the user's go, "Execute d e c"). T54.
- **Hypothesis:** T39's deployable `table` rule, with missForest in TabPFN's place, closes TRIDENT's 80nan gap to
  missForest on `vehicle_80nan` and `biodeg_80nan`.
- **Scenarios:** E89's (1212/2323/3434) and E90's (4545/5656/6767) cell tables, missForest refit per training fold
  (CPU, the run's logged missForest score asserted fold by fold); arms H, missForest, the `table` hybrid.
- **Measures and decision rule:** fold-pair verdict with 1% SESOI. Primary on E90's seeds: supported if the hybrid is
  better than H and not worse than missForest on both variants, refuted if better than H on neither, mixed otherwise.
  E89's seeds beside. Read once with all 12 pairs in.
- **Results:** missForest's refit equals the run's score on all 60 folds. E90's seeds: `table` hybrid − H −0.064
  (vehicle) and −0.072 (biodeg), hybrid − missForest −0.021 and −0.012, all better; H − missForest +0.044 and +0.060.
  E89's seeds agree on every call. The `column` rule trails `table` on every reading.
- **Conclusion:** supported: the deployable rule with missForest as the other side turns TRIDENT's 80nan loss on these
  two tables into a lead over missForest. Extending ADR 0031 decision 6 is the user's call. A deployable version still
  needs a rule that picks the other side without the complete table; this study did not test one.
- **Sources:** [imputation-protocol/59](tickets/imputation-protocol/59-missforest-hybrid.md); `missforest_hybrid.py`.

### E163 · The deployable hybrid on the MIMIC-IV transplant variants (pre-registered 2026-11-08 21:08 GMT-3)

- **Status:** done 2026-11-09 00:09 GMT-3, supported (pre-registered 2026-11-08 21:08 GMT-3 on the user's go, "faça 1 2 e 3"). T55.
- **Hypothesis:** ADR 0031 decision 6's `table` hybrid, with TabPFN as the other side, closes H's gap to TabPFN on
  E149's SOFA `tmatch` variant and does no harm on the cardio one.
- **Scenarios:** H (deployable readout) on E149's six transplant variants × 42/7/13, 18 runs on medusa1, tag
  `mimic-hybrid-2026-11-08`. TabPFN and missForest are refit offline per training fold. Methods: H, TabPFN,
  missForest, `table_tabpfn`, `table_missforest`, and `pick` (the hybrid that scores lower on the validation
  cells).
- **Measures and decision rule:** fold-pair verdict, 1% SESOI. On the two `tmatch` variants:
  - supported if better than H on at least one, worse than H on neither, and worse than TabPFN on neither;
  - refuted if better than H on neither, or worse than H on either;
  - mixed otherwise.

  Everything else is descriptive. Read once with all 18 in.
- **Results:** on the SOFA `tmatch`, where H trails TabPFN (0.9156 against 0.8951), `table_tabpfn` is better than H
  (−0.0151 [−0.0212, −0.0090]) and not worse than TabPFN (+0.0054 [−0.0010, +0.0118]). On the cardio `tmatch` it is
  equivalent to H (−0.0034) and better than TabPFN (−0.0674). It is better than H on the other four variants too, and
  worse than TabPFN on `mimic-sofa-donor_trand_20nan` (+0.0111). `table_missforest` is never worse than H or
  missForest, but gains less. `pick` is never worse than H and adds nothing over `table_tabpfn` (worse on the SOFA
  `tmatch`, +0.0071).
- **Conclusion:** supported. The accepted rule's hybrid carries to the clinical transplant variants. Extending ADR 0031
  decision 6 to clinical tables and the thesis sentence are the user's call.
- **Decision (2026-11-09 19:51 GMT-3):** ADR 0031 decision 6's scope extended to the MIMIC-IV transplant variants with E163 and E166, on the user's decision ("vamos no 2b e 3").
- **Sources:** [mimic/10](tickets/mimic/10-hybrid-transplant.md); `mimic_hybrid.py`, `missforest_hybrid.py`.

### E164 · The missForest-side hybrid on every variant with T39's cell tables (pre-registered 2026-11-08 21:14 GMT-3)

- **Status:** done 2026-11-08 22:05 GMT-3, mixed (pre-registered 2026-11-08 21:14 GMT-3 on the user's go, "faça 1 2 e 3"). T54.
- **Hypothesis:** E162's missForest-side `table` hybrid does no harm where no one chose the variant.
- **Scenarios:** E90/E91/E93/E95's 38 variants × 4545/5656/6767, 114 pairs. missForest is refit per training fold on
  medusa1 (CPU) and asserted equal to the runs' logged score. The user's literal scope, 80nan where H trails
  missForest, held only E162's two variants; this is the extension, disclosed.
- **Measures and decision rule:** fold-pair verdict, 1% SESOI.
  - supported if worse than H on none and worse than missForest on at most 2;
  - refuted if worse than H on 2 or more, or worse than missForest on 5 or more;
  - mixed otherwise.

  Secondary: better than H, overall and on the 7 variants where H trails missForest.
- **Results:** `table_missforest` is worse than H on one of 38, `kc2_marf_60nan` (+0.0213 [+0.0017, +0.0409]), and
  worse than missForest on none. It is better than H on 23 of 38 and on all 7 where H trails missForest (−0.013 to
  −0.072). The missForest assert held on all 570 folds.
- **Conclusion:** mixed, one loss short of supported. Extending ADR 0031 decision 6 to missForest is the user's call.
- **Sources:** [imputation-protocol/60](tickets/imputation-protocol/60-missforest-hybrid-generality.md); `missforest_generality.py`.

### E165 · A deployable rule that picks the hybrid's other side (pre-registered 2026-11-08 21:14 GMT-3)

- **Status:** done 2026-11-08 22:05 GMT-3, mixed (pre-registered 2026-11-08 21:14 GMT-3 on the user's go, "faça 1 2 e 3"). T54.
- **Hypothesis:** picking TabPFN or missForest per fold by the validation cells beats ADR 0031 decision 6's TabPFN-side
  hybrid on some variants and costs nothing elsewhere.
- **Scenarios:** E164's 114 pairs. Per fold, the side whose `table` hybrid scores lower on fold k's validation cells,
  with a tie going to TabPFN. The side is picked on the same cells as the weights, which is stated.
- **Measures and decision rule:** fold-pair verdict, 1% SESOI.
  - supported if worse than H on none, worse than `table_tabpfn` on at most 1, and better on at least 2;
  - refuted if worse than `table_tabpfn` on 3 or more, or better on none;
  - mixed otherwise.

  Read after E164.
- **Results:** the pick is worse than H on 2 (`spambase_probit_60nan` +0.0062, `kc2_marf_60nan` +0.0182). Against
  `table_tabpfn` it is better on 6 (the biodeg/vehicle probit variants, electricity, letter and spambase at 20nan) and
  worse on 1 (`kc2_probit_60nan` +0.0047). Against `table_missforest` it is better on 13 and worse on 4. It took
  missForest on 33% of folds.
- **Conclusion:** mixed. Picking the side helps where missForest is the better side and costs on two small tables. No
  ADR change; a cross-fit pick is the user's call.
- **Sources:** [imputation-protocol/61](tickets/imputation-protocol/61-hybrid-side-pick.md); `missforest_generality.py`.

### E166 · E163 on fresh seeds (pre-registered 2026-11-09 00:57 GMT-3)

- **Status:** done 2026-11-09 19:35 GMT-3, supported; pre-registered 2026-11-09 00:57 GMT-3 on the user's go ("A: E163 em sementes novas"). T55.
- **Hypothesis:** E163's result (the TabPFN-side `table` hybrid better than H on the SOFA `tmatch`, never worse than H or
  TabPFN on the two `tmatch` variants) replicates on seeds 4545/5656/6767.
- **Scenarios:** E163's six MIMIC-IV transplant variants × 4545/5656/6767, 18 runs of H on medusa1, tag
  `mimic-hybrid-seeds-2026-11-09`, after E167's runs in the same four queues.
- **Measures and decision rule:** E163's, unchanged (fold-pair verdict, 1% SESOI; supported / refuted / mixed on the two
  `tmatch` variants). Read once with all 18 in.
- **Amendment (2026-11-09 12:00 GMT-3), stalled, nothing read:** all 54 runs trained by 04:07 GMT-3. During the offline pass TabPFN ran out of GPU memory on the spambase pairs at 04:21 GMT-3. Another user's job held 26.4 GB of each card, and TabPFN keeps one model per column. At about 04:48 GMT-3 medusa1's GPU 0 failed ("Unknown Error"), and CUDA has been unusable on both cards since. After that TabPFN fell back to the CPU: `kc2_marf_60nan` s7, `kc2_probit_60nan` s42/s13 and E166's nine cardio cells were computed there, and `electricity_20nan` s7 is uncertain. The pass refused the SOFA tables (over 1000 rows). Pairs without cells: E167's letter_20nan s7/s13 and all six spambase pairs; E166's nine SOFA cells. Recomputing on a GPU, and where, is the user's call.
- **Amendment (2026-11-09 12:23 GMT-3), the offline pass moves to gorgona8 (the user's decision, "rode o tabpfn na gorgona8 mesmo"):** H's runs stay medusa1's. Their selection files and ledgers were copied to the same paths on gorgona8, and the store copy there holds all 54 parents. The TabPFN and missForest refits are redone on gorgona8's GPU and CPU for all 54 pairs, not only the missing ones, so that every pair's other side comes from one machine and one device. The H-ledger and missForest asserts still apply. This departs from ADR 0035, which wants every arm of a pair on one machine: H is from medusa1 and TabPFN from gorgona8, the same split in every pair. medusa1's partial cells are kept under `medusa1-partial/`. Comparing their TabPFN fills with gorgona8's is a device check only, not a read.
- **Results (read once 2026-11-09 19:35 GMT-3, on gorgona8 at c211f20):** on the SOFA `tmatch` the TabPFN-side hybrid is
  better than H (−0.0114 [−0.0178, −0.0049]) and has no call against TabPFN (+0.0061); on the cardio `tmatch` no call
  against H (−0.0022) and better than TabPFN (−0.0561). Better than H on 5 of 6 variants, worse than TabPFN on
  `mimic-sofa-donor_trand_20nan` only (+0.0149, outside the primary). The missForest side is better than H on 3 of 6.
  Descriptive: the cross-fit pick is worse than `table_tabpfn` on the SOFA `tmatch` (+0.0054 [+0.0007, +0.0102]).
- **Conclusion:** supported, E163 replicates: on the SOFA `tmatch` the hybrid closes H's gap to TabPFN and is not
  worse than either. Extending ADR 0031 decision 6 to clinical tables is the user's call. The cross-fit pick's loss to
  the TabPFN-side hybrid on the SOFA `tmatch` is a point against adopting it on clinical tables without E169.
- **Decision (2026-11-09 19:51 GMT-3):** ADR 0031 decision 6's scope extended to the MIMIC-IV transplant variants with E163 and E166, on the user's decision ("vamos no 2b e 3").
- **Sources:** [mimic/11](tickets/mimic/11-hybrid-transplant-seeds.md); `mimic_hybrid.py --study e166`.

### E167 · E164 and E165 on fresh seeds (pre-registered 2026-11-09 00:57 GMT-3)

- **Status:** done 2026-11-09 19:01 GMT-3, supported (the pick mixed); pre-registered 2026-11-09 00:57 GMT-3 on the user's go ("B: E164/E165 confirmatório"). T54.
- **Hypothesis:** on the 12 variants that decided E164 and E165, the missForest-side hybrid does no harm and the side pick
  beats the TabPFN-side hybrid on some at no cost, on seeds 42/7/13.
- **Scenarios:** 12 variants (E164's 7 where H trails missForest, E165's 3 losses and 2 other wins) × 42/7/13, 36 runs of
  H on medusa1, tag `hybrid-fresh-seeds-2026-11-09`; TabPFN and missForest refit offline per fold.
- **Measures and decision rule:** fold-pair verdict, 1% SESOI.
  - `table_missforest`: supported if worse than H on none and worse than missForest on at most 1; refuted if worse than
    H on 2+ or worse than missForest on 3+; mixed otherwise.
  - pick: E165's rule unchanged.

  Read once with all 36 in.
- **Amendment (2026-11-09 12:00 GMT-3), stalled, nothing read:** all 54 runs trained by 04:07 GMT-3. During the offline pass TabPFN ran out of GPU memory on the spambase pairs at 04:21 GMT-3. Another user's job held 26.4 GB of each card, and TabPFN keeps one model per column. At about 04:48 GMT-3 medusa1's GPU 0 failed ("Unknown Error"), and CUDA has been unusable on both cards since. After that TabPFN fell back to the CPU: `kc2_marf_60nan` s7, `kc2_probit_60nan` s42/s13 and E166's nine cardio cells were computed there, and `electricity_20nan` s7 is uncertain. The pass refused the SOFA tables (over 1000 rows). Pairs without cells: E167's letter_20nan s7/s13 and all six spambase pairs; E166's nine SOFA cells. Recomputing on a GPU, and where, is the user's call.
- **Amendment (2026-11-09 12:23 GMT-3), the offline pass moves to gorgona8 (the user's decision, "rode o tabpfn na gorgona8 mesmo"):** H's runs stay medusa1's. Their selection files and ledgers were copied to the same paths on gorgona8, and the store copy there holds all 54 parents. The TabPFN and missForest refits are redone on gorgona8's GPU and CPU for all 54 pairs, not only the missing ones, so that every pair's other side comes from one machine and one device. The H-ledger and missForest asserts still apply. This departs from ADR 0035, which wants every arm of a pair on one machine: H is from medusa1 and TabPFN from gorgona8, the same split in every pair. medusa1's partial cells are kept under `medusa1-partial/`. Comparing their TabPFN fills with gorgona8's is a device check only, not a read.
- **Results (read once 2026-11-09 19:01 GMT-3, on gorgona8 at 14fa1e0):** `table_missforest` is worse than H on none of 12
  and worse than missForest on none; better than H on 10, all 7 TRAILS among them, and better than missForest on 9. The
  in-sample pick is worse than H on `spambase_probit_60nan` (+0.0066 [+0.0022, +0.0110]); against `table_tabpfn` better
  on 6, worse on none.
- **Conclusion:** supported: the missForest-side hybrid does no harm on fresh seeds and helps where H trails missForest.
  The in-sample pick is mixed, its spambase_probit loss replicates. Extending ADR 0031 decision 6 to missForest is the
  user's call.
- **Sources:** [imputation-protocol/62](tickets/imputation-protocol/62-hybrid-fresh-seeds.md); `hybrid_fresh_seeds.py`.

### E168 · A cross-fit side pick (pre-registered 2026-11-09 00:57 GMT-3)

- **Status:** done 2026-11-09 19:01 GMT-3, supported; pre-registered 2026-11-09 00:57 GMT-3 on the user's go ("C: escolha cross-fit"). T54.
- **Hypothesis:** choosing TabPFN or missForest by each side's held-out-group score on the validation cells, rather than
  on the cells that chose its weights, removes E165's losses to H and keeps its gains.
- **Scenarios:** development reading on E164/E165's 38 variants (descriptive); primary on E167's 12 fresh variants.
- **Measures and decision rule:** E165's rule applied to `crossfit`; secondary `crossfit` − `pick`. Fold-pair verdict,
  1% SESOI.
- **Development reading (2026-11-09 01:02 GMT-3, descriptive):** on the 38 variants the cross-fit pick is worse than H on 1
  (`spambase_probit_60nan`), better than `table_tabpfn` on 6 and worse on none; E165's two kc2 losses are gone. `crossfit` −
  `pick` has no call anywhere.
- **Results (read once 2026-11-09 19:01 GMT-3, in E167's printout):** on the 12 fresh variants the cross-fit pick is
  worse than H on none (`spambase_probit_60nan` equivalent, +0.0018), better than `table_tabpfn` on 7 and worse on none.
  `crossfit` − `pick` has no better or worse call. It took missForest on 54% of folds, the pick on 47%.
- **Conclusion:** supported: the cross-fit pick removes the in-sample pick's loss to H and keeps its gains over the
  accepted hybrid. E169 tests it on the other 26 variants before it goes to the user as an ADR 0031 amendment.
- **Sources:** [imputation-protocol/63](tickets/imputation-protocol/63-crossfit-side-pick.md); `missforest_hybrid.both_sides`.

### E169 · The cross-fit side pick on the other 26 variants (pre-registered 2026-11-09 19:17 GMT-3)

- **Status:** done 2026-11-10 12:41 GMT-3, mixed; pre-registered 2026-11-09 19:17 GMT-3 on the user's go ("E169
  generalidade"). T54.
- **Hypothesis:** E168's cross-fit pick does no harm outside the 12 variants that motivated it: never worse than H, and
  not worse than the accepted TabPFN-side hybrid (`table_tabpfn`, ADR 0031 decision 6) on more than one.
- **Scenarios:** the other 26 of E164's 38 variants × 42/7/13, 78 runs of H on medusa1, tag
  `hybrid-crossfit-generality-2026-11-09`; TabPFN and missForest refit offline per fold on medusa1 (ADR 0035).
- **Measures and decision rule:** fold-pair verdict, 1% SESOI. Supported if worse than H on none and worse than
  `table_tabpfn` on at most 1; refuted if worse than H on 2+ or worse than `table_tabpfn` on 3+; mixed otherwise. The
  "better on 2+" clause of E168 is dropped because the development printout shows a gain on only one of these 26
  (disclosed in the ticket). Secondary: gains over `table_tabpfn`, `crossfit` − `pick`, `table_missforest` against H and
  missForest. Read once with all 78 in.
- **Sources:** [imputation-protocol/64](tickets/imputation-protocol/64-crossfit-generality.md); `hybrid_fresh_seeds.py --study e169`.
- **Amendment (2026-11-09 22:44 GMT-3), stalled:** all 78 runs of H done on medusa1; its GPU 0 failed again at ~22:40
  during the offline pass (4 pairs done), and CUDA is unusable on both cards. Nothing read; where to redo the pass is the
  user's call. Details in the ticket.
- **Amendment (2026-11-09 23:20 GMT-3), offline pass to gorgona8 (the user's decision):** all 78 pairs' TabPFN and
  missForest refits redone on gorgona8 after E171/E172, H's selections and ledgers copied from medusa1; read on gorgona8.
  Departs from ADR 0035 (H on medusa1, the other side on gorgona8, in every pair).

- **Results (read once 2026-11-10 12:41 GMT-3, on gorgona8 at c11458c):** `crossfit` is worse than H on 1 of 26
  (`biodeg_probit2p0_60nan`, +0.0095, where `table_tabpfn` also loses, +0.0106) and worse than `table_tabpfn` on 2
  (`credit-g_marf_60nan` +0.0115, `biodeg_20nan` +0.0062); better than `table_tabpfn` on none, better than H on 19.
  `table_missforest` worse than H on `credit-g_80nan` (+0.0121), never worse than missForest.
- **Conclusion:** mixed: outside the 12 variants that motivated it the cross-fit pick gains nothing over the accepted
  hybrid and loses to it on 2. With E171/E172, no case for it replacing `table_tabpfn`; the user's call.

### E170 · Does the cross-fit pick remove the hybrid's weakness off MCAR? (pre-registered 2026-11-09 19:59 GMT-3)

- **Status:** done 2026-11-10 12:41 GMT-3, mixed; pre-registered 2026-11-09 19:59 GMT-3 on the user's go ("Leitura sem
  GPU"), before E169's read. T54.
- **Hypothesis:** off MCAR, where the accepted TabPFN-side hybrid lost to H (E93, E167 on `spambase_probit_60nan`), the
  cross-fit pick is never worse than H.
- **Scenarios:** E93's off-MCAR variants among E169's 26 (`biodeg_probit1p0/2p0_60nan`, the marf variants of biodeg,
  vehicle, spambase and credit-g), seeds 42/7/13, E169's cells; no new run.
- **Measures and decision rule:** fold-pair verdict, 1% SESOI. Supported if `crossfit` is worse than H on none of 6,
  refuted if on 2+, mixed if on 1. Secondary: gains over H, `table_tabpfn` against H, `crossfit` against `table_tabpfn`.
  Read once in E169's printout.
- **Sources:** [imputation-protocol/65](tickets/imputation-protocol/65-crossfit-off-mcar.md); `hybrid_fresh_seeds.py --study e169 --tally`.
- **Amendment (2026-11-09 23:20 GMT-3):** read on gorgona8 with E169, whose offline pass moved there.
- **Results (read once 2026-11-10 12:41 GMT-3, in E169's printout):** `crossfit` worse than H on
  `biodeg_probit2p0_60nan` (+0.0095), where `table_tabpfn` also loses (+0.0106); better than H on the four marf
  variants; worse than `table_tabpfn` on `credit-g_marf_60nan`.
- **Conclusion:** mixed: with E172 (+0.0066 there, both sides losing), every hybrid loses to H under the steepest
  self-masking on two seed sets. The MCAR-only scope stands.

### E171 · The cross-fit side pick on the MIMIC-IV transplant variants (pre-registered 2026-11-09 21:18 GMT-3)

- **Status:** done 2026-11-10 04:00 GMT-3, mixed; pre-registered 2026-11-09 21:18 GMT-3 on the user's go ("Os dois em
  sequência"). T55.
- **Hypothesis:** on the MIMIC `tmatch` variants the cross-fit pick is not worse than H or than the accepted TabPFN-side
  hybrid; E166's descriptive loss to `table_tabpfn` on the SOFA `tmatch` (+0.0054) does not replicate.
- **Scenarios:** E149's six MIMIC-IV transplant variants × 101/202/303, 18 runs of H, tag
  `mimic-hybrid-crossfit-2026-11-09`; TabPFN and missForest refit offline; all on gorgona8 (ADR 0035).
- **Measures and decision rule:** fold-pair verdict, 1% SESOI, on the two `tmatch`. Supported if `crossfit` is worse
  than H on neither and worse than `table_tabpfn` on neither; refuted if worse than H on either or worse than
  `table_tabpfn` on both; mixed otherwise. Read once with all 18 in.
- **Sources:** [mimic/12](tickets/mimic/12-hybrid-crossfit-seeds.md); `mimic_hybrid.py --study e171`.
- **Results (read once 2026-11-10 04:00 GMT-3, on gorgona8 at cfc6470):** `crossfit` is worse than H on neither `tmatch`
  (cardio −0.0055, SOFA −0.0088, no call). It is worse than `table_tabpfn` on the SOFA `tmatch` (+0.0091
  [+0.0013, +0.0169]) and equivalent on the cardio `tmatch`. On all six: worse than H on none, worse than `table_tabpfn`
  on the SOFA `tmatch` and `trand` (+0.0103). E163's rule on `table_tabpfn`, descriptive: supported a third time.
- **Conclusion:** mixed: E166's loss to the accepted hybrid on the SOFA `tmatch` replicates. The cross-fit pick does no
  harm against H on clinical tables but is worse than the hybrid ADR 0031 already accepts there; an amendment for it
  should not cover clinical tables (the user's call).

### E172 · The cross-fit side pick on E93's off-MCAR variants, fresh seeds (pre-registered 2026-11-09 21:18 GMT-3)

- **Status:** done 2026-11-10 04:01 GMT-3, mixed; pre-registered 2026-11-09 21:18 GMT-3 on the user's go ("Os dois em
  sequência"). T54.
- **Hypothesis:** on E93's 12 self-masking MNAR and MAR variants, where the accepted hybrid lost to H on
  `spambase_probit_60nan` twice, the cross-fit pick is never worse than H.
- **Scenarios:** 12 variants × 101/202/303, 36 runs of H, tag `hybrid-crossfit-offmcar-2026-11-09`; TabPFN and
  missForest refit offline; all on gorgona8 after E171.
- **Measures and decision rule:** fold-pair verdict, 1% SESOI. Supported if `crossfit` is worse than H on none of 12,
  refuted if on 2+, mixed if on 1. Secondary: gains over H, `table_tabpfn` against H, `crossfit` against
  `table_tabpfn`. Read once with all 36 in.
- **Sources:** [imputation-protocol/66](tickets/imputation-protocol/66-crossfit-off-mcar-seeds.md); `hybrid_fresh_seeds.py --study e172`.
- **Results (read once 2026-11-10 04:01 GMT-3, on gorgona8 at cfc6470):** `crossfit` is worse than H on one of 12,
  `biodeg_probit2p0_60nan` (+0.0066 [+0.0043, +0.0090]), where it took missForest on no fold and where both hybrid
  sides lose to H. Better than H on 7. `table_tabpfn` is worse than H on 2 (`biodeg_probit2p0_60nan`,
  `spambase_probit_60nan` +0.0067); `crossfit` is equivalent to H on spambase_probit, never worse than `table_tabpfn`,
  better on 4.
- **Conclusion:** mixed: the cross-fit pick removes E93's spambase_probit loss on a third seed set but not the loss
  both sides share under the steepest self-masking. The MCAR-only scope stays; moving it is the user's call after
  E169/E170.

### E174 · ADR 0031 decision 6's hybrid at the thesis seeds, on the 26 MCAR variants (pre-registered 2026-11-10 16:40 GMT-3)

- **Status:** done, supported (read once 2026-11-12 18:05 GMT-3); pre-registered 2026-11-10 16:40 GMT-3 on the user's go ("Os dois em sequência", with E173). T54.
- **Hypothesis:** the deployable TabPFN-side hybrid (`table_tabpfn`) holds at the thesis table's seeds 101/202/303 on
  the 26 MCAR variants of E164's 38: never worse than H, worse than TabPFN on at most one.
- **Scenarios:** 26 variants × 101/202/303, 78 runs of H, tag `hybrid-thesis-seeds-2026-11-10`; TabPFN and missForest
  refit offline; all on gorgona8 (ADR 0035).
- **Measures and decision rule:** fold-pair verdict, 1% SESOI. Supported if `table_tabpfn` is worse than H on none and
  worse than TabPFN on at most 1; refuted if worse than H on 2+ or worse than TabPFN on 3+; mixed otherwise. Secondary:
  gains over H and TabPFN, `table_missforest` against H, `crossfit` against `table_tabpfn`. Read once with all 78 in.
  Disclosed: on 42/7/13 it is worse than either on none of the 26.
- **Amendment, 2026-11-11 02:11 GMT-3 (paused, nothing read):** medusa1, the store's leader, went silent at about
  00:42 GMT-3 (no route to host). The three `pendigits_20nan` runs failed at 02:04 on their last MLflow call, the three
  `pendigits_40nan` runs at 02:10; the queues were stopped with the STOP file. 12 of 78 runs and their pairs are done
  (`letter_20nan`, `electricity_20/40/80nan`). A waiter relaunches the same queues once the leader answers twice, five
  minutes apart; finished cells are skipped, the failed ones rerun, and new offline lanes (`cells_resume.sh`) read only
  the training lines after the relaunch. Same machine, seeds, variants and rule; E173 still follows.
- **Amendment, 2026-11-11 23:25 GMT-3 (nothing read):** relaunched at 14:06; queues complete at 22:23 without failure.
  The three `pendigits_20nan` runs had not rerun (their selections were written before the outage's failure), so these
  were moved aside; medusa1 went silent again at about 23:00, and `resume2.sh` reruns them when it answers. 75 of 78 done.
- **Amendment, 2026-11-12 16:46 GMT-3 (nothing read):** medusa1 back about 15:10 on 2026-11-12, relaunched 15:20; the three
  `pendigits_20nan` runs finished at 16:26 (78 of 78). Their offline cells failed at 16:41 on "2 ledgers" (the lost
  runs' result directories beside the reruns'); those directories were moved aside and the three cells taken again
  from 16:43, same command and asserts.
- **Results (read once 2026-11-12 18:05 GMT-3, on gorgona8 at 5a09a53, all 78 pairs in):** `table_tabpfn` is worse than
  H on none of the 26 and worse than TabPFN on one, `credit-g_80nan` (+0.0068 [+0.0016, +0.0119]). Better than H on 19
  (no call on 6, equivalent on `spambase_20nan`), better than TabPFN on 16 (equivalent on 6, no call on 3).
  `table_missforest` worse than H on none; `crossfit` and `pick` worse than `table_tabpfn` on `pendigits_20nan` only
  (+0.0006).
- **Conclusion:** supported: decision 6's hybrid holds at the thesis seeds on the 26 MCAR variants, a third seed set
  after 4545/5656/6767 and 42/7/13 (there better than H on 23, worse than TabPFN on none). The thesis table has its
  hybrid column on its primary seeds; no ADR change proposed.
- **Sources:** [imputation-protocol/67](tickets/imputation-protocol/67-hybrid-thesis-seeds.md); `hybrid_fresh_seeds.py --study e174`.

### E173 · ADR 0031 decision 6's hybrid on the MIMIC-IV tables with natural gaps (pre-registered 2026-11-10 16:45 GMT-3)

- **Status:** done, supported (read once 2026-11-12 21:22 GMT-3); pre-registered 2026-11-10 16:45 GMT-3 on the user's go ("Os dois em sequência", after E174). T55.
- **Hypothesis:** on E148's two tables with natural gaps, the deployable TabPFN-side hybrid (`table_tabpfn`) is better
  than H on at least one, worse than H on neither and worse than TabPFN on neither, on each of two seed sets.
- **Scenarios:** `mimic-cardio_natural`, `mimic-sofa_natural` × 101/202/303 (`--study e173`) and × 4545/5656/6767
  (`--study e173b`), 12 runs of H, scored on the masked population (the tables have no induced cells); TabPFN and
  missForest refit offline; all on gorgona8 after E174's queues. The helpers gained a `population` argument (default
  `induced`, E171's printout unchanged; the masked path reproduces E148's logged scores).
- **Measures and decision rule:** fold-pair verdict, 1% SESOI. Per seed set E163's rule (refuted if better than H on
  neither or worse on either; supported if otherwise worse than TabPFN on neither; mixed otherwise). Supported if both
  sets read supported, refuted if either reads refuted, mixed otherwise. Read once with all 12 in.
- **Amendment, 2026-11-11 23:25 GMT-3 (nothing read):** the first four runs, started 22:26, were lost to medusa1's
  second outage (about 23:00); STOP set, trainers stopped, their selections moved aside. Every run reruns once the
  leader answers (E174's `resume2.sh`); design and rule unchanged.
- **Amendment, 2026-11-12 16:03 GMT-3 (nothing read, no run exists yet):** medusa1 is back and the user allowed queues
  on it. Split by seed set (ADR 0035): 101/202/303 wholly on gorgona8, 4545/5656/6767 wholly on medusa1 (GPU 1 only);
  each set's tally is read on its machine, both in one sitting. Rule unchanged.
- **Amendment, 2026-11-12 16:46 GMT-3 (nothing read):** the four result directories of the lost runs were moved aside on
  gorgona8 before any `e173` cell ran, so its cells find one ledger per fold (E174's cells had failed on two).
- **Amendment, 2026-11-12 21:08 GMT-3 (nothing read):** medusa1 rebooted at 17:38 with all six `e173b` runs finished and five
  of six cells done; the cell it killed (`mimic-sofa_natural` s5656) was taken again from 21:06 with the same lane script.
- **Results (read once 2026-11-12 21:22 GMT-3; `e173` on gorgona8 at 8c8bc81, `e173b` on medusa1 at 27ed35e, all 12
  pairs in):** on each seed set `table_tabpfn` is better than H on `mimic-cardio_natural` (−0.0025 [−0.0049, −0.0000];
  −0.0043 [−0.0069, −0.0017]), equivalent to H on `mimic-sofa_natural` (−0.0017; −0.0007) and better than TabPFN on
  both (cardio −0.0462 / −0.0432, SOFA −0.0183 / −0.0215). `table_missforest` worse than H on none; `crossfit` worse than
  `table_tabpfn` on none.
- **Conclusion:** supported on both seed sets: the hybrid is never worse than either side on the natural-gap tables.
  Its gain over H is small (0.3% to 0.5% of H's score on cardio, none on SOFA); the lead over TabPFN is H's own (E148).
  The user extended decision 6's scope to these two tables on 2026-11-12 22:24 GMT-3 ("sim, extenda!"; ADR 0031).
- **Sources:** [mimic/13](tickets/mimic/13-hybrid-natural-gaps.md); `mimic_hybrid.py --study e173` / `e173b`.

### E175 · Multiple imputation from H's fills: do Rubin's intervals cover? (pre-registered 2026-11-12 23:13 GMT-3)

- **Status:** done, primary 1 supported, primary 2 not met (read once 2026-11-12 23:16 GMT-3); pre-registered 2026-11-12 23:13 GMT-3 on the user's go ("gostei do 4 também"; design "de acordo com suas recomendações"). T56.
- **Hypothesis:** M = 20 draws built around H's point fill from the residuals of the fold's hidden observed
  validation cells give Rubin intervals that cover whole-table estimands better than the single fill does, and
  nearly at the nominal 0.95.
- **Scenarios:** offline on E174's cells, no training of TRIDENT: `biodeg`, `kc2`, `vehicle`, `credit-g`, `pendigits` at
  20/40/80% MCAR × 101/202/303 (45 cells, 5 folds each). Arms on the same test rows: `CD` (truth, control), `SI`
  (H once), `MI-D` (deployable residual draws), `MI-O` (oracle pool, binned by the row's gap count), `MICE` (ICE with
  fills drawn from each conditional). Estimands: numerical means, categorical shares, slopes between neighbouring
  numerical columns, against the complete table's value. All on medusa1's CPUs.
- **Measures and decision rule:** coverage per fold and its shortfall u = max(0, 0.95 − coverage); fold-pair verdict,
  SESOI 0.01. Primary 1, u(MI-D) − u(SI): supported if better on at least 10 of 15 variants and worse on at most 1,
  refuted if better on 5 or fewer or worse on 4 or more, mixed otherwise. Primary 2: MI-D's mean coverage at least
  0.90 on at least 10 of 15. Secondary: u(MI-D) − u(MICE); width, shift and λ against `CD`. Read once with all 45 in.
- **Results (read once 2026-11-12 23:16 GMT-3, on medusa1 at 45cc64b, all 45 cells in):** u(MI-D) − u(SI) better on 13 of 15, worse
  on none (`pendigits_20nan` equivalent, `pendigits_40nan` no call: the single fill already covers 0.97 and 0.95). MI-D's
  mean coverage is at least 0.90 on 8 of 15, below the 10 required. The truth-filled control `CD` covers only 0.574 on
  the three `kc2` variants and about 0.88 on the three `biodeg` ones (slopes 0.28 and 0.84). Where it holds (`vehicle`,
  `credit-g`, `pendigits`), MI-D covers 0.928 to 0.983 at 20 and 40% and 0.771, 0.841, 0.669 at 80%, where means and
  shares stay covered (0.93 to 0.98) and slopes do not (0.600, 0.544, 0.342). Against MICE, MI-D is better on 8 and
  worse on none; the oracle pool is better on 4 and worse on 2.
- **Conclusion:** the residual draws improve on a single fill everywhere it matters but are not proper: at 80% missing
  per-cell noise does not cover relations between columns. The interval itself fails on `kc2` and `biodeg` with no gap,
  so those six variants cannot judge properness. Next, by the ticket: a GPU study with draws from the model at fill
  time, joint across a row's gaps, read with an interval whose control covers; pre-registered on its own. No ADR.
- **Sources:** [imputation-protocol/68](tickets/imputation-protocol/68-multiple-imputation.md); `multiple_imputation.py`.

### E176 · A MIMIC-IV table past TabPFN's context: does the decoder hold against TabPFN v2? (pre-registered 2026-11-12 23:49 GMT-3)

- **Status:** done, supported (read once 2026-11-13 07:22 GMT-3); pre-registered 2026-11-12 23:49 GMT-3 on the user's go ("gosto muito da ideia do 2, faça-o primeiro"; "a
  medusa1 esta com gpu livre, creio que voce pode jogar algumas filas lá"). T57.
- **Hypothesis:** on a clinical table several times TabPFN v2's 10,000-row context, where TRIDENT trains on every row
  and TabPFN on a subsample, the decoder is not worse than TabPFN v2 and is better on at least one of the natural
  table and the transplanted real patterns.
- **Scenarios:** `mimic-wide`, built from the raw MIMIC-IV events: every patient's first ICU stay, 65,366 rows, 23
  measured variables over the first 30 h plus age, gender and admission type (4.2% of measured cells are gaps);
  its 46,501 complete rows as a donor table with `tmatch` and `mcar` variants at 12.6% of cells. `mimic-wide_natural`
  under the masked checkpoint (masked population), the two donor variants under the defaults (readout K, induced
  cells); seeds 42, 7, 13; 9 runs. TabPFN v2 offline on the same folds. All on medusa1's two GPUs.
- **Measures and decision rule:** `impute_score`, decoder − TabPFN on 15 (seed, fold) pairs a variant, fold-pair rule
  with seed agreement, equivalence margin 1% of TabPFN's mean. Primaries: the natural table and `tmatch`. Supported
  if worse on neither and better on at least one; refuted if worse on either; no verdict otherwise. Secondary: `mcar`,
  the decoder against the bar, TabPFN's fit seconds. Read once with all 9 runs and 9 TabPFN files in.
- **Results (read once 2026-11-13 07:22 GMT-3, on medusa1 at 5340d08, 9 runs and 9 TabPFN files in):** decoder − TabPFN
  −0.0991 [−0.1001, −0.0982] on `mimic-wide_natural` (0.6652 against 0.7644) and −0.0577 [−0.0592, −0.0562] on
  `tmatch` (0.9086 against 0.9662), better on both with every seed agreeing; −0.0044 [−0.0056, −0.0032] on `mcar`,
  called better but under the 1% margin. Better than the bar on all three (−0.0234, −0.0266, −0.0132). TabPFN is
  worse than the bar on the natural table and on `tmatch`.
- **Conclusion:** supported: on a clinical table past TabPFN v2's context the decoder is better than it under natural
  gaps and transplanted real patterns. The lead is not shown to come from the row cap: under MCAR, with the same cap,
  the two are level, and TabPFN falls below the bar only on the real patterns. No arm separates size from pattern. No ADR.
- **Sources:** [mimic/14](tickets/mimic/14-wide-table.md); `datasets/build_mimic.py --wide`, `mimic_wide_run.py`,
  `mimic_report.py e176`.

### E177 · TRIDENT on 10,000 rows of `mimic-wide`: does the lead over TabPFN v2 need the other rows? (pre-registered 2026-11-13 08:28 GMT-3)

- **Status:** done, supported (read once 2026-11-13 11:28 GMT-3); pre-registered 2026-11-13 08:28 GMT-3 on the user's go ("2 e 1, vá", 2026-11-13, which also authorised
  the `--train_rows` flag, 9e780d3). T57.
- **Hypothesis:** trained on a fixed sample of 10,000 of each fold's training rows, the decoder is still not worse
  than TabPFN v2 on `mimic-wide`'s natural gaps and transplanted patterns, and better on at least one: E176's lead
  does not need the rows past TabPFN's context.
- **Scenarios:** E176's three cells with `--train_rows 10000`: `mimic-wide_natural` under `M10k` (masked checkpoint,
  masked population), `mimic-wide-donor_tmatch_20nan` and `mimic-wide-donor_mcar_20nan` under `D10k` (defaults,
  readout K, induced cells); seeds 42, 7, 13; 9 runs on medusa1, one queue on GPU 0. Opponents already there: E176's
  nine TabPFN files (not refit) and its nine full-table runs. The naive fills, the baselines and every scored row
  keep the whole fold, so the scores are in E176's units. Disclosed: E176's scores were read; the cap leans against
  TRIDENT (10,000 rows with their gaps against TabPFN's 10,000 observed rows a column); the epochs are the
  full-table ones, so a capped run takes 3.3 to 4.6 times fewer optimizer steps and no matched-steps arm is run.
- **Measures and decision rule:** `impute_score`, capped decoder − TabPFN on 15 (seed, fold) pairs a variant,
  fold-pair rule with seed agreement, equivalence margin 1% of TabPFN's mean (E176's rule). Primaries: the natural
  table and `tmatch`. Supported if worse on neither and better on at least one; refuted if worse on either; no
  verdict otherwise. Secondary: capped decoder − E176's decoder, `mcar`, the bar. Read once with the 9 runs in.
- **Results (read once 2026-11-13 11:28 GMT-3, on medusa1 at 1085c6e, 9 capped runs in, none failed):** capped
  decoder − TabPFN −0.0833 [−0.0843, −0.0823] on `mimic-wide_natural` (0.6811 against 0.7644) and −0.0474
  [−0.0486, −0.0462] on `tmatch` (0.9188 against 0.9662), better on both with every seed agreeing; +0.0087
  [+0.0073, +0.0101] on `mcar`, worse, past the 1% margin. Capped − E176's decoder: +0.0158, +0.0103, +0.0132, worse
  on all three. Against the bar: better on the natural table (−0.0076) and `tmatch` (−0.0164), equivalent on `mcar`.
- **Conclusion:** supported: at 10,000 training rows a fold the decoder keeps 84% and 82% of E176's lead over TabPFN
  v2 on the real gap patterns, so that lead does not need the rows past TabPFN's context. Under MCAR the capped
  decoder falls behind TabPFN, so E176's parity there needed the whole table (rows or optimizer steps, not
  separated). No ADR.
- **Sources:** [mimic/15](tickets/mimic/15-wide-table-capped-rows.md); `mimic_wide_run.py`, `mimic_report.py e177`.

### E178 · The deployable hybrid on `mimic-wide`: safe and still a gain where TabPFN alone is weak? (pre-registered 2026-11-13 08:28 GMT-3)

- **Status:** done 2026-11-14 14:32 GMT-3 (refuted: harmless and unneeded); pre-registered 2026-11-13 08:28 GMT-3 on the user's go ("2 e 1, vá", 2026-11-13). T57.
- **Hypothesis:** on `mimic-wide`, ADR 0031 decision 6's hybrid (`table_tabpfn`: H's fills and TabPFN's blended with
  one numerical weight and one categorical pick per table, chosen on the fold's hidden validation cells) is better
  than H on at least one primary, worse than H on neither, and worse than TabPFN on neither.
- **Scenarios:** H (`--decode_checkpoint loss --decode_calibration none`) on `mimic-wide_natural` (masked
  population), `mimic-wide-donor_tmatch_20nan` and `mimic-wide-donor_mcar_20nan` (induced cells); seeds 42, 7, 13;
  9 runs, then the offline pass a run (TabPFN v2 and missForest refit on the fold). All on medusa1, two queues, one
  a GPU. Disclosed: E176's scores on these variants and seeds were read; with TabPFN that far behind the hybrid may
  choose H nearly everywhere, which E163's rule reads as refuted (harmless and unneeded, scope not extended).
- **Measures and decision rule:** `impute_score` per fold, fold-pair rule with seed agreement, margin 1% of the
  opponent's mean; E163's rule on the primaries (the natural table and `tmatch`): refuted if `table_tabpfn` is
  better than H on neither or worse than H on either; supported if, otherwise, worse than TabPFN on neither; mixed
  otherwise. Secondary: `mcar`, the missForest side, the pick and the cross-fit pick. Read once with the 9 runs and
  their cells in.
- **Amendments:** 2026-11-13 11:33 GMT-3, medusa1's GPU 0 fell off the bus at 11:31; the rest was sent to GPU 1.
  2026-11-13 19:09 GMT-3, GPU 1 could not start CUDA in new processes either: every offline cell failed and a rerun
  trained on the CPU for seven hours before it was killed; paused at 7 of 9 H runs, nothing read. 2026-11-13 20:17 GMT-3, on
  the user's "sim" the two missing H runs (`mimic-wide_natural` and `mcar` at seed 13) and all nine offline cells
  run on gorgona8, a departure from ADR 0035 (the split is not by seed); every pair of the rule stays inside one cell.
- **Results:** read once 2026-11-14 14:30 GMT-3 on gorgona8 with the 9 runs and their cells in. `table_tabpfn` − H:
  +0.0000 equivalent on `mimic-wide_natural` and on `tmatch`; `table_tabpfn` − TabPFN: −0.0990 and −0.0575, better
  on both. Secondary: under `mcar` better than H (−0.0024) and than TabPFN (−0.0062); `table_missforest` equivalent
  to H on all three; the pick took missForest on 1 of 45 folds, the cross-fit pick on 6 of 15 `mcar` folds (worse
  than `table_tabpfn` there, +0.0012).
- **Conclusion:** refuted by "better than H on neither primary", the reading the ticket disclosed beforehand: on
  `mimic-wide` the hybrid chooses H's fill on the real gap patterns, so it is harmless and unneeded, and ADR 0031
  decision 6's scope is not extended to this table. No ADR change.
- **Sources:** [mimic/16](tickets/mimic/16-wide-table-hybrid.md); `mimic_hybrid.py --study e178`.

### E179 · Multiple imputation with draws joint across a row's gaps: do they cover where per-cell draws fail? (pre-registered 2026-11-13 23:23 GMT-3)

- **Status:** done 2026-11-14 08:54 GMT-3 (`MI-R` refuted, `MI-J` mixed, neither proper enough); pre-registered 2026-11-13 23:23 GMT-3 on the user's go ("ok de acordo" to the proposal's four recommendations, 2026-11-13). T56.
- **Hypothesis:** draws that tie a row's gaps together, either residuals drawn jointly (`MI-R`) or the model's own
  draws chained through the row under one dropout mask (`MI-J`), cover whole-table estimands better than E175's
  per-cell residual draws (`MI-D`) at 80% missing, and are worse nowhere.
- **Scenarios:** H retrained on `biodeg`, `kc2`, `vehicle`, `credit-g`, `pendigits` at 20/40/80% MCAR × fresh seeds
  4545/5656/6767 (45 cells, 5 folds each), M = 20 draws read from the run's model at fill time, script-side, no
  `src/` change. Arms on the same test rows: `MI-D`, `MI-S` (softmax samples and dropout-pass fills plus a residual,
  per cell, descriptive), `MI-R`, `MI-J`, `MICE`; `CD` and `SI` for the secondary reading. Estimands: E175's means,
  shares and slopes. All on gorgona8 (one machine, ADR 0035), runs logged to the leader through the tunnel.
  Disclosed: `MI-R`'s correlation pools a row's hidden validation cells over passes (a change from the proposal), and
  at 80% only `pendigits` has enough rows for one, so `MI-R` cannot read supported; `MI-J` is the arm the rule decides.
- **Measures and decision rule:** primary reading, the fold's own complete-data estimate as target and the
  between-draw variance alone, Q̄ ± t(M−1) sqrt((1 + 1/M) B); coverage per fold and u = max(0, 0.95 − coverage);
  fold-pair verdict, SESOI 0.01. For `MI-R` and `MI-J` each against `MI-D`: supported if better on at least 4 of the
  five 80% variants and worse on none of 15; refuted if better on at most 1 of five or worse on at least 3 of 15;
  mixed otherwise. Proper enough: mean coverage at least 0.90 on at least 12 of 15. Secondary: E175's reading (whole
  table, total variance) on `vehicle`, `credit-g`, `pendigits`; the arms against `MICE`. Read once with all 45 in.
- **Results:** read once 2026-11-14 08:50 GMT-3 with all 45 cells in (trainings 01:09 to 08:47 GMT-3 on gorgona8, no
  failure). Primary reading, u against `MI-D`: `MI-R` better on 0 of the five 80% variants, worse on `kc2_80nan` and
  `pendigits_80nan` (the one 80% variant with residual correlations, +0.0559), no difference on the other 13;
  `MI-J` better on `kc2_80nan` and `vehicle_80nan`, worse on `credit-g_80nan`, over the 15 better on 10 and worse on
  1. `MI-S` (no chain) against `MI-D`: also better on 10, worse on 1; `MI-J` against `MI-S`: better on 1, worse on 2.
  Mean coverage at least 0.90: `MI-D` 3, `MI-S` 7, `MI-R` 2, `MI-J` 7, `MICE` 0 of 15; at 80% no arm reaches 0.80 on
  any table, slopes covered 0.19 to 0.69. Both joint arms better than `MICE` on 15 of 15. Secondary, E175's reading
  on three tables: `MI-D` better than the single fill on 8 of 9, worse on none.
- **Conclusion:** `MI-R` refuted, `MI-J` mixed, neither proper enough. Tying a row's gaps together does not make
  the intervals proper at 80% missing: the copula did not help where its correlation could be measured, and the
  chain trades covered means and shares for covered slopes. Drawing from the model (dropout mask and softmax
  samples) is what improves on E175's per-cell residual draws, with or without the chain. No proposal, no ADR.
- **Sources:** [imputation-protocol/69](tickets/imputation-protocol/69-joint-draws.md); `joint_draws.py`;
  [the proposal](proposals/multiple-imputation-joint-draws.md).

### E180 · TRIDENT on 10,000 rows of `mimic-wide` at the full table's optimizer steps: is the capped arm's loss rows or steps? (pre-registered 2026-11-14 19:39 GMT-3)

- **Status:** done 2026-11-19 14:43 GMT-3 (refuted: rows); pre-registered 2026-11-14 19:39 GMT-3 on the user's go ("Sim, pré registre e vá", 2026-11-14). T57.
- **Hypothesis:** part of the loss E177's capped arm showed against the full-table decoder is optimizer steps:
  trained on 10,000 rows for the full table's steps, the decoder is better than the capped arm on both primaries.
- **Scenarios:** E176's three variants (`mimic-wide_natural`, `mimic-wide-donor_tmatch_20nan`,
  `mimic-wide-donor_mcar_20nan`) under three arms: F, the full table (`M`/`D`); C, `--train_rows 10000` at the full
  table's 300 and 450 epochs (`M10k`/`D10k`); S, `--train_rows 10000` with the epochs scaled to the full arm's
  steps at batch 256 (`M10kS`/`D10kS`: 960 and 1440 on the donor table, 1343 and 2014 on the natural one). Seeds
  42, 7, 13; 27 runs, all on gorgona8 in two queues, logging to the leader's store. Disclosed: the go was for the
  S arm, and retraining C and F beside it is my choice, to keep ADR 0035's pairs on one machine while medusa1 has
  no CUDA; E176's and E177's scores were read; S chooses its checkpoint among more epochs; one timing cell at seed
  999, MLflow off, no score read.
- **Amendment (2026-11-15 21:20 GMT-3):** medusa1, the leader, left the network at about 20:12 GMT-3 on 2026-11-15 and
  four cells of seed 7 failed on its MLflow server (two after training their five folds, two at the start). Queues
  stopped at 21:01 with 11 of 27 runs in, nothing read. The four are retrained whole at seed 7 when the leader
  answers (a detached script relaunches the queues); no change to design, seeds or rule. Promoting gorgona8 by
  hand or training with MLflow off is the user's call and was not taken.
- **Amendment (2026-11-18 11:27 GMT-3):** gorgona8's reboot of 2026-11-16 18:37 GMT-3 killed the resume script, so the
  queues were not relaunched when medusa1 returned on 2026-11-17; medusa1 is off again since about 11:22 on 2026-11-18.
  Still 11 of 27, nothing read; the script was restarted unchanged at 11:27 GMT-3.
- **Amendment (2026-11-18 18:47 GMT-3):** relaunched 11:31 GMT-3 on 2026-11-18; three cells of seed 7 finished before
  medusa1 fell again at about 14:31, and the next thirteen failed on its MLflow server. 14 of 27 in, nothing read;
  paused on the user's instruction not to relaunch on medusa1.
- **Amendment (2026-11-18 19:38 GMT-3):** correction, medusa1 did not fall: a stuck leadership tick on gorgona8 (fork-base
  backup check on the hard disk) held the lock and the tunnel stayed closed. On the user's go medusa1's store was backed
  up (34,214 runs, check ok) and gorgona8 took the lead by switchover at 19:34 GMT-3 (epoch 3, no fork); the thirteen
  cells left were relaunched on gorgona8. Nothing read.
- **Measures and decision rule:** `impute_score`, 15 (seed, fold) pairs a variant, fold-pair rule with seed
  agreement, margin 1% of F's mean. C − F is the premise, S − C the steps, S − F the rows. A variant reads "steps"
  (S better than C and not worse than F), "both" (S better than C, worse than F), "rows" (S equivalent to or worse
  than C, worse than F), "no loss to split" or "unclear". Primaries: the natural table and `tmatch`. Supported if
  both read "steps" or "both"; refuted if both read "rows"; mixed otherwise. Secondary, no rule: `mcar`, the share
  of C − F recovered, S's lead over E178's TabPFN means. Read once with the 27 runs in.
- **Results:** read 2026-11-19 14:43 GMT-3 on gorgona8 with the 27 runs in, none failed after the switchover (`mimic_report.py e180`).
  - `mimic-wide_natural`: F 0.6651, C 0.6812, S 0.6836. C − F +0.0161 [+0.0154, +0.0169] worse; S − C +0.0023
    [+0.0013, +0.0034] worse; S − F +0.0185 [+0.0176, +0.0194] worse. Rows.
  - `mimic-wide-donor_tmatch_20nan`: F 0.9080, C 0.9187, S 0.9208. C − F +0.0108 [+0.0100, +0.0116] worse; S − C
    +0.0021 [+0.0011, +0.0031] worse; S − F +0.0128 [+0.0116, +0.0141] worse. Rows.
  - `mimic-wide-donor_mcar_20nan` (secondary): F 0.7176, C 0.7297, S 0.7320; C − F +0.0121, S − C +0.0023, S − F
    +0.0144, all worse. Rows.
  - Share of C − F the steps recover: −15%, −19%, −19%. S − TabPFN v2 on the means: −0.0808, −0.0454, +0.0104.
- **Conclusion:** refuted. Both primaries read "rows": at 10,000 rows the full table's optimizer steps do not bring
  the decoder closer to the full-table one; they cost about +0.002 on every variant, every seed agreeing. E177's loss
  is the rows. Whether the extra cost is from repeating rows or from choosing among more epochs is not separated. The
  thesis sentence's wording is the user's call; no ADR.
- **Sources:** [mimic/17](tickets/mimic/17-wide-table-matched-steps.md); `mimic_wide_steps_run.py`, `mimic_report.py e180`.

### E181 · Does TRIDENT stay competitive when `impute_score` is measured against the class-conditional fill and selected by it? (pre-registered 2026-11-17 14:35 GMT-3)

- **Status:** done 2026-11-18 08:38 GMT-3 (supported); pre-registered 2026-11-17 14:35 GMT-3 on the user's proposal of the same day. T58.
- **Hypothesis:** measured against the mean or mode among the training rows of the row's own class
  (`impute_score_classcond`), with the decode checkpoint chosen by that score, the decoder is still better than the
  naive fill on most variants.
- **Scenarios:** Kc, the default run with `--decode_metric impute_score_classcond`, on E174's 26 MCAR variants at seeds
  101/202/303 (78 runs); K, the default run, on `credit-g` and `electricity` only (21 runs), the two tables where the
  kept epoch can differ. All on medusa1, eight queues. By construction, on a table of one kind of column the two scores
  keep the same epoch and the same order within a fold. Disclosed: the arm, variants, seeds and thresholds are my
  choices; one smoke at seed 999 was seen; TabPFN is not in the study (its files are on gorgona8).
- **Measures and decision rule:** induced population, 15 (seed, fold) values a variant, fold-pair rule with seed
  agreement. Primary: Kc's score − 1 (the class-conditional fill), margin 0.01. Supported if better on 18 or more of
  26 and worse on at most 2; refuted if worse on 6 or more; mixed otherwise. Secondary, no rule: Kc against the bar and
  the best strong-tier baseline on both scales and the calls that differ; Kc − K on the mixed tables; the whole-fold
  fill's score on the new scale. Read once with the 99 runs in.
- **Amendment (2026-11-17 17:05 GMT-3):** medusa1 was restarted at about 15:38 GMT-3 with 3 of 99 runs in; the eight
  queues were relaunched at 17:02 and retrain the other 96 whole. No change to design, seeds or rule; nothing read.
- **Amendment (2026-11-17 20:00 GMT-3):** between 19:23 and 19:25 GMT-3 every training process of the study was
  killed (logs cut mid-epoch with no traceback; the machine did not restart; the cause was not found), then the
  eight queues; 8 of 99 runs were in. Relaunched at 19:57 as twelve queues (eight on GPU 1, four on GPU 0), with
  `--todo` dealing the shortest cells first; the other 91 retrain whole. No change to design, seeds or rule; nothing read.
- **Amendment (2026-11-17 20:50 GMT-3), partial look at the user's request, not the read:** with 20 of 99 cells holding
  fold metrics (18 Kc, 2 K; eight of them were killed at about 20:07 during the final MLflow logging, after writing
  the five folds, and count as in), Kc's fold-mean score on the class scale is below 1 in all 18 Kc cells (0.43 to 0.74).
  Fold means over the seeds in, impute_score / impute_score_classcond, Kc; best weak; best strong; TabPFN v2 (E175's
  cells at the same seeds, same scored cells, rescaled by the fold's constant; none local for `letter`, `electricity`):
  `letter_20nan` (3 seeds) 0.421/0.513; knn10 0.472/0.577; missforest 0.463/0.565.
  `pendigits_20nan` (2) 0.302/0.431; knn10 0.351/0.501; missforest 0.334/0.477; TabPFN 0.307/0.439.
  `vehicle_20nan` (2) 0.416/0.446; lgbm 0.466/0.499; missforest 0.449/0.481; TabPFN 0.420/0.450.
  `kc2_40nan` (3) 0.484/0.524; knn5 0.590/0.640; softimpute 0.550/0.597; TabPFN 0.488/0.529.
  `kc2_80nan` (3) 0.673/0.711; knn5 0.837/0.886; missforest 0.737/0.779; TabPFN 0.721/0.762.
  `kc2_20nan` (3) 0.544/0.586; knn5 0.522/0.557; softimpute 0.538/0.577; TabPFN 0.493/0.528.
  `electricity_20nan` (2) 0.618/0.634; hgb 0.602/0.618; missforest 0.619/0.635.
  No call is made from these, no Kc − K pair is in yet, and design, seeds and rule stand; the read stays the one with
  the 99 runs in. Ten more cells failed between 20:06 and 20:09 (eight killed without a traceback, one on a CUDA
  "device busy" error, one not inspected), cause not found; the two without fold metrics are retrained by a last pass of the queues.
- **Amendment (2026-11-18 00:45 GMT-3):** GPU 0 of medusa1 failed (`nvidia-smi` reports `ERR!`), CUDA then listed
  one device, and the twelve cells started between 23:02 and 23:45 GMT-3 on 2026-11-17 with `CUDA_VISIBLE_DEVICES=1`
  found none and trained on the CPU (`Using device: cpu`). None had finished; they were stopped at 00:36 and their logs
  and partial output moved to `quarantine-cpu/` in the state directory. Every cell holding fold metrics (71 of 99) ran
  on CUDA. `train` now exits when no CUDA device is visible. Relaunched at 00:37 as six queues on the remaining GPU
  (device 0 as CUDA now lists it); the 28 others retrain whole. No change to design, seeds or rule.
- **Results:** Read on 2026-11-18 08:38 GMT-3 with the 99 runs in (`classcond_run.py --tally`), every one trained on CUDA, medusa1.
  
  - **Primary, supported:** Kc is better than the class-conditional fill (score below 1, SESOI 0.01) on 23 of the 26
    variants and worse on 1. Worse: `pendigits_80nan`, 1.1720 on the class scale (+0.1720 [+0.1667, +0.1773]), where
    the fill by the class's mean beats Kc and every in-run baseline (the whole-fold fill scores 1.4192 there). No
    difference: `credit-g_60nan` 0.9921 and `credit-g_80nan` 1.0069. The 23 run from 0.4311 (`pendigits_20nan`) to
    0.9836 (`kr-vs-kp_80nan`).
  - **Against the baselines, class scale:** against the bar (best weak baseline) better on 20, no difference on 5
    (`spambase_20nan`, `electricity_40nan`, `electricity_80nan`, `kr-vs-kp_20nan`, `kc2_20nan`), worse on 1
    (`electricity_20nan`, hgb, +0.0133 [+0.0013, +0.0254]). Against the best strong-tier baseline better on 18, no
    difference on 6 (`credit-g` at the four rates, `electricity_20nan`, `kc2_20nan`), worse on 2 (`biodeg_80nan`
    +0.0206 and `vehicle_80nan` +0.0174, both missForest). No call differs from `impute_score`'s on any variant.
  - **Selection by the new score, Kc − K on the seven mixed variants:** equivalent on all seven on `impute_score`
    (difference 0.0000 on six, +0.0012 [-0.0014, +0.0038] on `credit-g_20nan`); on the class scale equivalent on six,
    and the "better" on `credit-g_60nan` is a difference of -0.0000, the rescaling's rounding. The new score kept the
    epoch the default keeps.
  - **The scale:** the whole-fold mean/mode fill scores 1.0022 (`credit-g_80nan`) to 1.4289 (`pendigits_20nan`) on the
    class scale: the class explains little of the columns except on `pendigits` (about 1.42) and `letter` (1.22).
  - TabPFN v2 was not read on the class scale beyond the partial look of 2026-11-17 (its cells at these seeds are local
    only for `kc2`, `pendigits` and `vehicle`).
- **Conclusion:** supported. TRIDENT stays competitive when the reference is the class-conditional fill: it beats that fill on 23 of 26
  variants, and its standing against the in-run baselines is the one `impute_score` gives, call for call. Selecting the
  decode checkpoint by the new score changes nothing measurable, so it is a second reporting scale, not a better
  selection rule; no default changes. The one loss is informative: at 80% missing on `pendigits` the class's mean is a
  better fill than TRIDENT and than every baseline, so a fill that uses the label is a baseline worth reporting where the
  class explains the columns.
- **Sources:** [imputation-protocol/70](tickets/imputation-protocol/70-class-conditional-score.md); `classcond_run.py`;
  MLflow `experiment = classcond-score-2026-11-17`.

### E182 · Does TRIDENT hold against its baselines on a distributional score that sees the rows (sliced Wasserstein)? (pre-registered 2026-11-18 13:00 GMT-3)

- **Status:** done 2026-11-18 13:36 GMT-3 (mixed); pre-registered 2026-11-18 13:00 GMT-3 on the user's request of the same day. T59.
- **Hypothesis:** on `sw_score`, the sliced Wasserstein distance between the filled rows and the true rows as a ratio
  to the mean/mode fill's, TRIDENT is not behind the best strong-tier baseline on most variants.
- **Scenarios:** E181's 26 MCAR variants × seeds 101/202/303 × 5 folds, induced population; no training, no MLflow.
  TRIDENT's fills from E181's `Kc` fold ledgers; knn5, knn10, hgb, lgbm, missForest, condexp, softimpute and ice
  refitted on each fold and asked for the ledger's cells; the mean/mode fill, the class-conditional fill and the truth
  as references; a control, each column's truths shuffled among its scored cells (`dist_score` 0, rows wrong). 2048
  shared directions a fold. gorgona8 takes `vehicle`, `kr-vs-kp`, `pendigits`; medusa1 the other six tables; 390 jobs.
  Disclosed: the score's construction, the thresholds and the rule are my choices; one smoke (`kc2_20nan`, seed 101)
  was seen for the gate, the control, timings and stability only; TabPFN is not in the study.
- **Measures and decision rule:** gates first: a refit is read only if its `impute_score` is within 0.005 of what
  E181's run logged; a variant is read only if the control's mean `sw_score` is at least 0.10. Fold-pair rule with seed
  agreement, margin 0.01 of the opponent's mean. Primary, over the variants the control passes: TRIDENT − the best
  strong-tier baseline on `sw_score`; supported if worse on at most a quarter, refuted if worse on half or more, mixed
  otherwise, inconclusive if the control passes on fewer than 13. Secondary, no rule: against the bar; both
  comparisons on `dist_score` and `impute_score` from the same refits and the calls that differ; the control's and the
  class-conditional fill's levels. Read once with the 390 files in.
- **Amendment (2026-11-18 13:03 GMT-3):** six jobs of `kr-vs-kp_40nan` stopped because a hidden truth was a category
  the variant never shows observed; the one-hot now also spans the hidden truths' categories, identically for every
  imputer (numbers unchanged where no such category exists). The failed jobs are rerun; no change to design or rule;
  nothing read.
- **Results:** 390 of 390 files (225 medusa1, 165 gorgona8). Gates: truth 0 and mean/mode 1 in every fold; refits
  reproduce E181's `impute_score` to 3e-6 except knn5, knn10 and ice on `kr-vs-kp` (refitted on gorgona8, gaps up to
  0.039), not read there. Control: at least 0.10 on all 26 variants (0.16 to 1.25) with `dist_score` 0.0000. Primary,
  TRIDENT − the best strong-tier baseline on `sw_score`: better 9, no difference 6, worse 11 → mixed. Worse on
  `credit-g` at all four levels (to ice, +0.070 to +0.350), `biodeg_80nan` (+0.181), `pendigits_80nan` (+0.097),
  `kr-vs-kp_40nan`, `_80nan`, `vehicle_80nan`, `spambase_20nan`, `electricity_80nan`; better on `letter_20nan`
  (−0.157), `pendigits` 20 to 60, `biodeg` 20 and 40, `electricity_20nan`, `kc2_80nan`, `vehicle_20nan`. Secondary
  (better / no difference / worse): bar `sw_score` 7/7/12, `dist_score` 7/4/15, `impute_score` 20/5/1; strong
  `sw_score` 9/6/11, `dist_score` 7/6/13, `impute_score` 18/6/2. On 11 variants the shuffled truths score lower than
  TRIDENT. From 40% missing the ledgers hold the calibrated output (ADR 0027).
- **Conclusion:** TRIDENT leads its baselines on point error and does not on the distributional scores: behind the
  best strong baseline on 11 of 26 variants on `sw_score` and 13 on `dist_score`, mostly at 80% missing and on
  `credit-g`. The two distributional scores mostly agree (5 calls differ), so `sw_score` mostly charges what
  `dist_score` charges, fills shrunk to the centre; the rows' structure adds little here. No default changes; E183
  asks whether choosing the checkpoint by `sw_score` recovers it.
- **Sources:** [imputation-protocol/71](tickets/imputation-protocol/71-sliced-wasserstein.md); `sliced_run.py`.

### E183 · Does choosing the decode checkpoint by the sliced Wasserstein score lower it in the output, and at what cost in `impute_score`? (pre-registered 2026-11-18 13:35 GMT-3)

- **Status:** done 2026-11-19 15:14 GMT-3 (supported); pre-registered 2026-11-18 13:35 GMT-3 on the user's go of the same day, before E182 was read. T60.
- **Hypothesis:** choosing the decode checkpoint by `sw_score` on the validation rows lowers the output's `sw_score`.
- **Scenarios:** S, the default run with `--decode_metric sw_score` (new, no default changes), on E181's 26 MCAR
  variants at seeds 101/202/303 (78 runs), medusa1 only; control, E181's `Kc` run of the same variant and seed (the
  default's epoch), no new control arm. The arms pair on the same GPU model: in the smoke (`kc2_20nan`, seed 101) the
  loss criterion's epoch equals E181's in all five folds and only the kept epoch moves. Calibration stays the default
  (ADR 0027), so the deployable output is measured and the calibration can mute the selection. Disclosed: the
  selector (512 fixed directions, the embedder's categories), the variants, seeds and thresholds are my choices; the
  loss is not changed.
- **Measures and decision rule:** both arms' test-fold ledgers scored by E182's offline code; fold-pair rule with seed
  agreement, margin 0.01 of the control's mean. Primary, over the variants E182's control passes: S − K on `sw_score`;
  supported if better on half or more and worse on at most 2, refuted if better on a sixth or fewer, mixed otherwise.
  Secondary, no rule: S − K on `impute_score` and `dist_score`; S and K against E182's best strong-tier baseline on
  `sw_score` and `impute_score`; the kept epoch. Read once with the 78 runs and E182's 390 files in.
- **Amendment (2026-11-18 16:10 GMT-3):** every process of the study was stopped at 14:34:29 GMT-3 with 57 of 78 runs
  in: the user's last SSH session on medusa1 closed, lingering is off, and systemd's user manager exited and stopped
  the tmux scopes the queues ran under. Not relaunched, on the user's order; the 21 runs left cannot move to gorgona8
  as designed (another GPU model, no pairing with E181's runs). No change to design or rule; nothing read.
- **Amendment (2026-11-18 16:15 GMT-3):** relaunched at 16:11 GMT-3 on the user's order, lingering now on: the 21
  runs left as four queues on GPU 0 only. No change to design or rule; nothing read.
- **Amendment (2026-11-18 18:25 GMT-3):** paused on the user's order (another user needs medusa1): `STOP` file at
  17:23 GMT-3, `electricity_40nan` seed 101 killed by hand at 17:36 (its `FAILED` line is that kill), last queue out
  at 18:19. 69 of 78 runs in; 9 left (`electricity_40nan`, `_80nan`, `letter_20nan`). Not relaunched; nothing read.
- **Amendment (2026-11-18 19:53 GMT-3):** on the user's "rode as coisas pendentes do e181 aqu", the 9 runs left move to
  gorgona8 with their `Kc` control retrained there (18 runs, my choice, so pairs stay on one GPU model); K's
  `reference` files for those three variants are re-scored from gorgona8's ledgers and govern the read; baselines stay
  medusa1's; a pairing check is redone here. State copied from medusa1. No change to the rule; nothing read.
- **Results:** read 2026-11-19 15:14 GMT-3 on gorgona8 with the 78 runs in (`sliced_select_run.py --tally`); pairing on the nine
  gorgona8 pairs the same in every check; K's reference files for the three moved variants re-scored from gorgona8's ledgers.
  - **Primary:** the shuffled control passes on all 26 (no flips against ticket 71). S − K on `sw_score`: better on 15,
    worse on 0, equivalent 1, no difference 10. Largest: `credit-g_80nan` −0.2740, `kr-vs-kp_80nan` −0.2255,
    `credit-g_60nan` −0.1461, where the default keeps epochs 14, 19 and 42 and S 281, 262 and 274.
  - **Cost:** S − K on `impute_score` worse on 6 (`credit-g_40/60/80nan` +0.013/+0.013/+0.042, `kr-vs-kp_80nan` +0.029,
    `pendigits_80nan` +0.006, `letter_20nan` +0.002), better on 1 (`biodeg_80nan`). `dist_score` better on 13, worse on 0.
  - **Against the best strong baseline:** `sw_score` S 13 / 6 / 7 against K 10 / 5 / 11; `impute_score` S 17 / 6 / 2
    (1 equivalent) against K 18 / 6 / 2. K's 10 against ticket 71's 9: `electricity_40nan` reads better with gorgona8's `Kc`.
- **Conclusion:** supported. Choosing the decode checkpoint by `sw_score` gives fills with better row distributions on
  15 of 26 variants and worse on none, mostly at 60–80nan where the default stops early; it costs point error on 6,
  most on `credit-g` (+0.04 at 80nan). A reporting option, not a default; no default changes. Offering it, or a loss
  term on the rows' joint distribution, is the user's call.
- **Sources:** [imputation-protocol/72](tickets/imputation-protocol/72-sliced-checkpoint.md); `sliced_select_run.py`;
  MLflow `experiment = sliced-checkpoint-2026-11-18`.

### E184 · A sliced Wasserstein term in the decode loss: do fills trained on the rows' joint distribution score better on it? (pre-registered 2026-11-19 18:18 GMT-3)

- **Status:** done 2026-11-20 13:52 GMT-3 (mixed); pre-registered 2026-11-19 18:18 GMT-3 on the user's "quero fazer o 1 e 2" (2026-11-19). T61.
- **Hypothesis:** adding w × T, a sliced Wasserstein distance between a training batch's filled and true rows, to the
  decode loss lowers the output's `sw_score`.
- **Scenarios:** 18 MCAR variants (`kc2`, `vehicle`, `biodeg`, `credit-g`, `kr-vs-kp`, `spambase_20nan`) × seeds
  101/202/303; core S (`--decode_metric sw_score`) and LS (S + `--decode_sw_weight 0.8`), then K (default) and L (K +
  the term); 216 runs on gorgona8, two queues. w from a rule fixed before a seed-999 smoke (magnitudes and clock
  only). Disclosed: E183 read before the design; variants chosen by cost knowing it; the vehicle fixture fails on this
  CPU on HEAD too (CUDA-recorded), passes on the GPU.
- **Measures and decision rule:** E182's scorer on each arm's test-fold ledgers; fold-pair rule with seed agreement,
  margin 0.01 of the control's mean. Primary LS − S on `sw_score` over variants passing the shuffled control:
  supported if better on half or more and worse on at most 2, refuted if better on a sixth or fewer, mixed otherwise;
  same rule printed for L − K. Secondary: `impute_score`, `dist_score`, kept epochs, against the strong tier. Read once
  per batch. No default change.
- **Results:** core read 2026-11-20 05:36 GMT-3, **mixed**: LS − S on `sw_score` better on 5 of 18 variants, worse on 2
  (`biodeg_20nan`, `credit-g_80nan`); one large gain, `spambase_20nan` 0.713 → 0.485 (LS beats missforest there by
  0.229), the rest 0.02 or smaller. `impute_score` worse on 5 (up to +0.038 on `spambase_20nan`), better on 1.
  Gate and pairing clean (108 runs, 54 pairs).
  Final read 2026-11-20 13:52 GMT-3, second batch L − K on `sw_score` **mixed**: better on 4 (`vehicle_40nan`, `biodeg_40nan`,
  `credit-g_20nan`, `spambase_20nan` −0.197), worse on 2 (`biodeg_20nan`, `kr-vs-kp_80nan` +0.037); `impute_score`
  worse on 6 (up to +0.028), better on none. Against the strong tier on `sw_score`: S 8/6, LS 10/5, K 4/8, L 6/8
  (better/worse). 216 runs, gate and pairing clean.
- **Conclusion:** mixed under both selectors. The term lowers the output's `sw_score` on a few variants, the same ones
  whichever checkpoint rule is used, and by much only on `spambase_20nan` (−0.20 to −0.23); it raises it on
  `biodeg_20nan` in both, and costs `impute_score` on 5–6 variants. The selector (E183) moves the standing against
  the strong tier more than the term. No default change, no ADR; `--decode_sw_weight` stays at 0.
- **Sources:** [imputation-protocol/73](tickets/imputation-protocol/73-sliced-loss-term.md); `sliced_loss_run.py`.


### E185 · Does E184's sliced Wasserstein loss term lower the output's sliced score on the larger tables? (pre-registered 2026-11-20 19:10 GMT-3)

- **Status:** done 2026-11-22 08:48 GMT-3 (mixed); pre-registered 2026-11-20 19:10 GMT-3 on the user's "teste em mais tabelas!" (2026-11-20). T62.
- **Hypothesis:** on the eight larger MCAR variants E184 left out, `--decode_sw_weight 0.8` lowers the output's
  `sw_score`.
- **Scenarios:** `pendigits_20/40/60/80nan`, `electricity_20/40/80nan`, `letter_20nan` × seeds 101/202/303; core S
  and LS, then K and L (E184's arms); 96 runs on gorgona8, four queues. Disclosed: E184 read before the design
  (its one large gain, `spambase_20nan`, motivates it); variants are all of E183's set E184 did not run.
- **Measures and decision rule:** E184's. Primary LS − S on `sw_score` over variants passing the shuffled control:
  supported if better on half or more and worse on at most 1, refuted if better on a sixth or fewer, mixed otherwise;
  same rule printed for L − K. Read once per batch. No default change.
- **Results:** core read 2026-11-21 18:22 GMT-3, **mixed**: LS − S on `sw_score` better on 4 of 8 (all three
  `electricity`, −0.074 at 20nan; `pendigits_80nan`), worse on 2 (`pendigits_20nan` +0.084, `letter_20nan` +0.127,
  the bigger-encoder 20nan variants; `letter_20nan`'s kept epoch falls from 513 to 154). `impute_score` worse on 6,
  better on none. Gate and pairing clean.
  Final read 2026-11-22 08:48 GMT-3, second batch L − K on `sw_score` **mixed**: better on 3 (`pendigits_40nan`, `pendigits_60nan`,
  `electricity_20nan` −0.075), worse on 2 (`pendigits_20nan` +0.087, `letter_20nan` +0.153, with the kept epoch barely
  moving: 544 to 491); `impute_score` worse on 6, better on none. Against the strong tier on `sw_score`: S 5/1, LS 5/2,
  K 6/2, L 4/3 (better/worse). 96 runs, gate and pairing clean.
- **Conclusion:** mixed under both selectors, as in E184. The term lowers `sw_score` by much only on
  `electricity_20nan`, raises it by much on the two bigger-encoder 20nan variants (`pendigits_20nan`, `letter_20nan`,
  the loss present under the default selector too, so the term's and not the checkpoint's), and costs `impute_score`
  on 6 of 8. Larger tables do not make it pay. No default change, no ADR; `--decode_sw_weight` stays at 0.
- **Sources:** [imputation-protocol/74](tickets/imputation-protocol/74-sliced-loss-larger-tables.md); `sliced_loss_large_run.py`.

### E186 · Is the decoder's fill chosen by the sliced Wasserstein score more useful to a downstream classifier than the default, and than leaving the gaps? (pre-registered 2026-11-22 14:38 GMT-3)

- **Status:** done 2026-11-22 14:54 GMT-3 (S by the rule, fragile); pre-registered 2026-11-22 14:38 GMT-3 on the user's request of 2026-11-22 (a three-way classification). T63.
- **Hypothesis:** a question, not a claim: on a table filled by the checkpoint chosen by `sw_score` (S), does a simple
  classifier score higher than on the default fill (K), and does either beat leaving the gaps missing? E146 found no
  difference between selectors when the classifier is fitted on the filled rows, so a null is the expected shape.
- **Scenarios:** no training, no GPU: the fold ledgers of E184 and E185 (26 MCAR variants × seeds 101/202/303 × five
  folds), arms K and S, beside L and LS, the mean/mode fill and the truth. Tables: gaps left missing, or filled per
  arm. Learners, untuned: a random forest of 500 trees (takes gaps as they are; primary) and logistic regression
  (a gap is the mean with an indicator; beside). Disclosed: the user's "H" is read as the decoder's default output,
  not ADR 0024's H; E183 to E185 and E146 were read before the design.
- **Measures and decision rule:** macro-F1 on the test folds, the classifier fitted on each table's own rows outside
  the fold. Primary F1(S) − F1(K), then K and S against missing, each pooled over the variants per (seed, fold)
  replicate (15), plain 95% t interval: above 0 the first, below 0 the second, otherwise no difference. Read once.
  No default change.
- **Correction 2026-11-22 14:56 GMT-3:** the first Results and Conclusion (b0afa6d) read the three-way by missingness level
  ("helps at 20–40nan, not above"); the levels hold different tables and the printout supports a split by table
  instead. Both are reworded below; same read, no new numbers.
- **Results:** read 2026-11-22 14:54 GMT-3, forest on each table's own rows: F1(S) − F1(K) **+0.0035 [+0.0009, +0.0061]**, S by
  the rule, fragile (corrected interval [−0.0024, +0.0095]); the gain is at 60–80nan (+0.0125, +0.0068), none at
  20–40nan; per variant S better on 2 (`credit-g_60nan`, `pendigits_80nan`), K on none. Against the gaps left missing: K +0.0033, S +0.0068, both fragile;
  by table, K's fill is better than missing on 9 variants (`pendigits` 20–60nan up to +0.057, `letter_20nan`,
  `vehicle` 20/40nan, `electricity` 20/40nan, `biodeg_40nan`) and worse on 5 (`kr-vs-kp` 40–80nan, `credit-g`
  60–80nan); S better on 12, worse on 4.
  Levels: missing 0.714, mean/mode 0.703, K 0.717, S 0.721, complete table 0.852. Loss term (L, LS): no difference.
  Fitted on complete rows, S − K is +0.0085 [+0.0067, +0.0103] and holds corrected. 78 files, asserts clean.
- **Conclusion:** the `sw_score` checkpoint does not hurt downstream use and helps by a few thousandths of macro-F1
  (two variants carry it), against 0.135 left to the complete table. Whether filling beats leaving the gaps to a
  forest depends on the table: it helps on the numerical tables and hurts on `kr-vs-kp` and `credit-g` at higher
  missingness, cause not tested (many categorical columns; calibration from 40nan). The loss term adds nothing.
  No default change. One seed set, MCAR only.
- **Sources:** [imputation-protocol/75](tickets/imputation-protocol/75-sliced-utility.md); `sliced_utility.py`.

### E187 · On fresh seeds, is the fill chosen by the sliced Wasserstein score more useful to a downstream classifier than the default, and does the by-table split against leaving the gaps repeat? (pre-registered 2026-11-22 17:27 GMT-3)

- **Status:** done 2026-11-23 19:13 GMT-3 (primary not replicated; by-table split replicated); pre-registered 2026-11-22 17:27 GMT-3 on the user's go of 2026-11-22 ("repita k e s em sementes novas"). T64.
- **Hypothesis:** E186's readings repeat on seeds never used to read `sw_score`: the fill chosen by `sw_score` (S)
  gives a forest a slightly higher macro-F1 than the default's (K), and K's fill is better than the gaps left missing
  on E186's 9 variants (numerical tables) and worse on its 5 (`kr-vs-kp` 40–80nan, `credit-g` 60–80nan).
- **Scenarios:** arms K (default run) and S (`--decode_metric sw_score`) on the 26 MCAR variants of E184/E185 ×
  fresh seeds 1717/8484/9595 × five folds, 156 runs on gorgona8, four queues, about 28 h. Then E186's downstream
  read (tables `missing`, `K`, `S`, beside `naive` and `truth`; random forest primary, logistic regression beside;
  `own` primary, `complete` beside). Three seeds fixed, no extension.
- **Measures and decision rule:** macro-F1 on the test folds, differences pooled over the variants per (seed, fold)
  replicate (15), plain 95% t interval, corrected interval beside. Primary F1(S) − F1(K), forest, `own`: replicated
  if above 0, not replicated if it includes 0, reversed if below. Three-way K and S against missing, same rule.
  By-table split (K − missing per variant, E186's 14 calls): replicated if at least 10 repeat and none takes the
  opposite call, not replicated if fewer than 7 repeat or two or more are opposite, partly otherwise. Secondary
  manipulation check: S − K on `sw_score` by E183's rule (E182's scorer on the ledgers). Read once, after `--gate`
  and `--pairing`; no interim read; no default change.
- **Amendment 2026-11-22 17:47 GMT-3:** the reads' script `sliced_fresh_read.py` committed before any ledger of this study is
  scored; on E186's seeds (already read) it reproduces E186's primary line and calls; `sliced_utility.py` parameterised
  with E186's printout unchanged.
- **Results:** read 2026-11-23 19:13 GMT-3, 156 runs in at 2026-11-23 18:45 GMT-3, gate and pairing clean. Forest on each table's own
  rows: F1(S) − F1(K) **+0.0018 [−0.0013, +0.0049]**, not replicated (E186 +0.0035); per variant S on 2
  (`pendigits_80nan` again, `electricity_80nan`), K on 1 (`kr-vs-kp_80nan`); six seeds pooled, not fresh, +0.0027
  [+0.0007, +0.0046], fragile. K − missing +0.0036 [−0.0005, +0.0077] (not replicated), S − missing +0.0054
  [+0.0010, +0.0098] (replicated, fragile). By-table split **replicated**: 12 of E186's 14 calls repeat, none
  opposite (`electricity_40nan` and `credit-g_60nan` fall to no difference). Levels: missing 0.714, mean/mode 0.705,
  K 0.718, S 0.720, complete table 0.852. Fitted on complete rows S − K is +0.0062 (forest) and +0.0075 (logistic),
  holding corrected. Manipulation check supported: S better on `sw_score` on 16 of 26, worse on none;
  `impute_score` worse on 5, better on 4.
- **Correction 2026-11-23 19:15 GMT-3:** the first Conclusion (90a5dd2) said the change "does not reach" a classifier fitted on the
  filled table; no equivalence margin was pre-registered and the fresh interval contains E186's estimate, so a null
  is not claimed. Reworded below; same read.
- **Conclusion:** E183's selector result replicates on fresh seeds. For a classifier fitted on the filled table
  E186's gain is not confirmed and not shown absent: at most about +0.005 on the fresh seeds, near +0.003 over six.
  Beside, a classifier fitted on complete rows gains +0.006 to +0.008 in both seed sets. Whether filling beats
  leaving the gaps to a forest depends on the table, and that split held (numerical tables gain, `kr-vs-kp`
  40–80nan and `credit-g_80nan` lose; cause not tested). No default change, no ADR. MCAR only.
- **Sources:** [imputation-protocol/76](tickets/imputation-protocol/76-sliced-fresh-seeds.md); `sliced_fresh_run.py`.

### E188 · Is the calibration of the default output why the decoder's fill serves a downstream forest worse than the gaps left missing on `kr-vs-kp` and `credit-g`? (pre-registered 2026-11-23 22:05 GMT-3)

- **Status:** done 2026-11-24 06:20 GMT-3 (two reads, each once); pre-registered 2026-11-23 22:05 GMT-3 on the user's go of 2026-11-23 ("vamos na sua sugestão"). T65.
- **Hypothesis:** the calibration of the default output (ADR 0027, applied from 40nan up) is why K's fill serves a
  forest worse than the gaps left missing on `kr-vs-kp` 40–80nan and `credit-g` 60–80nan (E186, E187). Stated before
  the first cell: I expect no effect on `kr-vs-kp` and a small one of either sign on `credit-g`, since the mean/mode
  fill, which the calibration never touches, loses there too.
- **Scenarios:** the default run with `--score_remask` (arm KR) on fresh seeds 2718/6464/7272 × five folds on
  gorgona8: the core (`credit-g` and `kr-vs-kp` at 40/60/80nan, 18 runs, about 1.5 h), then a second batch (the
  other 11 variants at 40nan and above, 33 runs, about 6.5 h). One run gives both fills: K = the ledger's calibrated
  rows, N = the same model's uncalibrated rows, so no retraining noise enters (same-seed retrainings differ by 0.01
  to 0.03 in `impute_score`, the calibration moves it by under 0.01). Beside, not fresh: E76's runs of the core
  variants (seeds 101/202/303), which hold both outputs.
- **Measures and decision rule:** E186's downstream read (macro-F1 on the test folds; forest primary, logistic
  regression beside; `own` primary, `complete` beside), differences pooled over the variants per (seed, fold)
  replicate (15), plain 95% t interval, corrected interval beside. Primary on the core: with the loss F1(missing) −
  F1(K) above 0 (else no read), the change F1(N) − F1(K) is read as "calibration helps, not a cause" (below 0), "a
  cause" (above 0 and reaching half the loss; explains the loss if F1(N) − F1(missing) is not below 0), "a minor
  cause" (above 0, under half the loss), "not shown, ruled out as the main cause" (includes 0, upper end under half
  the loss) or "inconclusive". Secondary: the same per table and per variant; the share of gap cells the calibration
  changes; the second batch's N − K. Two reads, each once (`--tally core`, `--tally rest`), after the gate; no
  default change.
- **Results:** core read 2026-11-23 23:47 GMT-3 (first of two; 18 runs, none failed; gate 36 runs, 0 failed). Core pooled, fresh
  seeds: loss F1(missing) − F1(K) +0.0229 (lower end +0.0150); change F1(N) − F1(K) −0.0003 [−0.0047, +0.0041]
  (corrected [−0.0104, +0.0099]), upper end 18% of the loss: **not shown, ruled out as the main cause**, also under
  the corrected interval. `kr-vs-kp` pooled the same (+0.0006 [−0.0031, +0.0044], loss +0.0242). `credit-g` pooled:
  ruled out by the plain rule (−0.0011 [−0.0092, +0.0069], loss +0.0216), no robust read (the loss is not above 0
  under the corrected interval). Per variant the change differs from 0 on none of six. E76's runs, not fresh: the
  same verdict on the core (−0.0046 [−0.0100, +0.0008], loss +0.0310); their "calibration helps" on `kr-vs-kp`
  (fragile) is not repeated on fresh seeds. The calibration changes 1.4 to 4.8% of categorical gap cells and moves
  `credit-g`'s numbers by 0.05 to 0.10 z. Beside, no rule: fitted on the complete rows the uncalibrated fill scores
  higher on both seed sets (forest +0.0064 and +0.0041, corrected intervals include 0). Second read 2026-11-24
  06:16 GMT-3 (33 runs, none failed; gate 0 failed; no cause rule, no margin): F1(N) − F1(K) over the other 11
  variants **no difference, +0.0006 [−0.0015, +0.0027]** (corrected [−0.0042, +0.0054]); per variant N 1
  (`kc2_80nan`, not under the corrected interval), no difference 10, K 0. There the calibration moves 54 to 100% of
  the numbers (0.013 to 0.122 z) and K's `impute_score` is lower on all 11 (by at most 0.025). K against the gaps
  left missing +0.0151 [+0.0105, +0.0197], K on 6 of 11, missing on 0. Fitted on the complete rows the forest shows
  no difference on these variants (+0.0007 [−0.0014, +0.0028]); logistic regression +0.0035, fragile.
- **Conclusion:** the calibration of the default output (ADR 0027) is not the main cause of the downstream loss on
  `kr-vs-kp` and on the core pooled; `credit-g` alone gives no robust read. On the other 11 variants, where the
  fill does not lose to the gaps, undoing it reads no difference, +0.0006 [−0.0015, +0.0027], corrected [−0.0042,
  +0.0054] (no margin was pre-registered there, so the interval is a bound, not an equivalence verdict; wording
  corrected 2026-11-24 06:23 GMT-3, the first version said "within ±0.005"). The core's observation under the
  `complete` protocol does not repeat for the forest on those variants. The cause of the loss is not tested here
  (E189 tested gap flags). MCAR, one forest, three seeds. No default and no ADR change.
- **Sources:** [imputation-protocol/77](tickets/imputation-protocol/77-uncalibrated-utility.md); `uncalibrated_utility_run.py`, `uncalibrated_utility_read.py`.

### E189 · Does a forest lose on the decoder's fill to the gaps left missing because it cannot tell a filled cell from an observed one? (pre-registered 2026-11-24 02:03 GMT-3)

- **Status:** done 2026-11-24 02:38 GMT-3; pre-registered 2026-11-24 02:03 GMT-3 on the user's go of 2026-11-24 ("dou o ok"). T66. CPU only.
- **Hypothesis:** on `kr-vs-kp` 40–80nan and `credit-g` 60–80nan the forest fitted on K's fill scores below the one
  fitted on the table with gaps (E186, E187, E188) because it takes filled values for observed ones; given one flag
  column per feature ("this cell was a gap") it recovers the loss. Not a claim that the gap pattern predicts the
  label (the variants are MCAR). Stated before the first cell: I expect the control to pass, K with flags to recover
  part of the loss on `kr-vs-kp`, and K with flags to be about level with mean/mode with flags; unsure of the second.
- **Scenarios:** no training. K's fill from the ledgers of E184/E185 (seeds 101/202/303), E187 (1717/8484/9595) and
  E188's core runs (2718/6464/7272). Seven tables a cell: `missing`, `naive`, `K`, `truth`, and `naive+ind`, `K+ind`,
  `truth+ind` (the fill plus a 0/1 flag per feature). The core, `credit-g` and `kr-vs-kp` at 40/60/80nan on the nine
  seeds (54 cells); the 26 MCAR variants on E187's seeds (78 cells, 18 shared). E186's forest on each table's own
  rows; logistic regression beside.
- **Measures and decision rule:** macro-F1 on the test folds, differences pooled over the variants per (seed, fold)
  replicate (45 on the core), plain 95% t interval for the verdict, corrected and nine-seed-means intervals beside.
  With the loss L = F1(missing) − F1(K) above 0 and the control passed (lower end of F1(naive+ind) − F1(missing)
  above −L/2; else no read), the change F1(K+ind) − F1(K) is read as "flags make K's fill worse" (below 0), "a minor
  part" (above 0, under L/2), "accounts for the loss" or "for part of it" (above 0 and reaching L/2, by whether
  F1(K+ind) − F1(missing) is still below 0), "not shown, ruled out as the main cause" (includes 0, upper end under
  L/2) or "inconclusive". Beside: F1(K+ind) − F1(naive+ind), F1(truth+ind) − F1(truth). Secondary: per table, per
  variant, per seed set; per-variant calls on the 26 variants. A gate on the code: the inherited fills must
  reproduce the stored F1 within 1e-12. One read, `--tally`, refusing a partial set; no default change.
- **Results:** one read, 2026-11-24 02:38 GMT-3 (114 cells, none failed; the inherited fills reproduce the stored F1 exactly).
  Primary, the core pooled: **no read**, the control fails (mean/mode with flags −0.0190 [−0.0218, −0.0163]
  against the gaps, margin −0.0131; loss +0.0263); the pooled change +0.0016 averages two opposite tables.
  `kr-vs-kp` pooled, holding corrected: control passes (−0.0031), F1(K+ind) − F1(K) **+0.0281 [+0.0252, +0.0309]**,
  104% of the loss +0.0269; K with flags against the gaps +0.0012 [−0.0017, +0.0041]: **flags account for the
  loss**, and mean/mode with flags is level with the gaps too. `credit-g`: no read; flags cost the forest −0.0424
  on the complete table, as much as the loss (+0.0257). Truth with flags is below truth everywhere (core −0.0311,
  26 variants −0.0118). The 26 variants, F1(K+ind) − F1(K): better 5, no difference 11, worse 10 (three and one
  holding corrected), pooled +0.0006. Logistic regression's mean/mode with flags equals its `missing` table
  (−0.0005), as constructed.
- **Conclusion:** no read on the core as pooled. On `kr-vs-kp`, under MCAR and with this forest, a fill without
  flags loses to the gaps left missing and the same fill with flags does not, for the decoder's values and for the
  mode alike. On `credit-g` the design cannot test the hypothesis (the flag columns cost as much as the loss); the
  cause there is open. Flags are not a recipe across tables. No default and no ADR change. T66 closed.
- **Sources:** [imputation-protocol/78](tickets/imputation-protocol/78-indicator-utility.md); `indicator_utility.py`.

### E190 · Where does the imputation default stand on a wide table (`gas-drift`, 128 columns, 13,895 rows) against the baselines the runs score? (pre-registered 2026-11-25 13:35 GMT-3)

- **Status:** done 2026-11-26 16:37 GMT-3 (supported); pre-registered 2026-11-25 13:35 GMT-3 on the user's go of 2026-11-25 ("vamos no 1"). T67.
  Ticket [imputation-protocol/79](tickets/imputation-protocol/79-wide-table-standing.md).
- **Hypothesis:** on `gas-drift`, the development table of the two wide tables a reviewer asked for, the default
  decoder's fills are better than the bar's best baseline at every level of gaps.
- **Scenarios:** arm `K` (the imputation defaults, no other flag) on `gas-drift_20nan`, `_40nan`, `_60nan` and
  `_80nan` (MCAR), seeds 42/7/13, five folds: 12 runs, tag `experiment = wide-table-standing-2026-11-25`. Three
  queues on gorgona8, one seed each. TabPFN v2 is not in the study (the table is over its row limit).
- **Measures and decision rule:** induced cells, the default's output (`KC`). Per variant, `impute_score` minus the
  bar's best baseline's on the same cells, 15 fold pairs, by `report_common.verdict` (plain 95% t interval excluding
  zero with every seed agreeing in sign; equivalence margin 1% of the opponent's mean). Supported with "better" on
  all four variants, refuted with "better" on none, mixed otherwise. Beside it, by the same rule and without a
  study-level call, the decoder against the strong tier the runs log (missForest, ICE, conditional expectation,
  SoftImpute). Prior looks, all on seed 3131 at 40nan and disclosed in the ticket: one cell on the uncleaned table
  (after which 15 extreme rows were dropped by a declared rule) and one on the cleaned table (decoder 0.159, kNN-5
  0.203, missForest 0.169). Read once, with all 12 runs done. No default change and no ADR either way.
- **Amendment 2026-11-25 13:37 GMT-3:** the report script `wide_table_report.py` was committed after the launch (13:36 GMT-3)
  with no cell finished, tested only on the seed-3131 verification cell; design and rule unchanged.
- **Amendment 2026-11-25 14:28 GMT-3:** three cells do not fit the 24 GB card: `gas-drift_20nan` seed 7 failed with CUDA out of
  memory at 14:26 GMT-3 (first fold). Queue 2 was stopped; seed 7's four cells run from the start once one of the
  other two queues ends, at most two cells at a time. No cell finished, nothing read; design and rule unchanged.
- **Amendment 2026-11-25 15:47 GMT-3:** two cells fit (peak 22,097 MiB of 24,564 with both in their third fold). Seed 7's
  four cells will run as two queues instead of one, each starting when one of the other queues ends (20nan and 60nan
  after seed 42's, 40nan and 80nan after seed 13's), still at most two cells at a time. No cell finished, nothing
  read; design and rule unchanged.
- **Amendment 2026-11-26 16:34 GMT-3:** with the 12 runs done, the report stopped before printing anything: it asked for the
  calibrated readout on every variant, and the default does not calibrate at 20nan (ADR 0027). Fixed to read the run's
  headline `impute/induced/impute_score` on every variant, as registered; no score read before the fix.
- **Results:** read once 2026-11-26 16:35 GMT-3, 12 `FINISHED` runs (2 `FAILED` beside: the memory failure and the cell
  interrupted with it). Decoder − bar's best, induced `impute_score`, 15 fold pairs: 20nan **−0.0242 [−0.0313,
  −0.0170]** (0.1403 against 0.1645), 40nan **−0.0501 [−0.0595, −0.0407]** (0.1593 against 0.2094), 60nan **−0.0808
  [−0.0884, −0.0732]** (0.1643 against 0.2451), 80nan **−0.1890 [−0.1936, −0.1843]** (0.2461 against 0.4351); better
  on 4 of 4, every seed agreeing. Beside, against the logged strong tier: 20nan −0.0073 [−0.0155, +0.0010], no
  difference called and not equivalent; 40nan −0.0106 [−0.0198, −0.0013], better but thin and the level of the prior
  look; 60nan −0.0358 and 80nan −0.1519, better. Descriptive: by `mae_num_z` missForest is ahead of the decoder at
  20 to 60nan (0.0337 against 0.0492, 0.0409 against 0.0581, 0.0664 against 0.0713), the decoder ahead at 80nan
  (0.1104 against 0.1995). Mean fill's `rmse_num_z` 0.944 to 1.031 per fold. The 20nan readout is the uncalibrated
  output (ADR 0027 calibrates from 40nan). Wall time 3.48 to 5.22 h per cell, two at a time.
- **Conclusion:** supported: on `gas-drift` the default is better than the bar's best baseline at every level, by
  more as the gaps grow. Against the strong tier the runs log it is level at 20nan and ahead from 40nan up on the
  squared-error score, while missForest has the lower absolute error up to 60nan. TabPFN v2 is not in the study.
  One table, MCAR, one seed set, row rule chosen after a prior look: a first reading of the development table, not a
  claim about wide tables, which needs `nomao` under its own pre-registration. No default change, no ADR.
- **Sources:** [imputation-protocol/79](tickets/imputation-protocol/79-wide-table-standing.md); `wide_table_run.py`,
  `wide_table_report.py`.

### E191 · Does the imputation default's standing on a wide table repeat on `nomao` (118 columns, 34,465 rows), the confirmation table? (pre-registered 2026-11-27 00:25 GMT-3)

- **Status:** done 2026-11-29 00:57 GMT-3 (supported by the registered rule; the 60 and 80nan readings are degenerate); pre-registered 2026-11-27 00:25 GMT-3 on the user's go of 2026-11-26 ("vamos no 1"). T68.
  Ticket [imputation-protocol/80](tickets/imputation-protocol/80-wide-table-nomao.md).
- **Hypothesis:** E190's reading repeats on the second wide table: on `nomao` (89 numerical and 29 categorical
  features) the default decoder's fills are better than the bar's best baseline at every level of gaps.
- **Scenarios:** the default (arm K, no other flag) on `nomao_20nan`, `_40nan`, `_60nan`, `_80nan` (MCAR), seeds
  42/7/13, five folds: 12 runs, about 55 h. gorgona8 one cell at a time (a cell reaches 20 GB of its card), seed by
  seed; medusa1 one cell at a time on its GPU 1 until 2026-11-27 10:00 GMT-3 on the user's instruction, seed 13 from
  20nan upward, finished cells copied to gorgona8's state.
- **Measures and decision rule:** E190's. Per variant, the default output's induced `impute_score` minus the bar's
  best baseline's on the same cells, 15 fold pairs, by `report_common.verdict` with a 1% equivalence margin;
  supported with "better" on all four variants, refuted with "better" on none, mixed otherwise. Secondary, same
  rule, no study-level call: the decoder's `mae_num_z` minus missForest's (on `gas-drift` missForest was ahead at
  20 to 60nan, untested; the same pattern is expected). Beside, the decoder against the logged strong tier. Prior
  look disclosed in the ticket: one cell at 40nan on seed 3131 (decoder 0.155, best baseline 0.241). TabPFN v2 not
  in the study. Read once, with all 12 runs done. No default change and no ADR either way.
- **Results:** read once 2026-11-29 00:51 GMT-3, 12 `FINISHED` runs (10 on gorgona8, 2 on medusa1), none failed.
  Decoder − bar's best, induced `impute_score`, 15 fold pairs: 20nan **−0.0708 [−0.1001, −0.0415]** (0.1182 against
  0.1890), 40nan **−0.0903 [−0.1184, −0.0622]** (0.1576 against 0.2479), 60nan **−0.0061 [−0.0109, −0.0013]** (0.7339
  against 0.7400), 80nan **−0.0076 [−0.015112, −0.000029]** (0.7796 against 0.7871); "better" on 4 of 4, every seed
  agreeing, every fold below zero. At 60 and 80nan every imputer's mean `rmse_num_z` is the same to three figures
  (41.40 to 41.46; 51.38 to 51.42). Post hoc cause: `V81` to `V86` are 0.0 in the same 8 rows and 1.0 or 0.999758
  elsewhere; the run scales a column on the variant's observed cells, every zero of `V85` is hidden at 60nan (of
  `V82` and `V86` at 80nan), the scale falls to 4.7e-05 and a hidden zero sits 21,000 standard deviations out for
  every method, in 14 of 15 folds. There the difference (−0.0039 and −0.0041) is the categorical columns': split by
  script, the numerical part is +0.00005 and +0.0001, the categorical part −0.0039 and −0.0042 (`acc_cat` 0.9845
  against 0.9804 at 60nan, 0.9472 against 0.9429 at 80nan); the one clean fold reads −0.0372 and −0.0566. At 20 and 40nan
  the folds without a scored cell beyond 20 standard deviations read −0.0231 and −0.0329, the others −0.1026 and
  −0.1190. Secondary, decoder's `mae_num_z` minus missForest's: 20nan +0.0055 [+0.0047, +0.0063] (worse), 40nan
  −0.0193, 60nan −0.0542, 80nan −0.0960 (better); the expectation held at 20nan only. Beside, against the logged
  strong tier: better at every level (−0.0428, −0.1202, −0.0389, −0.0750). Wall time 4.12 to 4.96 h per cell on
  gorgona8, 3.74 and 3.60 h on medusa1.
- **Conclusion:** supported by the rule: the sign of E190 repeats on `nomao` at every level. It is not a clean
  repeat. The 20 and 40nan leads are large but lean on eight rows; at 60 and 80nan the squared-error half of the
  score carries no information, the calls rest on the categorical columns and one fold, and the 80nan interval
  ends at −0.000029. E190's growth with the gaps did not repeat as scored. By absolute error missForest is ahead
  only at 20nan. Nothing was fixed on the confirmation table; a rule for `nomao`'s near-constant columns is the
  user's decision and a new study. TabPFN v2 not in it; MCAR, one seed set. No default change, no ADR.
- **Sources:** [imputation-protocol/80](tickets/imputation-protocol/80-wide-table-nomao.md); `wide_table_run.py`,
  `wide_table_report.py`.

### E192 · Does the downstream standing of the default's fill against the gaps left missing change when the gaps depend on other columns (MAR) instead of falling uniformly? (pre-registered 2026-11-29 12:28 GMT-3)

- **Status:** done 2026-11-29 20:58 GMT-3, read once 2026-11-29 20:55 GMT-3; pre-registered 2026-11-29 12:28 GMT-3 on the user's go of 2026-11-29 ("vamos no 1"). T69.
  Ticket [imputation-protocol/81](tickets/imputation-protocol/81-off-mcar-utility.md).
- **Hypothesis:** none directional. E186 to E189 read the fill against the gaps left missing on MCAR variants only;
  the question is whether that standing differs under MAR from the matched uniform control, table by table.
  Expectation stated before the first cell: no "changes" call; `pendigits` equivalent, `credit-g` not settled.
- **Scenarios:** the default (arm K) on `<table>_marf_<level>nan` and its control `<table>_marfctl_<level>nan` for
  `credit-g`, `kr-vs-kp` and `pendigits` at 20, 40 and 60nan, seeds 3141/5926/8979, five folds: 54 runs, 8 to 9 h,
  four queues on gorgona8. One deviation from the checkout's default: each `pendigits` control trains with its
  `marf` sibling's promoted configuration (ADR 0018 and ADR 0037), so a pair differs in the gap pattern only.
- **Measures and decision rule:** E189's downstream read (a forest fitted on each table's own rows, macro-F1 on the
  test fold). Primary per table: [F1(K) − F1(missing)] under MAR minus the same under the control, pooled over the
  three levels per (seed, fold), 15 replicates on the same test rows, by `report_common.verdict` with a margin of
  0.01: "MAR lowers" or "raises" the fill's standing (plain 95% t interval excluding zero, every seed agreeing;
  fragile if the corrected interval includes zero), "equivalent", or "not settled". No study-level verdict:
  `credit-g` cannot reach equivalence by construction (expected half-width 0.015 to 0.022). Beside: each side's own
  contrast, E189's flag contrasts and rule per mechanism, logistic regression, and the imputation side against the
  bar. One gap draw per variant; the control is not E186's MCAR. Read once with all 54 cells computed. No default
  change and no ADR either way.
- **Results:** read once 2026-11-29 20:55 GMT-3, 54 `FINISHED` runs, none failed, gate 0 failures, every pair on the
  same test folds. D, forest: `credit-g` **+0.0050 [−0.0142, +0.0243]** (corrected [−0.0391, +0.0492]; by seed
  −0.0176, +0.0269, +0.0057), not settled; `kr-vs-kp` **−0.0068 [−0.0126, −0.0010]** (corrected [−0.0202, +0.0066];
  by seed −0.0067, −0.0057, −0.0080), MAR lowers the fill's standing, fragile; `pendigits` **+0.0008 [−0.0005,
  +0.0021]** (corrected [−0.0022, +0.0038]), equivalent within 0.01. F1(K) − F1(missing) under MAR and under the
  control: `credit-g` +0.0153 and +0.0103, `kr-vs-kp` −0.0262 and −0.0194, `pendigits` +0.0088 and +0.0080. On
  `kr-vs-kp` the printed levels, MAR against control: gaps left missing 0.8414 against 0.8312, mean/mode 0.8214
  against 0.8105, K 0.8153 against 0.8118, truth 0.9920 on both; no single level settles (−0.0080, −0.0021,
  −0.0103). Beside: logistic regression reads −0.0069 [−0.0094, −0.0043] on `pendigits` (corrected [−0.0128,
  −0.0010]; the plain interval inside the margin; its "missing" is the mean fill with flags there) and −0.0065 (fragile) on
  `kr-vs-kp`; what the flags add to the fill does not differ between MAR and control on `kr-vs-kp` and `pendigits`
  (equivalent); the imputation side is better than the bar's best baseline on 18 of 18 variants.
- **Conclusion:** three per-table calls and no study verdict. On `pendigits` the fill's lead over the gaps left
  missing is the same under MAR as under the control. On `kr-vs-kp` the fill's loss to the gaps is larger under
  MAR by 0.007, a difference below the margin, fragile under the corrected interval, settled at no single level,
  and made of the table with gaps (and mean/mode) scoring higher under MAR while the fill rises less; with one
  gap draw per variant it is a statement about these three draw pairs, not about MAR. `credit-g` gives no
  evidence either way. The expectation of no "changes" call failed on `kr-vs-kp`. Deviation: the gate ran at the
  end, not at the first pinned `pendigits` control (0 failures). No default change, no ADR.
- **Note of 2026-11-30 12:52 GMT-3:** E192's draw was rerun on E193's seeds as E194: D = −0.0043 [−0.0089, +0.0004], equivalent within 0.01, so the draw and the seeds stay unseparated; beside and without a call, the draw minus E193's three draws on the same seeds and folds reads −0.0114 [−0.0163, −0.0065], the corrected interval ending at zero.
- **Sources:** [imputation-protocol/81](tickets/imputation-protocol/81-off-mcar-utility.md);
  `off_mcar_utility_run.py`, `off_mcar_utility.py`.
- **Note of 2026-11-30 05:55 GMT-3:** the `kr-vs-kp` call did not repeat: on three new gap draws and fresh seeds E193 reads
  +0.0071 [+0.0035, +0.0108] on the same contrast, the opposite sign, also fragile.
- **Note of 2026-12-01 08:26 GMT-3:** the contrast E194 printed beside its read (draw 1 minus draws 2 to 4) was tested by rule on fresh seeds as E196 ([ticket 85](tickets/imputation-protocol/85-off-mcar-contrast.md)): −0.0097 [−0.0183, −0.0011], corrected [−0.0295, +0.0101], one seed of three positive: not settled. On those seeds draw 1's own D reads −0.0051 [−0.0138, +0.0035] (not settled), draws 2 to 4 together +0.0045 [+0.0016, +0.0075] ("MAR raises", fragile) and the four draws together +0.0021 [−0.0013, +0.0055] (equivalent within 0.01).

### E193 · Does E192's call on `kr-vs-kp` (MAR lowers the downstream standing of the default's fill against the gaps left missing) hold on new gap draws? (pre-registered 2026-11-30 00:16 GMT-3)

- **Status:** done 2026-11-30 05:55 GMT-3, read once 2026-11-30 05:52 GMT-3; pre-registered 2026-11-30 00:16 GMT-3 on the user's go of 2026-11-30 ("sim, lance"). T70.
  Ticket [imputation-protocol/82](tickets/imputation-protocol/82-off-mcar-draws.md).
- **Hypothesis:** E192's call on `kr-vs-kp` (D = −0.0068 [−0.0126, −0.0010], one gap draw per variant) repeats on
  new draws. Expectation stated before the first cell: D negative and smaller in size than E192's; no prediction
  between "confirmed" and "equivalent".
- **Scenarios:** the default (arm K) on three new draws (generator seeds 4061 to 4063: new driver columns, new gap
  positions, new control) of `kr-vs-kp`'s MAR variants and matched controls at 20, 40 and 60nan, seeds
  1618/3398/8749, five folds: 54 runs, about 5 h, four queues on gorgona8. Every cell trains with the
  configuration E192 used at its level.
- **Measures and decision rule:** E192's downstream read. Primary: D = [F1(K) − F1(missing)] under MAR minus the
  same under the control, pooled over the nine pairs (draw and level) per (seed, fold), 15 replicates, by
  `report_common.verdict` with a margin of 0.01 on the plain 95% t interval: "confirmed on these draws" (interval
  below zero, every seed and every draw's mean below zero; fragile if the corrected interval includes zero),
  "lowers on the pool, but not every draw's mean is below zero", "contradicted", "equivalent" or "not settled".
  Expected half-width about 0.0034. Secondary: the same for F1(K) − F1(naive). The draws are fixed, so a
  confirmation is about these three draws; E192's draw is not pooled in. Read once with all 54 cells computed. No
  default change and no ADR either way.
- **Results:** read once 2026-11-30 05:52 GMT-3, 54 `FINISHED` runs, none failed, both gates 0 failures, every pair on
  the same test folds. D pooled over the nine pairs: **+0.0071 [+0.0035, +0.0108]** (corrected [−0.0013, +0.0156]; by
  seed +0.0065, +0.0079, +0.0070): MAR raises the fill's standing, fragile, so "contradicted". By draw: +0.0151
  [+0.0073, +0.0229] (raises, fragile), +0.0043 [−0.0032, +0.0118] (not settled), +0.0020 [−0.0025, +0.0065]
  (equivalent). F1(K) − F1(missing) is −0.0155 under MAR and −0.0226 under the control. Secondary, F1(K) − F1(naive)
  under MAR minus the control: +0.0034 [−0.0002, +0.0070], equivalent. Levels with the gaps left missing under MAR:
  0.8272, 0.8232 and 0.9107 on draws 2, 3 and 4 (a draw also changes which 11 columns are fully observed). Beside:
  logistic regression +0.0005 [−0.0030, +0.0041], equivalent; E189's rule reads "accounts for the loss" for the
  flags on both sides (fragile under MAR); the imputation side is better than the bar's best baseline on 13 of 18
  variants, the five uncalled all at 20nan.
- **Conclusion:** E192's call on `kr-vs-kp` did not repeat: on three new draws and fresh seeds the difference has the
  opposite sign, about the same size, below the margin, fragile, and carried by one draw. Both expectations
  failed. This is not a null (no margin registered for one) and not a cause: E192's draw ran on other seeds, so
  draw and seeds are not separated. What repeats, pooled over the three draws, is that the fill loses to the gaps left
  missing on `kr-vs-kp` under MAR and under the control alike, and that the flag columns account for that loss
  (under MAR by the plain intervals only: "no read" by the corrected ones). No default
  change, no ADR.
- **Note of 2026-11-30 12:52 GMT-3:** E192's draw was rerun on E193's seeds as E194: D = −0.0043 [−0.0089, +0.0004], equivalent within 0.01, so the draw and the seeds stay unseparated; beside and without a call, the draw minus E193's three draws on the same seeds and folds reads −0.0114 [−0.0163, −0.0065], the corrected interval ending at zero.
- **Sources:** [imputation-protocol/82](tickets/imputation-protocol/82-off-mcar-draws.md);
  `datasets/generate_mar_draws.py`, `off_mcar_draws_run.py`, `off_mcar_draws.py`.
- **Note of 2026-12-01 08:26 GMT-3:** the contrast E194 printed beside its read (draw 1 minus draws 2 to 4) was tested by rule on fresh seeds as E196 ([ticket 85](tickets/imputation-protocol/85-off-mcar-contrast.md)): −0.0097 [−0.0183, −0.0011], corrected [−0.0295, +0.0101], one seed of three positive: not settled. On those seeds draw 1's own D reads −0.0051 [−0.0138, +0.0035] (not settled), draws 2 to 4 together +0.0045 [+0.0016, +0.0075] ("MAR raises", fragile) and the four draws together +0.0021 [−0.0013, +0.0055] (equivalent within 0.01).

### E194 · Does E192's call on `kr-vs-kp` (MAR lowers the downstream standing of the default's fill against the gaps left missing) repeat on its own gap draw under E193's seeds? (pre-registered 2026-11-30 10:43 GMT-3)

- **Status:** done 2026-11-30 12:52 GMT-3, read once 2026-11-30 12:49 GMT-3; pre-registered 2026-11-30 10:43 GMT-3 on the user's go of 2026-11-30 ("vamos no 1"). T71.
  Ticket [imputation-protocol/83](tickets/imputation-protocol/83-off-mcar-reseed.md).
- **Hypothesis:** E192's sign on `kr-vs-kp` (D = −0.0068 [−0.0126, −0.0010] on seeds 3141/5926/8979) belongs to
  its gap draw, so it repeats on that draw under E193's seeds, on which three other draws read +0.0071.
  Expectation stated before the first cell: D negative and smaller in size than E192's; no prediction on whether
  the rule calls it; the paired difference from E193's draws negative.
- **Scenarios:** the default (arm K) on E192's six `kr-vs-kp` variants (MAR and matched control at 20, 40 and
  60nan, the same files), seeds 1618/3398/8749, five folds: 18 runs, about 2 h, four queues on gorgona8. Every
  cell trains with E192's configuration.
- **Measures and decision rule:** E192's downstream read and per-table call, unchanged: D = [F1(K) − F1(missing)]
  under MAR minus the same under the control, pooled over the three levels per (seed, fold), 15 replicates, by
  `report_common.verdict` with a margin of 0.01 on the plain 95% t interval: "repeated on new seeds" (interval
  below zero, every seed below zero), "reversed on new seeds", "equivalent" or "not settled" (the last two leave
  the draw and the seeds unseparated); fragile if the corrected interval includes zero. Expected half-width about
  0.0058, so an effect of E192's size is called little better than half the time. Beside, no call, decided before
  the first cell: E192's cells on its own seeds next to the new ones; E192's draw minus E193's draws 2 to 4 paired
  by (seed, fold); the four draws on these seeds. Read once with all 18 cells computed. No default change and no
  ADR either way.
- **Results:** read once 2026-11-30 12:49 GMT-3, 18 `FINISHED` runs, none failed, both gates 0 failures, every pair on
  the same test folds. D: **−0.0043 [−0.0089, +0.0004]** (corrected [−0.0150, +0.0065]; by seed −0.0061, +0.0022,
  −0.0089): equivalent within 0.01. F1(K) − F1(missing) is −0.0281 under MAR and −0.0238 under the control. Beside,
  no call: E192's draw minus E193's draws 2 to 4, paired by (seed, fold), −0.0114 [−0.0163, −0.0065] (corrected
  [−0.0228, −0.0000], every seed negative); the four draws on these seeds +0.0043 [+0.0010, +0.0076]. Per level:
  20nan −0.0128 (lowers, fragile), 40nan −0.0002 and 60nan +0.0002 (not settled). The gaps left missing score
  0.0093 higher under MAR than under the control (the truth is equal on both sides). E189's rule: the flags account
  for part of the loss under MAR (share 0.75) and for the loss under the control (1.06). Logistic regression
  −0.0036 [−0.0086, +0.0013], equivalent. The imputation side is better than the bar's best baseline on 6 of 6
  variants.
- **Conclusion:** not repeated by the registered rule: on E192's draw under E193's seeds D is equivalent within
  0.01 by the plain interval only (the corrected one reaches −0.0150), so the draw and the seeds stay unseparated. It is not a contradiction of E192: the estimate has E192's sign
  and each study's estimate lies inside the other's plain interval (side by side, no test: other folds). Not "the
  call belonged to its seeds" and not "no MAR effect on this draw" beyond the margin. Beside and without a call, on
  the same seeds and test rows D on E192's draw is 0.0114 lower than on E193's three draws together, the corrected
  interval ending at zero. The expectation's point estimates held; its reason (seeds agreeing) did not. The fill
  loses to the gaps left missing on both sides. No default change, no ADR.
- **Correction of 2026-11-30 12:55 GMT-3:** the Conclusion first stated the margin claim without "by the plain interval only"; added. The result and the numbers stand.
- **Sources:** [imputation-protocol/83](tickets/imputation-protocol/83-off-mcar-reseed.md);
  `off_mcar_reseed_run.py`, `off_mcar_reseed.py`.
- **Note of 2026-12-01 08:26 GMT-3:** the contrast E194 printed beside its read (draw 1 minus draws 2 to 4) was tested by rule on fresh seeds as E196 ([ticket 85](tickets/imputation-protocol/85-off-mcar-contrast.md)): −0.0097 [−0.0183, −0.0011], corrected [−0.0295, +0.0101], one seed of three positive: not settled. On those seeds draw 1's own D reads −0.0051 [−0.0138, +0.0035] (not settled), draws 2 to 4 together +0.0045 [+0.0016, +0.0075] ("MAR raises", fragile) and the four draws together +0.0021 [−0.0013, +0.0055] (equivalent within 0.01).

### E195 · Does the default's standing against the bar hold on `biodeg`, the confirmation table (ADR 0026), on fresh seeds? (pre-registered 2026-11-30 22:29 GMT-3)

- **Status:** done 2026-12-01 00:38 GMT-3, supported; pre-registered 2026-11-30 22:29 GMT-3 on the user's go of 2026-11-30 ("Rode 1 2 e 3"). T73.
  Ticket [imputation-protocol/84](tickets/imputation-protocol/84-biodeg-confirmation.md).
- **Hypothesis:** on `biodeg` the default decoder's fills are better than the bar's best baseline at every level of
  gaps. Expected before the first cell: better on all four, 80nan the closest.
- **Scenarios:** the default (arm K, no other flag) on `biodeg_20nan`, `_40nan`, `_60nan`, `_80nan` (MCAR), seeds
  1123/5813/2917 (in no store parameter, document, script or state directory), five folds: 12 runs on gorgona8,
  four at a time, about 1 h.
- **Measures and decision rule:** E190's and E191's. Per variant, the default output's induced `impute_score` minus
  the bar's best baseline's on the same cells, 15 fold pairs, by `report_common.verdict` with a 1% equivalence
  margin; supported with "better" on all four variants, refuted with "better" on none, mixed otherwise. Beside, the
  decoder against the logged strong tier. The bar is the untuned one (E44's primary was the tuned bar); `biodeg` is
  a table the defaults have seen (ADR 0026), so this is a confirmation on fresh seeds only. Read once, with all 12
  runs done. No default change and no ADR either way.
- **Results:** read once on 2026-12-01 00:38 GMT-3, 12 runs, no failed cell. Decoder minus the bar's best, induced
  `impute_score`, 15 fold pairs: `biodeg_20nan` −0.0480 [−0.0687, −0.0274], `_40nan` −0.0771 [−0.0984, −0.0557],
  `_60nan` −0.1025 [−0.1163, −0.0887], `_80nan` −0.0506 [−0.0579, −0.0433]; "better" on all four, every seed
  agreeing in sign. At 80nan the bar's best baseline is the mean fill (1.0000). Beside, against missForest:
  −0.0322 better, −0.0303 better, −0.0077 [−0.0196, +0.0043] no difference, +0.0230 [+0.0147, +0.0312] worse.
  The whole printout is in the ticket's Outcome.
- **Conclusion:** supported: the default's standing against the untuned bar holds on `biodeg` on fresh seeds, at
  every level. The limits stated
  before the first cell stand (untuned bar; a table the defaults have seen; MCAR; twins unread), and 80nan's call
  is against the mean fill alone. No default change and no ADR.
- **Correction (2026-12-01 00:44 GMT-3):** the conclusion first said the expectation's second half had failed (20nan the
  closest level). The two levels are not separated in absolute terms, and relative to the bar's mean 80nan is the
  closest (−7.5%, −10.3%, −11.9%, −5.1% from 20 to 80nan): the expectation is not contradicted. The ticket's
  Outcome also said the store query preceded the read; it followed it.
- **Pointer (2026-12-01 02:33 GMT-3):** E197 (three tables never run) read refuted, and its tuned bar moved three calls of twelve.
  This entry's call stands as stated, against the untuned bar on a table the defaults have seen.
- **Pointer (2026-12-01 14:29 GMT-3):** the tuned bar was computed for these twelve runs as E199 ([ticket 88](tickets/imputation-protocol/88-biodeg-tuned-bar.md)): the decoder is better than it at all four levels (−0.0438, −0.0764, −0.0858, −0.0206), so by E44's reading against both bars the four are wins. This Outcome's call and limits stand as written; the limit "the untuned bar" is what E199 addresses.

### E196 · On fresh seeds, is MAR's effect on the downstream standing of the default's fill lower on `kr-vs-kp`'s first gap draw than on its three later draws? (pre-registered 2026-11-30 22:34 GMT-3)

- **Status:** done 2026-12-01 08:26 GMT-3, not settled, read once 2026-12-01 08:24 GMT-3; pre-registered 2026-11-30 22:34 GMT-3 on the user's go of 2026-11-30 ("Rode 1 2 e 3"). T74.
  Ticket [imputation-protocol/85](tickets/imputation-protocol/85-off-mcar-contrast.md).
- **Hypothesis:** D of draw 1 (E192's) is lower than D of draws 2 to 4 (E193's) on the same seeds and test folds,
  as E194 printed beside its read without a call (−0.0114). Expected before the first cell: the sign holds, the
  size shrinks, and the rule does not call "confirmed".
- **Scenarios:** the default (arm K) on the 24 variants (four gap draws of `kr-vs-kp`'s MAR variants and matched
  controls at 20, 40 and 60nan), seeds 4409/8243/4673 (in no store parameter, document, script or state directory):
  72 runs on gorgona8, four at a time, about 7.5 h. Each cell with E192's configuration at its level.
- **Measures and decision rule:** E192's forest read; D = [F1(K) − F1(missing)] under MAR minus the same under the
  control. Primary: C = D(draw 1) − D(draws 2 to 4), 15 replicates, by `report_common.verdict` with a margin of
  0.01: confirmed (plain interval below zero, every seed negative), reversed, equivalent or not settled; corrected
  interval beside. Secondary, no study-level call: each draw's D and the pooled ones. E193's and E194's cells are
  not pooled in. The queues may be stopped between cells to let E197 through, stated in advance; no score is read
  before all 72 are done. Read once. No default change and no ADR either way.
- **Note (2026-12-01 00:41 GMT-3):** the queues were stopped by the STOP file after their first four cells (23:29 to 23:37
  GMT-3 on 2026-11-30) and relaunched at 00:39 GMT-3 on 2026-12-01, as stated in advance; nothing read.
- **Results:** read once on 2026-12-01 08:24 GMT-3, 72 runs and 72 cells, no failed cell. Primary C = D(draw 1) −
  D(draws 2 to 4) = −0.0097 [−0.0183, −0.0011], corrected [−0.0295, +0.0101], by seed −0.0137, +0.0024, −0.0178: not
  settled. Secondary, no study-level call: draw 1 −0.0051 [−0.0138, +0.0035] (not settled); draw 2 +0.0081 [−0.0000,
  +0.0163] (not settled); draw 3 +0.0000 [−0.0055, +0.0056] (equivalent within 0.01); draw 4 +0.0055 [+0.0004,
  +0.0106] ("MAR raises", fragile); draws 2 to 4 together +0.0045 [+0.0016, +0.0075] ("MAR raises", fragile); all
  four +0.0021 [−0.0013, +0.0055] (equivalent within 0.01). Beside: draw 1 minus draw 4 −0.0106 [−0.0165, −0.0046],
  every seed negative, fragile; minus draws 2 and 3 not settled; logistic regression −0.0031 [−0.0126, +0.0065], not
  settled; the decoder better than the bar's best on 9 of 12 MAR variants and 9 of 12 controls, worse on none.
- **Conclusion:** not settled: the plain interval lies below zero but one seed of three is positive, and the interval
  is not within ±0.01, so the rule calls neither "confirmed" nor "equivalent". E194's printed contrast stays a
  difference seen once, after the fact; side by side and without a test, this estimate has its sign and is slightly
  smaller (−0.0097 against −0.0114). The expectation held as written. On these seeds E192's call on draw 1 is not
  repeated by rule, draws 2 to 4 together keep E193's sign (fragile), and the four draws together are equivalent
  within 0.01. Not "the draws are the same" and not "draw 1 differs". The CPU cells were computed one at a time as
  runs finished; pre-read checks ran with every output discarded (ticket's run record). No default change, no ADR.
- **Correction of 2026-12-01 08:29 GMT-3** (wording only): the pre-read checks printed no score, but the gate's count lines, a count of variants and exit codes were seen, so "every output discarded" overstates it; the contrast is smaller than E194's by 0.0017, untested. In the ticket, also: draw 4's forest means are higher only where gaps are present, not on `truth`.

### E197 · Does the imputation default's standing against the bar, tuned or not, hold on three OpenML tables never run? (pre-registered 2026-11-30 22:37 GMT-3)

- **Status:** done 2026-12-01 02:30 GMT-3, refuted; pre-registered 2026-11-30 22:37 GMT-3 on the user's go of 2026-11-30 ("Rode 1 2 e 3"). T75.
  Ticket [imputation-protocol/86](tickets/imputation-protocol/86-new-tables-confirmation.md).
- **Hypothesis:** on tables no run has seen, the default decoder's fills are better than the bar's best baseline,
  tuned or not, on most variants. Expected before any table was known: wins on 7 or more of 12, the losses at 80nan.
- **Scenarios:** three tables of OpenML-CC18 chosen by a rule fixed before any metadata was fetched (eligibility by
  metadata only: no missing value, 500 to 6,000 rows, 8 to 60 features, not a table of the repository or a NASA
  defect table; one small numerical, one medium numerical, one with 3 or more categorical features; a seeded
  order; substitution only for a table that cannot be built or trained, never after a score). The default (arm K)
  at 20, 40, 60 and 80nan, seeds 6237/5080/9623: 36 runs on gorgona8.
- **Measures and decision rule:** E44's. Per variant, the decoder's induced `impute_score` minus the bar's best and
  minus the tuned bar's (E42's tuning on these folds, offline), 15 fold pairs each, by `report_common.verdict` with a
  1% margin; a win is "better" against both, a loss "worse" against either. Supported with 7 or more wins and at
  most 1 loss of 12; refuted with 4 or more losses or 3 or fewer wins; mixed otherwise. No row or column is removed;
  a degenerate level is reported and counted. Read once, with the 36 runs and the tuned bar done. No default change
  and no ADR either way.
- **Note (2026-12-01 00:41 GMT-3):** the tuned bar's four lanes, launched at 22:40 GMT-3, had written nothing by 00:35 GMT-3 on
  2026-12-01 (16 runnable threads per process, load average above 80 on 32 cores); they were killed with nothing
  written or read and relaunched with `OMP_NUM_THREADS=4`, the same script and arguments. Cause inferred (the
  script's cap covers LightGBM and missForest only), no stack taken; after it a seed takes 2 to 5 minutes. The
  pass is not claimed identical to E42's own, whose thread environment was not recorded.
- **Note (2026-12-01 02:30 GMT-3):** the first read attempt (02:29 GMT-3) crashed on the summary line (`report_common.tally`
  given the outcome labels); its output was deleted unopened and the traceback read, which shows that at least one
  variant is a loss. The reader's count was fixed and self-tested before the read; the rule's functions are
  untouched.
- **Results:** read on 2026-12-01 02:30 GMT-3 (second attempt, the first crashed before any output was opened), 36
  runs and 36 tuned-bar files, no failed cell. Over 12 variants: win 2 / neither 4 / loss 6.
  `climate-model-simulation-crashes`: 0 / 0 / 4, the decoder worse than the mean fill by +0.0120, +0.0051, +0.0042
  and +0.0028 from 20 to 80nan, the mean fill being the bar and the tuned bar at every level.
  `wall-robot-navigation`: 1 / 1 / 2 (20nan +0.0102 against the bar and +0.0186 against the tuned bar, worse; 40nan
  none; 60nan −0.0194 and −0.0150, better; 80nan −0.0144 better against the bar, +0.0154 worse against the tuned
  bar). `tic-tac-toe`: 1 / 3 / 0 (20nan −0.1189 and −0.0627, better; 40 and 60nan better against the bar, none
  against the tuned bar; 80nan none). 80nan subset: 0 / 1 / 2. The whole printout and the per-variant table are in
  the ticket's Outcome.
- **Conclusion:** refuted: on tables no run had seen, the default's standing against the bar, tuned or not, does
  not hold (6 losses and 2 wins of 12; both arms of the rule fire). Four losses are on a table where no imputer
  beats the mean fill (its features nearly uncorrelated, post hoc); they count, as stated before the first cell,
  and with them counted as neither the rule still reads refuted. The tuned bar moves three calls. The expectation
  (7 or more wins, the losses at 80nan) failed on both halves. Three tables, MCAR, one seed set. No default change
  and no ADR; a thesis sentence is the user's call.
- **Correction (2026-12-01 02:36 GMT-3):** "features nearly uncorrelated" is a linear measure (Pearson), post hoc; the printout adds
  that HGB, LightGBM and missForest do not beat the mean fill there either. The count with the degenerate table's
  losses as neither is post hoc, not a call. The ticket's Outcome said the decoder was the nearest to the mean
  fill at every level of that table; at 20nan ICE is nearer.
- **Pointer (2026-12-01 16:04 GMT-3):** the next table of each stratum in this ticket's order (`mfeat-zernike`, `segment`, `cmc`) was read as E198 ([ticket 87](tickets/imputation-protocol/87-new-tables-second-set.md)): supported, 7 wins, 5 neither and 0 losses of 12, exactly at the threshold. The two studies are not pooled; this Outcome stays refuted. Side by side, the evidence over six tables never run is mixed, one set each way.

### E198 · Does the imputation default's standing against the bar, tuned or not, hold on the next three OpenML tables never run? (pre-registered 2026-12-01 13:00 GMT-3)

- **Status:** done 2026-12-01 16:04 GMT-3, supported, read once 2026-12-01 16:01 GMT-3; pre-registered 2026-12-01 13:00 GMT-3 on the user's go of 2026-12-01 ("ok, rode! pode ocupar alguns gb da placa 1 da medusa1 tambem"). T76.
  Ticket [imputation-protocol/87](tickets/imputation-protocol/87-new-tables-second-set.md).
- **Hypothesis:** on `mfeat-zernike`, `segment` and `cmc`, which no run has seen, the default decoder's fills are
  better than the bar's best baseline, tuned or not, on most variants. Expected before the first cell: 3 to 5 wins
  and 1 to 3 losses of 12, so refuted or mixed, not supported.
- **Scenarios:** the second table of each stratum in the order E197 fixed before any metadata was fetched (the
  study itself was decided after E197's read; the tables' metadata is seen, no score on them exists). The default
  (arm K) at 20, 40, 60 and 80nan, seeds 3362/5477/8126: 36 runs, seeds 3362 and 5477 on gorgona8 and seed 8126 on
  medusa1's GPU 1 (ADR 0035's split by seed; the user's permission of the same day), with a fallback to gorgona8
  on scheduling grounds only.
- **Measures and decision rule:** E197's, unchanged. Per variant, the decoder's induced `impute_score` minus the
  bar's best and minus the tuned bar's, 15 fold pairs each, by `report_common.verdict` with a 1% margin; a win is
  "better" against both, a loss "worse" against either. Supported with 7 or more wins and at most 1 loss of 12;
  refuted with 4 or more losses or 3 or fewer wins; mixed otherwise. Never pooled with E197, which stays refuted.
  Beside, no call: the columns' pairwise correlations (computed before the first cell) and, for `segment` and
  `cmc`, the twin and no-twin split. Read once, with the 36 runs and the tuned bar done. No default change and no
  ADR either way.
- **Note (2026-12-01 13:36 GMT-3):** launched at 13:03 GMT-3 (gorgona8, six queues) and 13:04 (medusa1's GPU 1, after its checkout, variants and
  configuration hash were checked equal); medusa1's queue was stopped after its second cell and relaunched as two
  queues at 13:33, as the ticket allows (0.8 GB a cell). Nothing read.
- **Note (2026-12-01 14:49 GMT-3):** the 36 runs are done with no failed cell (gorgona8's 24 by 14:44 GMT-3, medusa1's 12 by 14:48); the fallback did not
  apply. The cross-machine mean-fill check passed for seed 8126 and medusa1's run directories were copied by hash to
  gorgona8. The tuned bar is at 6 of 36 files; nothing read.
- **Results:** read once on 2026-12-01 16:01 GMT-3, 36 runs and 36 tuned-bar files, no failed cell. Over 12 variants:
  win 7 / neither 5 / loss 0. `mfeat-zernike` 4 wins (−0.0416 to −0.0893 against the tuned bar); `segment` 3 wins and
  1 neither (20nan: no difference against either bar); `cmc` 4 neither (better than the untuned bar at 20 to 60nan,
  "none" against the tuned bar at −0.0089, −0.0101, −0.0145; at 80nan both bars are the mean fill and the decoder
  reads 1.0050). 80nan: 2 wins, 1 neither. The tuned bar moved three calls, all on `cmc`. Beside: against the strong
  tier, worse at 80nan on `mfeat-zernike` (+0.0185) and `cmc` (+0.0133), no difference on `segment`.
- **Conclusion:** supported, exactly at the threshold of seven wins. As written before the first cell: on these three
  tables the default beats both bars on most variants; with E197 refuted, the evidence over six tables never run is
  mixed, one set each way, and it does not show that the default generalises. Not pooled with E197. The expectation
  (3 to 5 wins, 1 to 3 losses) failed on both parts. `cmc`'s "neither" is not equivalence. The column-dependence
  table does not order the three tables. Seed 8126 ran on medusa1, so seed and machine are not separable for it.
  The twin split for `segment` and `cmc` is owed as a dated addition. No default change, no ADR.
- **Correction of 2026-12-01 16:07 GMT-3** (the ticket's run record only): one more time at which the tuned bar's duration lines were seen (14:26), and the
  "by seed" order (3362, 5477, 8126) checked after the Outcome was written, by recomputing seed 8126's mean on one variant.
- **Addition (2026-12-01 16:10 GMT-3):** the twin split for `segment` and `cmc`, beside and without a call: 9.5% to 14.0% of the scored cells are in rows with a twin in the
  training fold; the decoder minus the bar's best has the same sign on twin and other cells on 7 of 8 variants, the exception being `segment_20nan`
  (LightGBM ahead by 0.0817 on twin cells, the decoder ahead by 0.0136 on the others). Means only; it changes no call.

### E199 · Does the default's standing on `biodeg` (E195) hold against the tuned bar? (pre-registered 2026-12-01 13:00 GMT-3)

- **Status:** done 2026-12-01 14:29 GMT-3, supported, read once 2026-12-01 14:28 GMT-3; pre-registered 2026-12-01 13:00 GMT-3 on the user's go of 2026-12-01 ("ok, rode!"). T77.
  Ticket [imputation-protocol/88](tickets/imputation-protocol/88-biodeg-tuned-bar.md).
- **Hypothesis:** the default decoder's fills on `biodeg` are better than the tuned bar's at every level. Expected
  before the tuned bar is computed: wins at 20 to 60nan and "neither" at 80nan, so mixed.
- **Scenarios:** E195's twelve runs, unchanged (four levels, seeds 1123/5813/2917); the tuned bar (E42's
  validation-only tuning, offline) computed for them on gorgona8's CPU. No training, no GPU. Prior looks: E195 read
  the decoder against the untuned bar and missForest on these runs; E44 read `biodeg_80nan` as "neither" against
  the tuned bar on other seeds.
- **Measures and decision rule:** per variant, E44's outcome as in E197 (win: "better" against both the bar and the
  tuned bar; loss: "worse" against either), which here turns on the tuned bar alone. Study-level, ticket 84's
  counts: supported with a win on all four levels, refuted with a win on none, mixed otherwise. Read once. No
  default change and no ADR; E195's Outcome is untouched.
- **Results:** read once on 2026-12-01 14:28 GMT-3, twelve tuned-bar files, no failure. Decoder minus the tuned bar:
  −0.0438 [−0.0658, −0.0218] at 20nan, −0.0764 [−0.0971, −0.0558] at 40nan, −0.0858 [−0.0979, −0.0737] at 60nan and
  −0.0206 [−0.0274, −0.0137] at 80nan, "better" on all four; the calls against the untuned bar reproduce E195's
  exactly. Over 4 variants: win 4 / neither 0 / loss 0. The tuned bar's mean is below the untuned bar's at every
  level (0.6373, 0.7459, 0.8420, 0.9700 against 0.6416, 0.7466, 0.8586, 1.0000).
- **Conclusion:** supported: on `biodeg`, on E195's seeds, the default is better than both the bar and the tuned bar
  at all four levels. The expectation failed at 80nan, where I expected "neither". Side by side and untested, E44
  read `biodeg_80nan` as "neither" against the tuned bar on other seeds. Limits: a table the defaults have seen
  (ADR 0026), the decoder's scores seen before the rule was written, MCAR, one seed set, missForest ahead at
  80nan. E197, on tables never run, stays refuted. No default change, no ADR.
- **Correction of 2026-12-01 14:33 GMT-3** (wording only, in the ticket): the side-by-side line on E44's `biodeg_80nan` no longer says its defaults differed, which was not checked; E44's ticket prints decoder 0.9712 and tuned bar 0.9687 there, against 0.9494 and 0.9700 here, on other seeds and untested.

### E200 · Does the imputation default's standing against the bar, tuned or not, hold on the six OpenML tables left in the draw? (pre-registered 2026-12-01 17:04 GMT-3)

- **Status:** done 2026-12-01 20:41 GMT-3, mixed; pre-registered 2026-12-01 17:04 GMT-3 on the user's go of 2026-12-01 ("rode as tabelas restantes, medusa sim pode entrar"). T78.
  Ticket [imputation-protocol/89](tickets/imputation-protocol/89-new-tables-remaining.md).
- **Hypothesis:** on `diabetes`, `steel-plates-fault`, `wdbc`, `texture`, `splice` and `churn`, which no run has
  seen, the default decoder's fills are better than the bar's best baseline, tuned or not, on most variants.
  Expected before the first cell: 8 to 13 wins and 1 to 5 losses of 24, most likely mixed.
- **Scenarios:** the six tables left in the order E197 fixed before any metadata was fetched; the last set that
  draw allows. Decided after E197's and E198's reads, with those sets at one call each: a call on its own 24
  variants, not a tie-breaker, never pooled. One departure from E197's build rule: `splice` loses `Instance_name`,
  the column OpenML's metadata does not count (with it the table would fail the 8-to-60-feature rule). The default
  (arm K) at 20, 40, 60 and 80nan, seeds 6391/4586/7025: 72 runs, seeds 6391 and 4586 on gorgona8 and seed 7025 on
  medusa1's GPU 1 with its tuned bar on medusa1's CPU (ADR 0035's split by seed), with a fallback to gorgona8 on
  scheduling grounds only.
- **Measures and decision rule:** E197's per-variant outcome (win: "better" against both the bar and the tuned bar;
  loss: "worse" against either; 15 fold pairs, 1% margin). Study-level, E44's thresholds scaled by 24/15:
  supported with 13 or more wins and at most 3 losses; refuted with 8 or more losses or 6 or fewer wins; mixed
  otherwise. Beside, no call: the twelve tables of the draw listed with their counts, no pooled threshold; the
  columns' correlations (computed before the first cell; `churn` and `splice` sit at the low end); the twin split
  for `splice`. Read once, with the 72 runs and the tuned bar done. No default change and no ADR either way.
- **Note (2026-12-01 17:10 GMT-3):** launched at 17:05 GMT-3 (gorgona8, six queues and five tuned-bar lanes) and 17:06 (medusa1's GPU 1, four queues, and six
  tuned-bar lanes for seed 7025, after its checkout, variants and configuration hash were checked equal). Nothing read.
- **Amendment (2026-12-01 17:15 GMT-3):** on the user's instruction ("vc pode usar mais coisa na medusa, ela esta ociosa"), seed 4586's tuned bar and its cells not yet
  started on gorgona8 move to medusa1 (CPU and GPU 1, eight queues); three of its cells stay gorgona8's, so that seed is split cell by cell (E191's
  precedent, not ADR 0035). Scheduling only, nothing read; design, rule and read unchanged.
- **Note (2026-12-01 17:45 GMT-3):** the user allowed medusa1's GPU 0 too ("sim, pode usar a 0"): seed 4586's queues go there, seed 7025's stay on GPU 1. Nothing read.
- **Note (2026-12-01 18:19 GMT-3):** the hand-over happened at 18:15 GMT-3: gorgona8 keeps seed 6391 and three finished cells of seed 4586; medusa1's GPU 0 runs that seed's other 21. Nothing read.
- **Note (2026-12-01 19:35 GMT-3):** medusa1's GPU 1 ended seed 7025's 24 runs at 19:19 GMT-3; gorgona8's queues were stopped at 19:27 and the twelve cells of seed 6391 it had not started (`splice_20nan`, `steel-plates-fault` 20 to 60nan, `wdbc` and `diabetes` at all levels) run on medusa1's GPU 1 from 19:29, one single-cell queue each. Seed 6391 is now split cell by cell (twelve runs a machine, tuned bar on gorgona8); a move by card, a step past the amendment's "when the other is done". Scheduling only, nothing read.
- **Results:** read once on 2026-12-01 20:41 GMT-3, 72 runs and 72 tuned-bar files, no failed cell. Over 24 variants:
  **16 wins, 3 neither, 5 losses**. `steel-plates-fault`, `wdbc` and `texture` 4 wins each (against the tuned bar
  −0.0118 to −0.0428, −0.0513 to −0.0995 and −0.0228 to −0.1560); `churn` 3 wins and 1 neither (20nan: equivalent to
  the tuned bar); `diabetes` 1 win, 2 neither, 1 loss (80nan, +0.0125 against the tuned bar); `splice` 0 wins and 4
  losses (worse than both bars at 20, 40 and 80nan, +0.0320, +0.0103, +0.0083 against the tuned bar; at 60nan worse
  than the tuned bar only, +0.0054). 80nan: 4 wins, 2 losses. The tuned bar moved five calls (three wins to
  neither, two neither to loss). Beside, the strong tier: better on 10, none on 6, equivalent on 2, worse on 6.
  15 runs on gorgona8 and 57 on medusa1; seeds 6391 and 4586 split cell by cell; the mean-fill assert passed on all
  72 cells, 15 of them across machines.
- **Conclusion:** mixed (written 2026-12-01 20:46 GMT-3): the wins pass the 13 "supported" needs, the losses pass the 3 it allows
  and stay under the 8 "refuted" needs. As written before the first cell: no call for or against on these six
  tables; the per-table counts are the result; no pooled verdict over the twelve tables. `splice`'s four losses
  alone pass the limit, and the table is in the study by the recorded departure (`Instance_name` dropped). E197
  stays refuted and E198 supported at its threshold. The expectation (8 to 13 wins, 1 to 5 losses, "mixed") got the
  call, missed the wins and missed `churn` on both parts. No default change, no ADR; a thesis sentence is the
  user's call. The `splice` twin split and the twelve-table listing are dated additions in the
  [ticket](tickets/imputation-protocol/89-new-tables-remaining.md).
- **Addition (2026-12-01 20:47 GMT-3):** the twelve tables of the draw listed by script from the three tickets' printouts, beside and without a call or a total: four tables win at every level (`mfeat-zernike`, `steel-plates-fault`, `wdbc`, `texture`), two lose at every level (`climate-model-simulation-crashes`, `splice`); by stratum, S (5 tables) 13 wins, 2 neither, 5 losses of 20; M (3) 8, 2, 2 of 12; C (4) 4, 8, 4 of 16.
- **Addition (2026-12-01 21:40 GMT-3):** the twin split for `splice`, beside and without a call: 7.8% to 8.0% of the scored cells are in rows with a twin in the training fold; the decoder is behind the bar's best on both subsets at all four levels, by +0.2769, +0.1983, +0.1950, +0.0248 on twin cells and +0.0116, +0.0036, +0.0001, +0.0060 on the others (means, the opponent picked per subset). It changes no call and does not show that twins explain the losses.
- **Correction (2026-12-01 21:44 GMT-3):** the run record only: the pre-read `summary()` on fabricated arrays ran at 20:41 on all 72 cells, not at 20:26 on 66; gorgona8's cells ran six at a time until 19:31 and four or fewer after. The call and the read's numbers stand.

### E201 · Does ADR 0031's deployable hybrid with TabPFN hold on the twelve OpenML tables nothing was developed on? (pre-registered 2026-12-01 21:36 GMT-3)

- **Status:** done 2026-12-02 05:37 GMT-3, mixed; pre-registered 2026-12-01 21:36 GMT-3 on the user's go of 2026-12-01 ("vamos fazer o 1 e 2", then "Doze tabelas, duas máquinas" to the corrected cost). T79.
- **Hypothesis:** on the twelve tables of E197's draw, `table_tabpfn` (ADR 0031 decision 6) is worse than H on no
  variant and worse than TabPFN on at most two of 48.
- **Scenarios:** 12 tables × 20/40/60/80nan (MCAR, the variants E197, E198 and E200 built) × seeds 7311/8039/7969,
  144 runs of H (`deployable_hybrid.train`, tag `new-tables-hybrid-2026-12-01`); TabPFN v2 and missForest refit
  offline per unit; seed 7311 on gorgona8, 8039 and 7969 on medusa1's two cards, each unit whole on one machine.
- **Measures and decision rule:** induced `impute_score`, fold-pair verdict, margin 1% of the opponent's mean.
  E174's rule scaled by 48/26: supported with none worse than H and at most 2 worse than TabPFN; refuted with 4 or
  more worse than H or 6 or more worse than TabPFN; mixed otherwise. Secondary and beside without a call (the
  missForest side, the cross-fit pick, each of H, TabPFN and the hybrid against the untuned bar). Read once with
  all 144 units in. Disclosed: the primary is the hybrid against its own sides, not against the bar; the cost in my
  first proposal was wrong and was corrected before the go; K's scores on these tables are seen, TabPFN's are not;
  never pooled with E197, E198 or E200.
- **Note (2026-12-01 21:40 GMT-3):** launched at 21:39 GMT-3 at commit ae45201: gorgona8, seed 7311, six queues and two offline lanes; medusa1, seed 8039 on GPU 0 and seed 7969 on GPU 1, six queues and three lanes a card, after its checkout was pulled, E197's three tables' variants copied and the 60 variant files compared by sha256, and `--check` printed the same hash there. Nothing read.
- **Note (2026-12-01 23:37 GMT-3):** by the registered fallback, on the user's question whether the work could be divided better (gorgona8 runs a cell at about half medusa1's pace), seed 7311's units that had not started were rebalanced. Twelve moved to medusa1 (`churn`, `mfeat-zernike`, `steel-plates-fault`; 20 and 60nan on GPU 0, 40 and 80nan on GPU 1, started 23:36); the twelve already started (`texture`, `splice`, `wall-robot-navigation`) and the other 24 stay on gorgona8. Each unit is still whole on one machine; seed 7311 is now split across machines by table. No score read. Scripts and lists in the ticket.
- **Note (2026-12-01 23:55 GMT-3):** sixteen more unstarted units of seed 7311 moved to medusa1 at 23:54 (`segment`, `wdbc`, `cmc`, `climate-model-simulation-crashes`), because gorgona8's offline step proved its bottleneck (its first two offline units still running after 50 minutes, against 23 on medusa1). Seed 7311 now: 20 units on gorgona8 (`texture`, `splice`, `wall-robot-navigation`, `tic-tac-toe`, `diabetes`), 28 on medusa1. Each unit whole on one machine. No score read.
- **Note (2026-12-02 00:24 GMT-3):** gorgona8's six old queues exited on `STOP` by 00:22 with their 12 cells done; `STOP` removed and its eight kept units (`tic-tac-toe`, `diabetes`) started at 00:23 on four queues. No failure, no score read.
- **Note (2026-12-02 04:55 GMT-3):** 143 of 144 units done by 02:30; `cmc_60nan` seed 7311 (medusa1 GPU 0) had failed at 01:02 on the store's server (`QueuePool limit ... connection timed out`, some forty trainings logging at once), seen only at 04:53, and was rerun from the start at 04:54 with the dead run's files moved aside. Two finished runs lack their mirror copy for the same error (repair owed, outside the study's numbers). No score read.
- **Correction (2026-12-02 05:40 GMT-3):** the dead run of `cmc_60nan` seed 7311 left five selection files, not three (ticket's note of 04:55).
- **Results (read once 2026-12-02 05:37 GMT-3, all 144 units):** `table_tabpfn` is worse than H on 0 of 48 variants and worse than TabPFN on 3 (`tic-tac-toe_20nan` +0.0119, `cmc_80nan` +0.0089, `splice_20nan` +0.0074, the seeds agreeing in sign on each). Against H: better 42, equivalent 2, none 4, worse 0. Against TabPFN: better 15, equivalent 14, none 16, worse 3. Secondary, no call: `table_missforest` − H better 30, equivalent 13, none 5, worse 0; cross-fit pick − `table_tabpfn` better 4, equivalent 27, none 13, worse 4; H − TabPFN better 3 (`texture` at 40 to 80nan), equivalent 1, none 7, worse 37. Beside, the untuned bar, no call: the hybrid reads lower on 38, equivalent on 1, none on 2 and higher on 7 (`climate-model-simulation-crashes` at the four levels, `splice` at 20 to 60nan). Seen after the read, not registered: the three variants are on the three tables whose features are all or mostly categorical (0 of 20 and 0 of 12 on the numerical strata, 3 of 16 on the categorical one).
- **Conclusion:** **mixed** by the registered rule: one variant more than the 2 that "supported" allows against TabPFN, under the 6 that "refuted" needs, and none worse than H. As written before the first cell, no call; the per-table counts are the result. ADR 0031 decision 6 is neither confirmed nor scoped down; no default change, no ADR. Never pooled with E197, E198 or E200. Deviations, all scheduling under the registered fallback and each with a dated note: seed 7311 ended split by table between gorgona8 (20 units) and medusa1 (28), each unit whole on one machine; one unit rerun from the start after the store's server refused connections; the hourly checks missed that failure for almost four hours.
- **Addition (2026-12-02 06:02 GMT-3):** counted in the store, ten of the 144 runs lack their mirror copy (ADR 0006), not the two named in the note of 04:55, and ten runs of three November studies do too; the repair with `scripts/mirror_runs.py` was not applied and is the user's call. No reader of this study uses the mirrors. One phrase of the ticket's secondary section was withdrawn (a judgement about the cross-fit pick in a no-call section); no number changes.
- **Sources:** [imputation-protocol/90](tickets/imputation-protocol/90-new-tables-hybrid.md); `new_tables_hybrid.py`.

### E202 · Does TRIDENT still lead MLP and SAINT at 40–80nan when classification is scored by PR AUC? (pre-registered 2026-12-04 19:49 GMT-3)

- **Status:** done 2026-12-05 09:31 GMT-3. Holds: TRIDENT leads MLP and SAINT by PR AUC at every level.
- **Hypothesis:** the question is whether E99's and E111's reading, TRIDENT ahead of MLP and SAINT at 40–80nan by
  macro-F1, survives a threshold-free metric. All three models train on the same balanced class weights.
- **Scenarios:** the 27 variants at 40–80nan, fresh seeds 6047/9461/2738, ten folds; TRIDENT with E98's
  configurations and the new `--export_test_probabilities` (81 runs, tag `experiment=step-zero-prauc-2026-12-04`);
  MLP and SAINT with E99's configurations and recipe on the same folds (54 units). Nothing tuned on PR AUC.
  gorgona8 only.
- **Measures and decision rule:** PR AUC, the macro one-vs-rest average precision over the classes in the test fold.
  Per level and baseline, TRIDENT − baseline over 270 fold pairs, the project's rule; TRIDENT leads if higher at
  2 or more levels and lower at none, trails if lower at 2 or more. Holds if it leads both, refuted if it trails
  either, mixed otherwise (no call). Beside: macro-F1 from the same probabilities, minority-class average precision on
  binary tables. Checks before the read: same test rows across arms, argmax reproduces each logged F1.
- **Note 2026-12-04 19:51 GMT-3:** the baseline lanes started on gorgona8 at 19:49 GMT-3; the TRIDENT lanes wait for gorgona8
  to log to the leader (the reconcile after the outage is the user's).
- **Note 2026-12-04 20:35 GMT-3:** the copied E98 configurations resolve to the same 16 hyperparameters E111 logged (checked on
  four variants, no score).
- **Note 2026-12-05 01:38 GMT-3:** the baselines ended at 22:17 on 2026-12-04, none failed. Leadership was restored to gorgona8 at
  00:44 GMT-3 on 2026-12-05 (reconcile and switchover on the user's word). A first TRIDENT cell passed its checks without a score,
  and the other 80 cells started at 01:38 on three lanes.
- **Results (read once 2026-12-05 09:31 GMT-3; numbers copied from the ticket's printout):** PR AUC, TRIDENT − MLP
  +0.0162 [+0.0122, +0.0202] at 40nan, +0.0206 [+0.0161, +0.0251] at 60nan, +0.0116 [+0.0068, +0.0165] at 80nan;
  TRIDENT − SAINT +0.0308 [+0.0253, +0.0364], +0.0393 [+0.0330, +0.0456], +0.0333 [+0.0264, +0.0402]; all six TRIDENT
  higher, 270 pairs each. Beside, no call: macro-F1 TRIDENT higher than SAINT at all levels and than MLP at 40 and 60nan,
  no verdict against MLP at 80nan (+0.0003 [−0.0057, +0.0064]); per table, TRIDENT below both on `kc2` at every level.
  No unit failed; the TRIDENT lanes took about 8 h on gorgona8.
- **Conclusion:** holds. The macro-F1 lead over MLP and SAINT at 40–80nan is not an artefact of the threshold, on
  these seeds and gorgona8, with nothing tuned for PR AUC. TabNet and TabPFN are outside it. No default or ADR change.
- **Correction 2026-12-05 09:33 GMT-3:** the ticket's Outcome said the macro-F1 beside "reads as E99 did" without reopening E99's
  per-level calls; those words are withdrawn. The call and the numbers stand.
- **Sources:** [classification-step-zero/17](tickets/classification-step-zero/17-prauc.md);
  `scripts/experiments/prauc_classification.py`.

### E203 · Does E147's downstream reading of TRIDENT's fill against the strong imputers change under PR AUC? (pre-registered 2026-12-04 20:34 GMT-3)

- **Status:** done 2026-12-04 21:29 GMT-3. TRIDENT leads the four strong imputers by PR AUC under each mechanism.
- **Hypothesis:** a question. E147 read the fills by a downstream classifier's macro-F1, a thresholded measure, and
  found TRIDENT's arm A behind the best strong imputer under MCAR, MAR and MNAR. Does the comparison read the same by
  PR AUC?
- **Scenarios:** E147's 22 variants (12 MCAR, 6 MAR, 4 MNAR), seeds 42/7/13, five folds; TRIDENT arms A and B from
  the existing ledgers, the mean/mode fill, missForest, condexp, SoftImpute and ICE refitted as in E147 (TabPFN left
  out, CPU only); E146's logistic regression and MLP. 198 units on gorgona8's CPU.
- **Measures and decision rule:** PR AUC as in E202, mean of the two learners. Primary: per mechanism and strong
  imputer, TRIDENT A − imputer with the project's rule (12 calls). Per mechanism TRIDENT leads the strong tier if
  higher than 2 or more of the 4 and lower than none, trails it if lower than 2 or more and higher than none, neither
  otherwise. Macro-F1 beside, from the same fits; only a reversal between the measures carries a registered meaning.
- **Note 2026-12-04 21:27 GMT-3:** 198 units, none failed. 2,586 of 2,640 rows reproduce E147's F1. The primary's differing rows
  are 42 ICE rows on MCAR `kr-vs-kp` and `credit-g_40nan`, whose ICE fill changed (consistent with E147 having fitted
  them on medusa1; ICE reruns identically on gorgona8; no code change). The design is unchanged. Sanity anchor: the
  truth highest and the mean/mode fill lowest in each mechanism.
- **Correction 2026-12-04 21:27 GMT-3:** the "reproduced exactly" claim held for the smoke units only.
- **Results (read once 2026-12-04 21:27 GMT-3):** TRIDENT A − imputer, PR AUC: MCAR missForest +0.0086, condexp
  +0.0103, SoftImpute +0.0195, ICE +0.0221 (all higher); MAR +0.0069, +0.0425, +0.0331, +0.0138 (all higher); MNAR
  missForest −0.0009 (no verdict), condexp +0.0405, SoftImpute +0.0612, ICE +0.0343. By macro-F1 from the same fits,
  MCAR missForest has no verdict and MNAR missForest is lower (−0.0076). No pair reverses.
- **Conclusion:** by the rule, TRIDENT leads the strong tier (four imputers, each separately, without TabPFN) in all
  three mechanisms. Against missForest a sentence must name its measure. E147's best-of reading, which includes
  TabPFN, is not overturned. No default or ADR change.
- **Correction 2026-12-04 21:31 GMT-3:** "against missForest a sentence must name its measure" is withdrawn. Only a reversal
  carries that meaning, and none occurred. Under MNAR TRIDENT is not ahead of missForest on either measure.
- **Pointer 2026-12-05 12:50 GMT-3:** E205 added TabPFN; by downstream PR AUC TRIDENT A is lower than it under MCAR and MAR, no verdict
  under MNAR, so this lead covers the four imputers named here.
- **Sources:** [imputation-protocol/91](tickets/imputation-protocol/91-imputer-utility-prauc.md);
  `scripts/experiments/imputer_prauc.py`, `scripts/experiments/imputer_utility.py`.

### E204 · Does TabPFN v2's classification lead over TRIDENT hold when scored by PR AUC, on E202's folds? (pre-registered 2026-12-05 11:58 GMT-3)

- **Status:** done 2026-12-05 12:45 GMT-3. Holds: TabPFN higher than TRIDENT by PR AUC at every level.
- **Hypothesis:** a question. E83 and E92 found TabPFN v2 ahead of TRIDENT by macro-F1 at every level; does the lead
  hold by PR AUC, against E202's tuned TRIDENT?
- **Scenarios:** E202's variants without `letter` (24: 8 tables at 40/60/80nan), seeds 6047/9461/2738, ten folds;
  TabPFN v2 untuned with E83's settings, plain (primary) and `balance_probabilities` (beside), one fit per fold; TRIDENT
  read from E202's saved probabilities. 72 units on gorgona8 only (ADR 0035).
- **Measures and decision rule:** PR AUC as in E202. Per level, TabPFN − TRIDENT over 240 pairs, the project's rule;
  TabPFN leads if higher at 2 or more levels and lower at none, trails if lower at 2 or more; holds / reversed / mixed
  (no call). Beside: macro-F1, the balanced arm, per table. Checks before the read: pairing with E202's files, finite
  probabilities summing to one.
- **Results (read once 2026-12-05 12:45 GMT-3; copied from the ticket's printout):** TabPFN − TRIDENT, PR AUC: +0.0224 [+0.0183,
  +0.0264] at 40nan, +0.0267 [+0.0212, +0.0323] at 60nan, +0.0276 [+0.0220, +0.0333] at 80nan, 240 pairs each. Beside:
  macro-F1 TabPFN higher at 40 and 60nan, no verdict at 80nan; the balanced arm's PR AUC within 0.0001 of plain.
- **Conclusion:** holds. TabPFN's lead over TRIDENT survives a threshold-free metric, against E98-tuned TRIDENT (not
  E83's arm), on 8 tables. No default or ADR change.
- **Correction 2026-12-05 12:50 GMT-3:** balancing changes binary PR AUC by rounding only (31 of 540 folds, at most 3.5e-07), not "cannot". Front 1
  checked in the deep baselines; their GPU training is not run-to-run deterministic, independently of it.
- **Sources:** [classification-step-zero/18](tickets/classification-step-zero/18-prauc-tabpfn.md);
  `scripts/experiments/prauc_tabpfn.py`.

### E205 · By downstream PR AUC, is TRIDENT's fill ahead of TabPFN's, the strong imputer E203 left out? (pre-registered 2026-12-05 11:58 GMT-3)

- **Status:** done 2026-12-05 12:42 GMT-3. TRIDENT A lower than TabPFN by downstream PR AUC under MCAR and MAR; no verdict under MNAR.
- **Hypothesis:** a question. E203 found TRIDENT's fill ahead of four strong imputers by downstream PR AUC but left
  out TabPFN, E147's fifth.
- **Scenarios:** E203's 22 variants, seeds 42/7/13, five folds, E146's two learners; groups `tabpfn` (GPU) and
  `trident` (rerun), both on medusa1, 132 units.
- **Measures and decision rule:** per mechanism, TRIDENT A − TabPFN by PR AUC (complete protocol, mean of the two
  learners), the project's rule: three calls, no overall call. Beside: macro-F1, the own-rows protocol, levels of
  the five strong imputers (descriptive, two machines). Checks: counts; reproduction of E147's TabPFN F1 and E203's
  TRIDENT-group F1, reported as deviations, not stops.
- **Note 2026-12-05 12:41 GMT-3:** 132 units on medusa1, 11:59 to 12:38 GMT-3, none failed. Checks (no PR AUC seen):
  TRIDENT's group reproduces E203's F1 on 1,318 of 1,320 rows; TabPFN reproduces E147's on 28 of 330 (a registered
  deviation: primary protocol largest difference 0.03, signed mean +0.0001 to +0.0002 per mechanism; the own-rows MLP
  up to 0.20), consistent with the machine. Correction before the read: "as E147 found by macro-F1" withdrawn from the
  ticket's Meaning (E147 made no such per-mechanism call).
- **Results (read once 2026-12-05 12:42 GMT-3; copied from the ticket's printout):** TRIDENT A − TabPFN, PR AUC: MCAR −0.0078
  [−0.0110, −0.0045] (180 pairs), MAR −0.0070 [−0.0102, −0.0038] (90), MNAR +0.0044 [−0.0016, +0.0104] (60). Beside:
  macro-F1 lower under MCAR, no verdict under MAR and MNAR.
- **Conclusion:** TabPFN's fill stays ahead of TRIDENT's by downstream PR AUC under MCAR and MAR, so E203's lead there
  covers missForest, condexp, SoftImpute and ICE only; MNAR has no verdict. No default or ADR change.
- **Note 2026-12-05 12:50 GMT-3:** same `tabpfn`, `torch` and checkpoint files on both machines; the deviation from E147 comes from the
  machine, not those versions or files.
- **Sources:** [imputation-protocol/92](tickets/imputation-protocol/92-imputer-prauc-tabpfn.md);
  `scripts/experiments/imputer_prauc.py`.

### E206 · Does the by-table split of E186 and E187 (fill or leave the gaps for a forest) hold by PR AUC? (pre-registered 2026-12-05 14:49 GMT-3)

- **Status:** done 2026-12-05 16:12 GMT-3. Holds.
- **Hypothesis:** a question. E186 and E187 found by macro-F1 that TRIDENT's fill (K) helps a forest on the numerical
  tables and hurts on `kr-vs-kp` and `credit-g`, against leaving the gaps; does the split hold when the ranking is scored?
- **Scenarios:** E186's and E187's cells refitted as they were (26 MCAR variants, seeds 101/202/303 and 1717/8484/9595,
  five folds, forest and logistic regression, protocols `own` and `complete`), 156 cells, gorgona8's CPUs; macro-F1 and
  PR AUC (E202's) from the same fits.
- **Measures and decision rule:** per variant PR AUC(K) − PR AUC(missing), forest, `own`, plain interval, counted
  against E186's 14 macro-F1 calls with E187's rule per seed set; holds if both sets replicate, does not hold if either
  does not, partly otherwise. "Does not hold" reads "not confirmed", no margin. Beside: pooled S − K, K − missing,
  S − missing, levels, logistic, `complete`. Checks: macro-F1 equal to the studies' CSVs on every row; PR AUC finite.
- **Note 2026-12-05 15:26 GMT-3:** `--check` failed on 3 of 10,920 E186 rows (logistic regression, `pendigits_80nan`, by
  about 0.0005 macro-F1): the logistic fit depends on the BLAS thread count; one thread reproduces E186. All 156 cells
  rerun from the start with one BLAS thread; the first run's files kept unread. No PR AUC seen.
- **Note 2026-12-05 15:55 GMT-3:** with one BLAS thread E186 reproduces on every row and E187 differs on one (logistic,
  `pendigits_80nan`, 0.0004); E187 reproduced fully with the default threads, so its 78 cells are rerun that way. No
  PR AUC seen.
- **Correction 2026-12-05 16:12 GMT-3:** "E186 one, E187 the default" reads "the setting that reproduces each study's rows"; the
  studies' own thread settings were not checked.
- **Results (read once 2026-12-05 16:09 GMT-3; copied from the ticket's printout):** PR AUC(K) − PR AUC(missing) per
  variant, against E186's 14 calls: 14 of 14 repeat on E186's seeds, 13 of 14 on E187's (`credit-g_80nan` no
  difference), none opposite. Pooled K − missing: +0.0012 [−0.0006, +0.0030] and +0.0021 [−0.0005, +0.0048], no
  verdict. Beside: S − K +0.0028 (S) on E186's seeds, −0.0018 (K) on E187's, both fragile; naive below missing on both.
  After the read, descriptive: K called better on 4 and 5 of 7 variants at 80nan by PR AUC, none by macro-F1.
- **Conclusion:** whether to fill or leave the gaps for a forest depends on the table under PR AUC too, the same way;
  pooled there is no verdict, so this is not "filling helps". No default or ADR change. The read used E186's
  one-BLAS-thread files and E187's default-thread files, chosen by the macro-F1 check alone.
- **Sources:** [imputation-protocol/93](tickets/imputation-protocol/93-sliced-utility-prauc.md);
  `scripts/experiments/sliced_utility_prauc.py`.
- **Decision 2026-12-07 21:24 GMT-3:** the user classes E206 complete ("Completo"): the one-BLAS-thread rerun came before any PR AUC was seen and left the rule unchanged.

### E207 · Under MNAR, by downstream PR AUC, is TRIDENT's fill ahead of TabPFN's on fresh seeds? (pre-registered 2026-12-05 17:48 GMT-3)

- **Status:** done 2026-12-06 01:31 GMT-3. No verdict.
- **Hypothesis:** a question. E205 had no verdict under MNAR (TRIDENT A − TabPFN +0.0044 [−0.0016, +0.0104], 60 pairs);
  does a call appear on three new seeds?
- **Scenarios:** E147's four MNAR variants (`spambase`, `vehicle`, `biodeg`, `kc2` at `probit_60nan`), seeds
  1717/8484/9595, five folds; E145's arms A and B retrained on medusa1 (24 cells; B only because the `trident` group
  needs its ledger), then the `trident` and `tabpfn` groups of `imputer_utility.run` (24 units), all on medusa1.
- **Measures and decision rule:** PR AUC (complete protocol, mean of logistic regression and the MLP), TRIDENT A −
  TabPFN over E207's 60 (variant, seed, fold) pairs alone, the project's rule: higher, lower or no verdict; no margin,
  so no verdict is not "equal". Never pooled with E205. Beside: macro-F1, own-rows PR AUC, per-variant means, levels.
  Checks: 24 units, 25 rows per (variant, seed), PR AUC finite.
- **Note 2026-12-06 00:51 GMT-3:** the four cell lanes oversubscribed medusa1's 64 cores and the cells stalled after
  decoding (one fold in five hours); four finished cells kept, the unfinished four set aside unread, the remaining 20
  rerun with 12 OpenMP/BLAS threads per cell. Design and rule unchanged.
- **Note 2026-12-06 01:30 GMT-3:** rerun done 00:51–01:29, none failed; `--check` passed (24/24 units, 25 rows per
  pair, PR AUC finite). After the read, the uncapped run's 12 set-aside fold ledgers equal the capped rerun's byte for
  byte, so the thread setting did not change the fills.
- **Results:** TRIDENT A − TabPFN by PR AUC under MNAR −0.0027 [−0.0079, +0.0024], seeds −0.0007, −0.0046, −0.0029, 60
  pairs: no verdict. E205's +0.0044 [−0.0016, +0.0104] not pooled. Beside: macro-F1 +0.0029, own-rows PR AUC −0.0036,
  both no verdict; per variant `kc2` +0.0200, the other three negative (descriptive).
- **Conclusion:** under MNAR, TRIDENT's fill against TabPFN's by downstream PR AUC stays unsettled on six seeds (signs
  differ between E205 and E207); not "equal", no margin. No default or ADR change. Amended in execution only; complete
  or partial is the user's call.
- **Note 2026-12-06 01:33 GMT-3:** `cmp` confirms the 12 ledger pairs byte for byte; the 01:30 checks note was written
  after the read, the checks ran before it.
- **Sources:** [imputation-protocol/94](tickets/imputation-protocol/94-imputer-prauc-mnar-fresh.md);
  `scripts/experiments/imputer_prauc_mnar.py`.
- **Decision 2026-12-07 21:24 GMT-3:** the user classes E207 complete ("Completo"): the capped rerun's fills equal the uncapped run's byte for byte.

### E208 · By downstream PR AUC, does the deployable hybrid close the gap to TabPFN's fill that E205 found? (pre-registered 2026-12-06 12:46 GMT-3)

- **Status:** done 2026-12-06 21:56 GMT-3. Three calls: MCAR narrowed, not closed; MAR the gap stays; MNAR closed within the margin.
- **Hypothesis:** a question. E205 found TRIDENT's fill (arm A, K) lower than TabPFN's by downstream PR AUC under MCAR
  (−0.0078 [−0.0110, −0.0045]) and MAR (−0.0070 [−0.0102, −0.0038]), with no verdict under MNAR (E205 and E207). Does
  ADR 0031 decision 6's deployable hybrid (`table_tabpfn`: H and TabPFN v2 blended by E89's `table` rule, chosen on
  observed validation cells) close that gap?
- **Scenarios:** E147's 22 variants (12 MCAR; 6 `marf_60nan`; 4 `probit_60nan`), fresh seeds 5311/6823/7457, five
  folds. 66 H cells (`deployable_hybrid.train`, MLflow off, with the selection cells), 66 TabPFN refits
  (`hybrid_selection_rules.cells`), 66 downstream units (naive, H, tabpfn, table_tabpfn, truth; logistic regression
  and E146's MLP; `complete` and `own`), all on medusa1 (ADR 0035 by construction; the chain refuses any other host).
  Threads: 8 per H cell (4 lanes, 2 per card) and 4 per refit lane (one per card), recorded in `progress.log`; 4 per
  downstream lane (4 on the CPU), recorded in every downstream row and required by `--check` to be one setting on one
  host. `biodeg` is a confirmation table (nothing tuned); `biodeg_80nan` was in E82's `HARD` set on which E89 chose the
  rule.
- **Measures and decision rule:** per mechanism (180/90/60 pairs, three calls, never pooled with each other or with
  E205/E207), `table_tabpfn − tabpfn` by PR AUC, `complete` protocol, mean of the two learners, paired by (variant,
  seed, fold), the project's rule: higher, lower or no verdict. Also non-inferiority at margin 0.005 (the lower end
  above −0.005), a margin chosen after E205's −0.0078 had been read. Synthetic MAR and MNAR lie outside decision 6's
  scope, and their calls do not extend it. Beside, no call:
  - H − tabpfn and table_tabpfn − H;
  - macro-F1 and own-rows PR AUC;
  - per-variant means and levels;
  - the chosen weights and picks;
  - per mechanism, the number of pairs where the rule took TabPFN whole (difference 0 by construction), with the
    primary on the other pairs.

  Checks before the read:
  - `--check`: 66 units, 100 rows each, finite scores, weights on the grid, pair counts, one host and one set thread
    setting;
  - `--repro`, which the chain runs on one fold per mechanism (`spambase_40nan`, `credit-g_marf_60nan`,
    `spambase_probit_60nan`, seed 5311, fold 1). A miss is a deviation, not a stop.
- **Sources:** [imputation-protocol/95](tickets/imputation-protocol/95-hybrid-utility-prauc.md);
  `scripts/experiments/hybrid_utility_cells.py`, `hybrid_utility.py`, `hybrid_utility_prauc.py`.
- **Note 2026-12-06 13:34 GMT-3:** smoke passed (`--check` exit 0, repro 3/3); H cells 4.7 to 19 min, refits 1 to 14.5 min; projection about 5 to 7 h; the full chain waits for the user's go.
- **Note 2026-12-06 18:05 GMT-3:** full chain launched 17:55 GMT-3 on the user's "Lançar agora"; medusa1 card 0 11.4 GB (E210's last seed-13 cell), card 1 free, load 0.24.
- **Note 2026-12-06 21:55 GMT-3 (checks, no score):** chain ended 21:47 GMT-3 (3 h 52 min), 66/66 CSVs, 0 failed; `--check` passed (exit 0; pairs 180/90/60; one host, one thread setting); `--repro` 3 of 3 folds reproduce exactly; 66/66 H logs with `CELL_DONE`, 66/66 refits with `DONE`, no traceback; code unchanged since 861a2d6. Printouts in the ticket.
- **Results:** read once 2026-12-06 21:56 GMT-3. `table_tabpfn − tabpfn` by PR AUC (complete, mean of the two learners):
  MCAR −0.0027 [−0.0046, −0.0009] (180 pairs; lower, does not lose: narrowed, not closed; TabPFN whole on 48 pairs, the
  other 132 −0.0037 [−0.0062, −0.0012], beside); MAR −0.0032 [−0.0055, −0.0009] (90; lower, the gap stays); MNAR
  +0.0018 [−0.0017, +0.0052] (60; no verdict, closed within the margin). MAR and MNAR outside ADR 0031 decision 6's
  scope. MCAR and MAR differ by a hair (lower ends 0.0004 inside and 0.0005 outside the margin), not by mechanism.
  Beside: H − tabpfn lower on all three (−0.0110, −0.0064, −0.0067); the blend above H on all three; own-rows PR AUC
  −0.0029 (lower), −0.0033 and −0.0032 (no verdict), all three lower ends below −0.005. Largest negative MCAR
  per-variant means `spambase_80nan` −0.0214 and `spambase_60nan` −0.0069 (outside decision 6's named list), descriptive.
- **Conclusion:** the hybrid is lower than TabPFN's fill under MCAR by less than the margin, partly through folds where
  it is TabPFN; lower under synthetic MAR with a loss of the margin not ruled out; within the margin under synthetic
  MNAR. Margin fixed after E205; H, not K; never pooled with E205/E207. No default or ADR change; complete or partial
  is the user's call.
- **Decision 2026-12-07 21:24 GMT-3:** the user classes E208 complete ("Completo"): run as registered; the margin's timing (fixed after E205, before E208) stays as written. ADR 0031 decision 6 left untouched, no note added (the user: "Manter sem tocar na ADR").

### E209 · Where on categorical columns does the default decoder lose, on kr-vs-kp and credit-g? (pre-registered 2026-12-06 12:46 GMT-3)

- **Status:** done 2026-12-06 18:05 GMT-3. Descriptive, no call.
- **Hypothesis:** a question, extending E61. E61 split K's deficit to TabPFN by column and found no column stuck at
  the marginal. Here the question is where, on the categorical cells of the two development tables, the decoder errs
  more than each other imputer. The cells are split by class within a column (the training-fold mode against the
  rest), by cardinality on `credit-g`, and by how far the other features determine the column. The read describes;
  it opens or closes nothing.
- **Scenarios:**
  - `kr-vs-kp` (36 categorical) and `credit-g` (13 categorical, 7 numerical) at 20–80nan, seeds 101/202/303, five
    folds: 24 units, gorgona8 CPU only, offline.
  - Fills:
    - the decoder: E184's K-arm ledgers, the run's headline (K at 20nan, KC at 40–80nan);
    - TabPFN and missForest: E174's per-cell files, joined by (row, column);
    - mean_mode, knn5, knn10, hgb, lgbm, condexp, softimpute and ice: refitted per fold, as `metric_panel` does.
  - Determinedness: for each column of the complete table, the 5-fold accuracy of a fixed HGB classifier minus the
    mode share. This is an oracle property of the table.
  - Beside: E188's KR ledgers (seeds 2718/6464/7272, 40–80nan), the calibrated against the uncalibrated fills of one
    model. Never pooled.
  - BLAS threads (T) and the lightgbm pool (P): chosen by the gate in a smoke (T = 1, 2, 32; P = 4, or 8 if lgbm
    misses under every T), never by results. Four lanes with explicit threads, one lane if T = 32. `STOP` file
    between units.
- **Measures and decision rule:** for each variant, the decoder's error rate on induced categorical cells minus each
  method's, pooled over seeds and folds:
  - by majority against rare class;
  - by cardinality (`credit-g`);
  - by determinedness tertile;
  - the share of cells filled with the mode;
  - decoder − TabPFN per seed.

  No verdict, no interval, no threshold. Gates (tolerance 1e-5; a drift that is not a number is a miss):
  - the ledger's fold score must equal the run's headline, or the read is refused;
  - each refit must equal the run's logged baseline score, or the method is dropped from that table;
  - E174's cell sets must equal the ledger's, or the unit stops;
  - a missing, short or cut unit refuses the read (each unit writes its rows file, then its gate file, both renamed
    into place);
  - mixed thread settings across the run units refuse the read;
  - on the beside read, a calibrated or uncalibrated miss drops only that table's beside lines.

  `--tally` loads and refuses everything before printing anything. Any later proposal needs its own
  pre-registration.
- **Sources:** [imputation-protocol/96](tickets/imputation-protocol/96-categorical-strata.md);
  `scripts/experiments/categorical_strata.py`; E61 ([16](tickets/imputation-protocol/16-categorical-deficit.md)).
- **Note 2026-12-06 13:34 GMT-3:** smoke chose T = 1, P = 4 (every gate passes at T = 1 and 2; the T = 32 unit stalled the CPU beside E210 and was stopped, which cannot change the choice); lanes launched.
- **Results:** read once 2026-12-06 18:02 GMT-3; checks passed (ICE dropped from `credit-g` by the gate). The decoder
  fills the training mode more often than the truth (`kr-vs-kp` 0.83 to 0.97 against 0.81; `credit-g` 0.75 to 0.95
  against 0.58–0.59), so it errs little on majority cells and much on rare ones; TabPFN leans to the mode as much
  (`kr-vs-kp` 40–80nan) or more (`credit-g` 20–60nan); hgb, lgbm and knn5 lean less. Against TabPFN: behind on rare
  cells of `kr-vs-kp` at 40–80nan (+0.011, +0.005, +0.040), behind on majority cells of `credit-g` at 20–60nan (+0.029,
  +0.040, +0.036), ahead on rare cells at 20nan on both tables. The top determinedness tertile carries the largest
  deficit at 60–80nan, an axis confounded with class balance. Calibration (E188's runs, beside) moves errors from
  majority to rare cells on every seed.
- **Conclusion:** where the errors sit, not why. E61's "no target" stands; no lever proposed; no default or ADR change.
  Incidents in execution (T = 32 smoke stopped, a duplicate lane stopped before writing, byte-equal rows), none with a
  score seen; complete or partial is the user's call.
- **Correction 2026-12-06 18:09 GMT-3** (to the Outcome of 18:05 and its log, Index and TASKS lines; the commit message of cb0b44e is
  left as pushed):
  1. On `kr-vs-kp` the decoder is behind TabPFN on rare cells at **40 and 80nan** (+0.011, seeds +0.009/+0.015/+0.008;
     +0.040, seeds +0.019/+0.040/+0.062). At 60nan the row reads +0.005 with seeds +0.018/−0.010/+0.008, which changes
     sign across seeds and is not a direction, as `credit-g_60nan` rare was treated. "40 to 80nan" was wrong.
  2. The sentence on hgb, lgbm and knn5 was too broad. As printed: on `kr-vs-kp` at 20nan all three fill the training
     mode more often than the decoder (0.84, 0.84, 0.85 against 0.83), and knn5 equals it at 40nan (0.88). "More error
     on majority cells and less on rare ones than the decoder" holds for hgb and lgbm on `kr-vs-kp` at 40 to 80nan and on
     `credit-g` at every level; for knn5 only on `kr-vs-kp_80nan` and `credit-g` at 60 and 80nan; elsewhere knn5 errs
     more than the decoder on both strata.
- **Decision 2026-12-07 21:24 GMT-3:** the user classes E209 complete ("Completo"): as a descriptive study; the incidents saw no score.

### E210 · On the wide development table `gas-drift`, where does the imputation default stand against TabPFN v2? (pre-registered 2026-12-06 12:46 GMT-3)

- **Status:** done 2026-12-07 07:57 GMT-3, decoder ahead (4 of 4 better). Follow-up of T67/T68. On the user's go of 2026-12-06: `gas-drift` only (not `nomao`), with medusa1 used as well.
  Ticket [imputation-protocol/97](tickets/imputation-protocol/97-wide-table-tabpfn.md).
- **Hypothesis:** a question. E190 put the default ahead of the bar at all four levels and ahead of the logged strong tier at 40 to 80nan on
  `gas-drift`, but left out TabPFN v2, ADR 0028's offline member of the strong tier. Where does the default stand against it?
  This is **not** a study past TabPFN's context: each fold trains on 9,726 rows and has at most about 7,861 observed rows per column,
  under `CONTEXT_ROWS = 10_000`, so the cap never binds. E190's ticket wording "over its 10,000-row limit" is corrected in ticket 97.
- **Scenarios:**
  - `gas-drift_20nan` to `_80nan` (MCAR), seeds 42/7/13, five folds, induced cells.
  - Decoder = the default's output (`KC` at 40 to 80nan, `K` at 20nan).
  - TabPFN v2 as ADR 0028 pins it, on the folds `recompute_folds` rebuilds. Each fold also logs the mean/mode fill on the same cells,
    for the cell check.
  - Each pair on one machine (ADR 0035):
    - seeds 42 and 7: E190's runs against TabPFN on gorgona8 (one lane, 3090 Ti, 4 threads);
    - seed 13: moved whole to medusa1. The default's four cells are rerun there with E190's runner (tag
      `wide-table-tabpfn-2026-12-06`, host `medusa`; two queues, one per card, 8 threads against E190's 2). TabPFN then runs one lane
      per card after each card's queue, and does not start on a card whose queue logged a failed cell.
  - E190's seed-13 runs are not used.
  - Smoke of 2026-12-06 (seed 999, one 20nan fold, 3090 Ti alone): fit 1101 s, predict and score 1829 s, GPU memory peaking at 23.4 GB of 24.5 GB.
- **Measures and decision rule:**
  - **Per variant:** decoder − TabPFN on the induced `impute_score`, 15 (seed, fold) pairs, by `report_common.verdict`, with an equivalence
    margin of 1% of TabPFN's mean (E176's rule).
  - **Study call:** "decoder ahead" with better on at least 3 of 4 and worse on none; "TabPFN ahead" with worse on at least 3 and better on
    none; mixed otherwise.
  - **Beside, no call:** `rmse_num_z` and `mae_num_z`; decoder − strong tier with TabPFN in it; TabPFN − `strong_live`; fit seconds.
  - **Checks before the read (`--check`, no score):**
    - one run and one TabPFN file of five folds per pair;
    - the readout is `K` at 20nan and `KC` above and equals the headline; `DECODE_CHECKPOINT` is `induced`, and `DECODE_CALIBRATION` is
      `none` at 20nan and `gaps` above;
    - the store holds exactly one `FINISHED` non-mirror parent per pair under its tag, with the pair's host;
    - `recompute_folds(naive_only)` reproduces each run's mean/mode `rmse_num_z` within 1e-9, and so does the TabPFN pass's own mean/mode
      column;
    - sidecars name the pair's machine and a GPU;
    - the medusa1 files match their `SHA256SUMS`;
    - seed 13's configuration equals E190's on shared keys.
  - Run before any launch on 2026-12-06 at 12:38 GMT-3 with no score printed: every check for seeds 42 and 7 passed.
  - No default or ADR change in any case.
  - Seen before the ticket: E190's whole outcome (the decoder's half of seeds 42 and 7) and E176/E177. TabPFN has never been scored on
    `gas-drift` on a study seed. The seed-999 smoke fold computed its scores on one 20nan fold; whether anyone looked at them:
    no one: the smoke printed only clocks and memory, and its scores were discarded unprinted.
- **Sources:** [imputation-protocol/97](tickets/imputation-protocol/97-wide-table-tabpfn.md);
  `scripts/experiments/wide_tabpfn_run.py`, `scripts/experiments/wide_tabpfn_report.py`; E190's state
  `/scratch2/diogoneiss/trident-2026-11-25-wide-standing`; E210's state `/scratch2/diogoneiss/trident-2026-12-06-wide-tabpfn` (gorgona8)
  and `/scratch/diogoneiss/trident-2026-12-06-wide-tabpfn` (medusa1).
- **Note 2026-12-06 13:34 GMT-3:** launched 12:46 (gorgona8 lane 1) and 12:47 (medusa1 queues); readings in the ticket; two RUNNING parents with host `medusa` in the leader's store.
- **Note 2026-12-06 18:05 GMT-3:** seed 13's four cells done 15:22–17:55 GMT-3, none failed; a waiter script (`tabpfn_wait.sh`) starts the seed-13 TabPFN lanes once E208's GPU stages end, in place of the ticket's wait command. `gas-drift_20nan` s42 done on gorgona8 in 15,287 s.
- **Note 2026-12-07 07:54 GMT-3 (checks, no score):** all twelve TabPFN pairs done (medusa1 seed 13 at 21:51–00:53, gorgona8 seeds 42/7 by 07:49), none failed or resumed; medusa1 files copied by `SHA256SUMS` (104, verified); `--check` exit 0, `CHECKS: 0 problem(s)`; code unchanged since 861a2d6. Details in the ticket.
- **Results:** read once 2026-12-07 07:57 GMT-3. Decoder − TabPFN v2, induced `impute_score`, 15 fold pairs each: 20nan
  −0.0417 [−0.0514, −0.0320], 40nan −0.0400 [−0.0516, −0.0284], 60nan −0.0421 [−0.0489, −0.0354], 80nan −0.0530
  [−0.0571, −0.0489], all better, every seed negative: **decoder ahead** (study rule chosen by the agent). Beside:
  `rmse_num_z` agrees; `mae_num_z` worse at 20–60nan (+0.0131, +0.0123, +0.0083), better at 80nan; against the strong
  tier with TabPFN no difference at 20nan, better at 40–80nan (thread settings mixed).
- **Conclusion:** on `gas-drift` under MCAR the default is better than TabPFN v2 at all four levels; at 40–80nan
  that extends its lead over the logged strong tier, at 20nan there was no such lead (only better than TabPFN), and
  TabPFN is itself behind the strong tier at 20–60nan. The decoder is worse than TabPFN by `mae_num_z` at 20–60nan
  (beside, no call; the primary tracks `rmse_num_z`). One development table, three seeds on two machines;
  nothing on `nomao` or past TabPFN's context. No default or ADR change; complete or partial is the user's call.
- **Decision 2026-12-07 21:24 GMT-3:** the user classes E210 complete ("Completo"): for `gas-drift` under MCAR, the question asked; T68's row-cap question stays open.

### E211 · Do E201's losses of the deployable hybrid to TabPFN on categorical tables repeat on fresh seeds? (pre-registered 2026-12-07 21:56 GMT-3)

- **Status:** done 2026-12-08 01:09 GMT-3. Repeats. On the user's go of 2026-12-07 ("Híbrido nas categóricas"). T83.
- **Hypothesis:** a question. E201 found ADR 0031 decision 6's `table_tabpfn` worse than TabPFN on 3 of 48 variants,
  all on mostly categorical tables (`tic-tac-toe_20nan`, `cmc_80nan`, `splice_20nan`); does that repeat on fresh seeds?
  The tables were chosen after seeing E201.
- **Scenarios:** `tic-tac-toe`, `splice`, `cmc` (confirmation, primary) and `kr-vs-kp` (development, beside) at
  20–80nan, seeds 5741/3325/4470, five folds; E201's unit unchanged (H run, TabPFN v2 and missForest refits), 48 units,
  medusa1 only, both cards.
- **Measures and decision rule:** E201's per-variant verdicts on induced `impute_score` (15 fold pairs, margin 1% of
  the opponent's mean). On the 12 confirmation variants: **repeats** if `table_tabpfn` is worse than TabPFN on 2 or
  more; **does not repeat** if worse than TabPFN on none and worse than H on none ("not confirmed", no margin claim);
  **not settled** otherwise. The rule is the agent's. Beside, no call: E201's three variants, `kr-vs-kp`, E201's
  secondary pairs, the untuned bar. Never pooled with E201; no change to decision 6 without the user.
- **Sources:** [imputation-protocol/98](tickets/imputation-protocol/98-categorical-hybrid.md);
  `scripts/experiments/categorical_hybrid.py`, `scripts/experiments/new_tables_hybrid.py`.
- **Note 2026-12-07 22:53 GMT-3:** smoke passed (seed 999; H alone 11 and 21 min, offline 5.5 and 13 min; smoke tag in the leader's store; E201's directory unchanged); full study launched 22:53 on medusa1, 10 queues and 4 offline lanes; about 3 h projected.
- **Note 2026-12-08 01:04 GMT-3 (checks, no score):** 48/48 units done 01:00:55 (2 h 12 min), no failure or traceback; one finished run and offline cells per unit; 48 parent runs in the leader's store. Printout in the ticket.
- **Results:** read once 2026-12-08 01:07 GMT-3. On the 12 confirmation variants `table_tabpfn` is worse than TabPFN on 4
  (`tic-tac-toe_60nan` +0.0270, `tic-tac-toe_80nan` +0.0180, `splice_20nan` +0.0095, `cmc_60nan` +0.0120; only the first
  beyond 1% of TabPFN's mean) and worse than H on none: **repeats**. Of E201's three only `splice_20nan` is worse again.
  Against TabPFN better 0 / equivalent 3 / no verdict 5 / worse 4; against H better 9 / worse 0; H worse than TabPFN on
  9. Beside: `kr-vs-kp` 0 worse than TabPFN. Without any one table 2 or 3 losses remain.
- **Conclusion:** on `tic-tac-toe`, `splice` and `cmc` the hybrid improves on H but stays behind TabPFN on fresh seeds,
  by small amounts except `tic-tac-toe_60nan`; E201's losses there are not one seed set's accident. The design does not
  separate categorical tables from tables never developed on (`kr-vs-kp` shows no loss). Never pooled with E201. No
  default or ADR change; narrowing ADR 0031 decision 6 and complete or partial are the user's.
- **Correction 2026-12-08 01:11 GMT-3:** (1) `kr-vs-kp` is not "the most categorical": `tic-tac-toe` 9/9, `splice` 60/60, `kr-vs-kp` 36/36, `cmc` 7/9 categorical; only its development role separates it. (2) Against H: better on 9, no verdict on 3, worse on none (not "wherever they differ"). (3) The exact zeros are zero on every fold as printed; the TabPFN-whole pick was not checked. (4) `cmc_60nan` is the thinnest loss (lower end +0.0017); without it 3 of 12 remain.
- **Decision 2026-12-08 08:45 GMT-3:** the user classes E211 complete ("Completo"); ADR 0031 decision 6 stays silent on it ("Manter calada", asked after the read, with the option of a dated limits line citing E201 and E211; decision 6's scope never included these three tables).

### E212 · Does a Huber numerical loss close the decoder's absolute-error gap to missForest on `gas-drift`? (pre-registered 2026-12-08 14:05 GMT-3)

- **Status:** supported (read once 2026-12-09 02:00 GMT-3); pre-registered 2026-12-08 14:05 GMT-3 on the user's go of 2026-12-08 ("1. Loss Huber no gas-drift,
  ..."; "vá"). T84. Ticket [imputation-protocol/99](tickets/imputation-protocol/99-wide-huber.md).
- **Hypothesis:** on `gas-drift` the decoder's absolute-error gap to missForest at 20 to 60nan (E190) comes from the
  squared-error loss; training the numerical heads on twice the Huber loss at delta 0.036 lowers `mae_num_z` without
  raising `impute_score`.
- **Scenarios:** arms `K` (defaults) and `HU` (`--decode_huber_delta 0.036`, new flag, default 0.0 = the squared error)
  on `gas-drift_20nan`, `_40nan`, `_60nan` (MCAR), fresh seeds 7346/3918/5207, five folds: 18 runs, tag
  `experiment = wide-huber-2026-12-08`. A unit (variant, seed) runs K then HU in one queue on one machine (ADR 0035);
  gorgona8 20 and 40nan of seed 7346, medusa1 the other seven units. Delta by a rule written before computing it: the
  median `|fill - truth|` of E190's induced numerical cells at 20 to 60nan (0.03589), two figures. Smoke first (seeds
  9901/9902, five decode epochs, own tag, no score).
- **Measures and decision rule:** induced cells, headline output. Per variant HU − K on `mae_num_z` and `impute_score`,
  15 fold pairs, `report_common.verdict`, margin 1% of K's mean. Supported: better by `mae_num_z` on 2 or 3 of 3 and
  worse by `impute_score` on none; trades: better on 2 or 3 and worse by `impute_score` on at least one; refuted:
  better on none; mixed otherwise. Beside, no call: HU and K against missForest by `mae_num_z`, `rmse_num_z`,
  uncalibrated and masked readouts, wall time, checkpoint epochs. 80nan outside. Never pooled with or differenced
  against E190 or E210. The rule is mine. No default change and no ADR either way.
- **2026-12-08 17:12 GMT-3, smoke done (no score):** four parents `FINISHED` with mirrors, tag 0.0 on K and 0.036 on
  HU, `baseline_cache = on`, HU's first-epoch decode loss differs from K's on both seeds, peak 22,735 MiB for two
  cells on a 5090, K 2.30/2.45 h and HU 0.46/0.46 h (HU read K's cached baselines: 10 to 12 s against 1340 to 1446 s
  per fold). Projection about 10.6 h on medusa1 (four queues, longest two units) and 7.5 h on gorgona8: launch.
  Details in the ticket.
- **2026-12-08 17:21 GMT-3, launched:** report checks and column names verified on the smoke (no score); six queues from 17:21
  GMT-3, gorgona8 two (seed 7346 at 20 and 40nan), medusa1 four (two per card, the other seven units). Projection
  about 10.6 h.
- **2026-12-08 18:30 GMT-3:** gorgona8's two cells passed fold 1 (about 68 min each) with a peak of 22,085 MiB of 24,564; no
  failure. Its unit projects to about 8 h. (Moved here 2026-12-09 from the end of E213's entry, where it was misplaced.)
- **2026-12-09 01:59 GMT-3, all 18 cells done, checks before the read (no score):** gorgona8's last cell 01:27, medusa1's
  01:56 GMT-3, no `FAILED`; 18 parents `FINISHED` with one mirror each, none `RUNNING`, tag 0.0 on K and 0.036 on HU,
  hosts as designed, `baseline_cache = on` on all 18; missForest column HU = K in all 9 units; K and HU differ only in
  `DECODE_HUBER_DELTA`; every read column present with five values (20nan has no separate uncalibrated columns, its
  headline being uncalibrated); `--checks` passed. gorgona8's runs carry commits 421f7e2 (K) and 39f962f (HU), docs
  only after 43c1a31 (`git diff 43c1a31 HEAD -- src train.py main.py opt.py` empty). Details in the ticket.
- **Results (read once 2026-12-09 02:00 GMT-3, `wide_huber_report.py`, printout unedited in the ticket):** per level, HU − K
  over 15 fold pairs, induced cells:

  | variant | `mae_num_z` HU − K [95% CI] | call | `impute_score` HU − K [95% CI] | call |
  |---|---|---|---|---|
  | `gas-drift_20nan` | −0.0094 [−0.0114, −0.0075] | better | +0.0054 [−0.0049, +0.0157] | none |
  | `gas-drift_40nan` | −0.0107 [−0.0128, −0.0086] | better | +0.0027 [−0.0031, +0.0085] | none |
  | `gas-drift_60nan` | −0.0127 [−0.0135, −0.0119] | better | −0.0019 [−0.0062, +0.0023] | none |

  Every seed agrees in sign on `mae_num_z` at every level. Beside, no call: masked cells and uncalibrated readouts move
  like the headline; against missForest by `mae_num_z` HU is still behind at 20nan (+0.0069) and 40nan (+0.0052) and
  ahead at 60nan (−0.0086), K behind at all three; wall time not comparable (HU read K's cached baselines).
- **Conclusion (2026-12-09 02:01 GMT-3): supported**, better by `mae_num_z` on 3 of 3 and worse by `impute_score` on
  none. "No squared-error cost" is not shown as equivalence: the three `impute_score` calls are `none`, and two of three
  seeds are positive at 20 and 40nan, so a cost there is not excluded. The delta came from this development table's
  E190 cells. No default change, no ADR change, no backfill applied. Next step for the user to decide: HU on `nomao`
  (confirmation) under its own pre-registration.
- **Correction, 2026-12-09 02:03 GMT-3 (ticket):** gorgona8's commits after 43c1a31 also add E213's
  `hybrid_pick_diagnostic.py` (imported by nothing in training), not only docs; nothing under `src`, `train.py`,
  `main.py` or `opt.py` changed. A `nomao` confirmation keeps delta 0.036: re-deriving it on `nomao`'s cells would
  choose on a confirmation table (ADR 0026 decision 2).

### E213 · Where does the deployable hybrid lose to TabPFN: the validation pick, the rule's objective, or neither? (pre-registered 2026-12-08 17:26 GMT-3)

- **Status:** done, descriptive (read once 2026-12-08 18:19 GMT-3); pre-registered 2026-12-08 17:26 GMT-3 on the user's go of 2026-12-08 ("2. Diagnóstico do
  híbrido"; "vá"). T85. Ticket [imputation-protocol/100](tickets/imputation-protocol/100-hybrid-pick-diagnostic.md).
  Descriptive: E174, E201 and E211 were already read.
- **Question:** where `table_tabpfn` (ADR 0031 decision 6) lost to TabPFN (E174 `credit-g_80nan`; E201 `tic-tac-toe_20nan`,
  `cmc_80nan`, `splice_20nan`; E211 `tic-tac-toe_60nan`, `tic-tac-toe_80nan`, `splice_20nan`, `cmc_60nan`), does the
  loss come from the validation cells (the rule on test cells would choose otherwise), from the rule's objective
  against `impute_score`, or from neither?
- **Scenarios:** no training; the three studies' offline cells (78, 144, 48 units, five folds). Per fold: a, the rule
  on validation cells; b, the rule on test cells; c, the best of 10 (weight, pick) by `impute_score` on test.
- **Measures:** `a − tabpfn = (a − b) + (b − c) + (c − tabpfn)` per variant (mean of 15 folds), `a − b` split by kind;
  pick and weight agreement of a and b, ties, validation margin and count, each side's validation-minus-test accuracy.
  Every variant as the base rate. Three blocks, no totals across studies; no call, no rule, no search on the
  confirmation tables; any rule drawn from it needs its own pre-registration and the user's go.
- **Results (read once 2026-12-08 18:19 GMT-3, 142ff3e; checks: counts 78/144/48, H and TabPFN reproduced exactly,
  `table_tabpfn` equal to `both_sides` to 0.00e+00):** `b − c` +0.0000 on every loss, at most +0.0009 anywhere.
  Headroom `c − tabpfn` on the losses −0.0014 (E174), −0.0011 (E201), −0.0002 (E211), against −0.0288, −0.0084,
  −0.0045 on the rest. `a − b` +0.0081/+0.0105/+0.0169 on the losses, +0.0064/+0.0049/+0.0070 on the rest (an upper
  bound: b is fitted on its own cells). On `tic-tac-toe` and `splice` all of `a − b` is the categorical pick, on `cmc`
  most; `credit-g_80nan` about half and half. On the losses b picked the model on 0/15, 6/45, 0/60 folds, a on 5, 18,
  26; median validation margins a few cells; ties 0 to 2 per variant. In the rest a picked the model on 66/44/39 folds
  against b's 59/29/34.
- **Conclusion:** descriptive, no call. The hybrid loses to TabPFN where TabPFN is already about the best of the rule's
  choices on test, so the pick from validation cells (on categorical tables, the categorical pick on a margin of a
  few cells) costs with nothing to gain; the rule's objective agrees with the score. Noise and a lean toward the model
  on validation cells are not separated by this design; H's checkpoint being chosen on the same validation rows (by
  decode loss on a fixed validation mask; corrected 2026-12-08, see below) is a candidate mechanism, untested. No rule proposed, no ADR change. Sources: ticket
  [imputation-protocol/100](tickets/imputation-protocol/100-hybrid-pick-diagnostic.md), `hybrid_pick_diagnostic.py`.
- **Correction, 2026-12-08 (ticket):** H in these studies runs with `decode_checkpoint="loss"` and
  `decode_calibration="none"` (`deployable_hybrid.train`), not ADR 0015's checkpoint with calibration as the ticket's
  Outcome first said; the candidate mechanism is the loss checkpoint on a fixed validation mask over the same rows.
  "Noisy pick" dropped from the conclusion (noise and bias are not separated).

### E215 · Does the Huber loss's absolute-error gain on `gas-drift` hold on H, the deployable readout? (pre-registered 2026-12-09 15:25 GMT-3)

- **Status:** done 2026-12-10 (read once 14:35 GMT-3), supported; pre-registered 2026-12-09 15:25 GMT-3 on the user's go of 2026-12-09 ("quero replicar os experimentos
  relevantes anteriores em H", "concordo com tudo, va"). T86. Step 1a of the plan
  [2026-12-09-h-replication](plans/2026-12-09-h-replication.md). Ticket
  [imputation-protocol/102](tickets/imputation-protocol/102-wide-huber-h.md).
- **Hypothesis:** E212's reading (Huber loss better by `mae_num_z` at 20 to 60nan on `gas-drift`, no call on
  `impute_score`), made on the oracle readouts K and KC, holds at H: the epoch of the lowest validation loss, no
  calibration.
- **Scenarios:** arms `SQ` (default loss; E212's arm K renamed) and `HU` (`--decode_huber_delta 0.036`), every cell
  with `--decode_checkpoint loss --decode_calibration none --score_induced_checkpoint --score_calibrated`, on
  E212's variants (`gas-drift` 20/40/60nan), seeds (7346/3918/5207), units and machines: 18 runs, tag
  `experiment = wide-huber-h-2026-12-09`. A second readout of E212's trainings (decode patience 0, same seeds and
  machines), not a replication. Baselines from E212's cache; `src/` frozen on both machines. Smoke on medusa1
  (seeds 9901/9902, five decode epochs, own tag, no score); gorgona8's queues start with it.
- **Measures and decision rule:** induced cells at H. Per variant HU − SQ on `mae_num_z` and `impute_score`, 15 fold
  pairs, `report_common.verdict`, margin 1% of SQ's mean. Supported: better by `mae_num_z` on at least 2 of 3 and
  worse by `impute_score` on none; trades: better on at least 2 and worse by `impute_score` on at least one;
  refuted: better on none; mixed otherwise. Beside, no call: the contrast at K and KC, each arm's H − K and H − KC,
  each arm at H against the bar and missForest, masked cells, epochs, wall time. A gate prints, as counts and with
  no score, whether each cell's epochs, K, KC and baselines equal E212's run; failing it leaves the study standing
  on its own runs. HU's loss checkpoint is picked on the Huber validation loss, so the contrast moves the selector
  too. Never pooled with E212, E190 or E210. The rule is E212's on another readout. No default change and no ADR
  either way.
- **2026-12-09 15:30 GMT-3, launched (no score).** Pre-registration at f028729. gorgona8: `--todo` listed the two seed-7346
  units (SQ then HU at 20nan in queue 1, at 40nan in queue 2); two queues started 15:26:59 GMT-3 on its 3090 Ti, 15
  threads each, state `/scratch2/diogoneiss/trident-2026-12-09-wide-huber-h`. medusa1: pulled f028729
  (`git diff --stat 43c1a31 HEAD -- src train.py main.py opt.py` empty there too), `--selftest` passed, and the smoke's
  four cells started 15:27 GMT-3 by direct command from `bash -l`, two per card, state
  `/scratch/diogoneiss/e215-smoke`, tracking URI the leader's tunnel. In the store at 15:28 GMT-3: two parents under
  `wide-huber-h-2026-12-09` (arm SQ, host gorgona8) and four under the smoke's tag (two SQ, two HU, host medusa),
  all `RUNNING`, every one with parameters `DECODE_CHECKPOINT = loss` and `DECODE_CALIBRATION = none`, the tags
  `decode_checkpoint = loss`, `decode_calibration = none` and `baseline_cache = on`, and `DECODE_HUBER_DELTA` 0.0 on
  SQ and 0.036 on HU. `src/` is frozen on both machines until the study ends. medusa1's four queues wait for the
  smoke's checks.
- **2026-12-09 15:39 GMT-3, amendment before any cell finished (no score): the cache-miss check.** The ticket's "a first fold
  taking over 40 minutes" would misfire: a cached cell took 2.85 to 2.9 h on gorgona8 in E212, about 35 minutes a
  fold, and the CPU is busier today. A miss is read instead from `results/baseline_cache`: 96,820 files on each
  machine at 15:38 GMT-3; a count that grows is a miss. gorgona8's card memory is logged every 20 s to
  `<state>/gpu_mem.log` from 15:38 GMT-3 (5,107 MiB then, both cells in fold 1's pre-training).
- **2026-12-09 17:13 GMT-3, smoke done and medusa1 launched (no score).** The smoke's four cells ended 16:14 GMT-3, each with
  `CELL_DONE` and no traceback; four parents `FINISHED` under `wide-huber-h-smoke-2026-12-09`, each with its mirror.
  On medusa1: `--checks` exit 0 ("4 runs, five folds each, delta per arm SQ 0.0, HU 0.036; loss checkpoint and no
  calibration in every run"); every column the read uses is in the fold files by name (`induced_checkpoint/*`,
  `induced_checkpoint_calibrated/*`, `calibrated/*`, both epoch columns), 96 columns with no null; baselines read
  from the cache (`finetune_seconds` 12 to 13 s a fold). **`--gate` against E212's smoke
  (`/scratch/diogoneiss/e212-smoke`): 4 finished cells of 4, equal on 4 of 4 for the loss epoch, the induced epoch,
  K beside, K beside on the masked cells and every baseline column, exactly and within 1e-9.** So on medusa1 a
  rerun of a recorded cell reproduced it bit for bit at five decode epochs. The smoke is at 20nan, where E212's
  headline is uncalibrated: the KC comparison is untested until the first 40nan cell. medusa1's four queues started
  17:12:06 GMT-3 at f028729 (queues 1 and 3 on card 0, 2 and 4 on card 1, 8 threads each, state
  `/scratch/diogoneiss/trident-2026-12-09-wide-huber-h`), `--todo` listing its seven units. **Its cards were idle
  from 16:14 to 17:12 GMT-3**: my session was interrupted between the smoke's end and its checks. gorgona8 through
  17:13 GMT-3: both SQ cells in fold 4, about 33 minutes a fold; `results/baseline_cache` still 96,820 files (the
  cache is read); peak card memory 22,099 MiB of 24,564 through three folds' scoring, no out-of-memory, no
  `FAILED`. Unit suite, run at f028729 plus the uncommitted report of E216: 597 passed, 2 deselected.
- **2026-12-09 18:30 GMT-3, gate on the first two cells (no score).** gorgona8's two SQ cells ended 18:28 GMT-3 (3.0 h each);
  both HU cells started at once. `--gate` with `E212_STATE=/scratch2/diogoneiss/trident-2026-12-08-wide-huber`, exit
  0, stderr empty: 2 finished cells of 18; equal on 2 of 2 for the loss epoch, the induced epoch, K beside, K beside on
  the masked cells and every baseline column, and **KC beside equal on 1 of 1** (the 40nan cell, against E212's
  calibrated headline), exactly and within 1e-9. So KC logged beside an H run equals a default run's calibrated
  headline on this cell, the comparison the smoke could not test. Peak card memory 22,099 MiB, unchanged.
- **2026-12-10 00:01 GMT-3, done, gate passed (no score):** 18 cells done, 0 failed (last at 23:56); `--checks` exit 0;
  `--gate` against E212: epochs, K, masked cells and baselines equal on 18 of 18, KC on 12 of 12. Read in the morning.
- **Results (read once 2026-12-10 14:35 GMT-3 at 2332586, after E220's commit and ticket 106's freeze line;
  printout unedited in the ticket's Outcome):** HU − SQ at H by `mae_num_z` −0.0105, −0.0111, −0.0149 (20, 40, 60nan),
  all better; by `impute_score` +0.0049 (none), +0.0009 (none), −0.0053 (better). At K (20nan) and KC (40 and 60nan) the
  lines equal E212's primary lines, six of six.
- **Conclusion (14:38 GMT-3): supported**, 3 of 3 better, 0 worse. E212's reading holds at H. One experiment read twice,
  not a replication. "Worse on none" is weak at 20nan (+0.0049 against HU, interval wide). The expectation's "H − K
  small and positive in both arms" failed for HU. No ADR or default change; a Huber default is the user's.

### E216 · Does the default decoder at H, the deployable readout, beat the bar, tuned or not, on the twelve new OpenML tables? (pre-registered 2026-12-09 15:39 GMT-3)

- **Status:** done 2026-12-10 (read once 11:39 GMT-3): tables of E197 refuted, of E198 supported, of E200 mixed;
  pre-registered 2026-12-09 15:39 GMT-3 on the user's
  go of 2026-12-09 ("concordo com tudo, va"). T86, step 0c of the plan
  [2026-12-09-h-replication](plans/2026-12-09-h-replication.md). Ticket
  [imputation-protocol/103](tickets/imputation-protocol/103-new-tables-h.md).
- **Hypothesis:** the default decoder read at H (E201's 144 runs, seeds 7311/8039/7969) wins against the bar and
  the tuned bar on the twelve new OpenML tables by E197's rule.
- **Scenarios:** no training. The tuned bar (`baseline_budget_run.py`, unchanged) on E201's variants and seeds, 144
  files on the CPU, each seed on the machine its runs trained on. Three blocks, never one call: the tables of E197
  (12 variants), of E198 (12) and of E200 (24).
- **Measures and decision rule:** induced `impute_score` at H minus the bar's best and minus the tuned bar, 15 fold
  pairs, `report_common.verdict`, margin 1%. Win: better than both; loss: worse than either. Per block, the K
  study's thresholds (12: supported with at least 7 wins and at most 1 loss, refuted with at least 4 losses or at
  most 3 wins; 24: 13 and 3, 8 and 6). Already seen (ticket 90): H against the untuned bar, by set 4/1/7, 9/2/1 and
  18/1/5 (better / no call / worse), so E197's block is forced to "refuted" and E200's cannot be "supported".
  Beside, no call: the strong tier, the weak tier tuned on the validation mask, the count over the 48. Never pooled
  with or differenced against E197, E198 or E200. Confirmation tables (ADR 0026). `new_tables_h_report.py`.
- **2026-12-09 17:13 GMT-3, launched (no score).** Lanes started 17:12:55 GMT-3 from the same `lane.sh` (sha256 `0fc6389a8952`,
  in each state directory) over the 48 variants, largest tables first: gorgona8 seed 7311 on **five** lanes, medusa1
  seeds 8039 and 7969 on six. **Deviation from the ticket's "six lanes" on gorgona8:** five, because the machine has
  32 cores and E215's two cells hold up to 30 threads; lanes change the wall time, not any file. medusa1's checkout
  is at f028729, before this ticket's commit: it runs only `baseline_budget_run.py`, which no commit since 43c1a31
  touched, and `src/` stays frozen there for E215. The launch came 93 minutes after the pre-registration commit
  (5169571, 15:39 GMT-3): my session was interrupted in between; no file existed before 17:12.
- **2026-12-09 23:27 GMT-3, tuned bar complete (no score):** 144 of 144 files (gorgona8 48, medusa1 96 copied, equal by
  md5), 0 failed; `--checks` exit 0. Read in the morning.
- **Results (read once 2026-12-10 11:39 GMT-3 at 3d16c20, `new_tables_h_report.py` at 5169571, exit 0, stderr empty;
  printout unedited in the ticket's Outcome):** win / neither / loss against the bar and the tuned bar, per block: tables
  of E197 1 / 3 / 8 of 12; of E198 7 / 4 / 1 of 12; of E200 13 / 4 / 7 of 24. Beside, no call: 21 / 11 / 16 over the
  48. Against the untuned bar alone, counted from the printout: 4/1/7, 9/2/1 and 18/1/5, equal to ticket 90's.
- **Conclusion (2026-12-10): three calls, never one.** Tables of E197 **refuted** (forced before the read by ticket
  90); tables of E198 **supported**, at both edges of the threshold (exactly 7 wins, exactly 1 loss); tables of E200
  **mixed**, one loss short of refuted. On E198's tables the deployable decoder is ahead of the simple imputers even
  when they are tuned with an oracle (ADR 0022); on E197's it is not; on E200's no reading. H and K come from
  different runs and seeds, so nothing is set beside E197, E198 or E200 as an effect of the readout. No ADR or
  default change; the thesis sentence (T75) is the user's.

### E217 · Does the default's standing on `biodeg` against the bar, tuned or not, hold on H, the deployable readout? (pre-registered 2026-12-09 18:43 GMT-3)

- **Status:** done 2026-12-10 (read once 16:42 GMT-3): E195's rule supported, E199's rule mixed; pre-registered
  2026-12-09 18:43 GMT-3 on the user's go of 2026-12-09 ("quero replicar os experimentos
  relevantes anteriores em H", "concordo com tudo, va"). T86. Step 1c of the plan
  [2026-12-09-h-replication](plans/2026-12-09-h-replication.md). Ticket
  [imputation-protocol/104](tickets/imputation-protocol/104-biodeg-h.md).
- **Hypothesis:** E195's reading (the default better than the bar on `biodeg` at 4 of 4 levels) and E199's (better
  than both the bar and the tuned bar, a win on 4 of 4), both made on the oracle readouts K and KC, hold at H: the
  epoch of the lowest validation loss, no calibration.
- **Scenarios:** arm `default` (E195's arm K renamed), every cell with `--decode_checkpoint loss
  --decode_calibration none --score_induced_checkpoint --score_calibrated`, on E195's variants (`biodeg` 20/40/60/80nan),
  seeds (1123/5813/2917) and machine: 12 runs on gorgona8 only, four queues at two threads a cell
  (`QUEUE_THREADS=2`, refused otherwise), tag `experiment = biodeg-h-2026-12-09`, state
  `/scratch2/diogoneiss/trident-2026-12-09-biodeg-h`. A second readout of E195's trainings (decode patience 0, same
  seeds and machine), not a replication. Baselines from E195's cache; E199's twelve tuned-bar files reused; `src/`
  frozen on gorgona8. Smoke on gorgona8 (`biodeg_20nan` and `_40nan` on seed 1123, five decode epochs, tag
  `biodeg-h-smoke-2026-12-09`, state `/scratch2/diogoneiss/e217-smoke`, cell directories suffixed `_smoke`, no
  score); a chain starts the queues after E215's two gorgona8 queues end (about 21:15 GMT-3) and the smoke's
  `--checks` exits 0. Every queue stops at 10:00 GMT-3 on 2026-12-10; a study cut there stays partial and resumes
  later.
- **Measures and decision rule:** induced `impute_score` at H. Two calls, never merged. E195's rule: per variant H
  minus the bar's best by run, 15 fold pairs, `report_common.verdict`, margin 1% of the opponent's mean; supported
  with "better" on all four, refuted on none, mixed otherwise. E199's rule: a win is "better" against both the bar
  and the tuned bar, a loss "worse" against either; supported with a win on all four, refuted on none, mixed
  otherwise. The two are nested: E199's call cannot be higher than E195's. Beside, with no label: H against the weak
  tier tuned on the validation mask, H − K and H − KC on the same trajectory, E195's own readout against both bars,
  epochs, hours. A gate prints, as counts and with no score, whether each cell's epochs, K, KC and baselines equal
  E195's run; failing it leaves the study standing on its own runs. Already seen: every number of E195 and E199,
  and H on `biodeg` on other seeds in 22 committed tickets (means 0.5862 to 0.5991, 0.6652 to 0.6832, 0.7684 to
  0.7795 and 0.9775 to 0.9886 at 20 to 80nan); at 80nan every one of them sits above the tuned bar's 0.9700 on these
  folds, so a win there is very unlikely. Expectation: E195's rule supported about 85; E199's rule mixed about 95.
  Never pooled with E195, E199 or E44. Confirmation table (ADR 0026). No default change and no ADR either way.
- **2026-12-09 21:33 GMT-3, launched (no score):** E215 ended on gorgona8 at 21:27 (4 cells, 0 failed); the smoke's
  `--checks` exited 0 at 21:32 (2 cells, stderr empty) and the chain started the four queues at 21:32:42.
- **2026-12-09 22:10 GMT-3, done, gate passed (no score):** 12 cells done, 0 failed, at 22:06. `--checks` exit 0; `--gate`
  against E195: epochs, K, masked cells and baselines equal on 12 of 12, KC on 9 of 9. Read in the morning.
- **Results (read once 2026-12-10 16:42 GMT-3 at 3fed83b, after ticket 106's freeze line; printout unedited in the
  ticket's Outcome):** H − bar −0.0379, −0.0538, −0.0914, −0.0179 (20 to 80nan), all better; H − tuned bar −0.0337,
  −0.0532, −0.0747 (better) and +0.0121 (worse) at 80nan. The "gate expects" lines equal E195's and E199's recorded
  outcomes.
- **Conclusion (16:45 GMT-3): two calls, never merged.** E195's rule at H **supported** (4 of 4); E199's rule at H
  **mixed** (win 3, loss 1 at 80nan, where the bar's best is the mean fill and the loss is to the oracle-tuned bar).
  A second readout of E195's trainings. The expectation held. No ADR or default change; the thesis sentence is the
  user's.

### E218 · Does the bigger encoder's gain off MCAR on pendigits and letter hold on H, the deployable readout? (pre-registered 2026-12-09 18:43 GMT-3)

- **Status:** done 2026-12-10 (read once 16:46 GMT-3): all four calls hold; pre-registered 2026-12-09 18:43
  GMT-3 on the user's go of 2026-12-09 ("quero replicar os experimentos
  relevantes anteriores em H", "concordo com tudo, va"). T86. Step 1b of the plan
  [2026-12-09-h-replication](plans/2026-12-09-h-replication.md). Ticket
  [imputation-protocol/105](tickets/imputation-protocol/105-encoder-off-mcar-h.md).
- **Hypothesis:** E119's reading (ADR 0037 decision 3: the bigger encoder better on pendigits and letter at 40 and
  60nan, MAR `marf` and MNAR `probit`) and E121's (ADR 0018 decision 4: the same at 20nan), made on K (E121, and
  E119's two `marf_40nan` variants) or KC (E119's other six), hold at H: the epoch of the lowest validation loss, no
  calibration. Expectation: block A holds under MAR about 70, under MNAR about 60; block B about 75 under each.
  BIG's lead is expected to shrink at H, where the epoch is chosen on the loss and not on the gaps.
- **Scenarios:** one study, two blocks never pooled: A is E119's 8 variants, B is E121's 4. Arms `SMALL` (E119's
  and E121's `M` renamed: LAYERS 2, DIM_FEED 32, no final norm) and `BIG` (LAYERS 4, DIM_FEED 256, final layer
  norm), each as the original override over the MCAR sibling's configuration, every cell with
  `--decode_checkpoint loss --decode_calibration none --score_induced_checkpoint --score_calibrated`. Seeds 42, 7,
  13, five folds, 72 runs in 36 units (SMALL then BIG), each on the machine that recorded it: gorgona8 10 units
  (seed 42), medusa1 26 (seeds 7 and 13 and the two seed-42 pairs the originals moved there). Four threads a cell,
  tag `experiment = encoder-off-mcar-h-2026-12-09` with `arm` and `block`. A second readout of the recorded
  trainings (decode patience 0 in the recorded files of all 12 variants), not a replication. Baselines refit by
  SMALL, read from the cache by BIG; `src/` frozen on both machines. Smoke on medusa1 after its E215 queues end
  (seed 9903, `pendigits_probit_20nan` and `pendigits_probit_60nan`, five decode epochs, own tag, no score); the
  chain starts medusa1's queues only on `--checks` exit 0. gorgona8 starts after E217, about 23:30 GMT-3; projected
  ends about 05:35 GMT-3 (gorgona8) and 04:25 to 05:40 GMT-3 (medusa1) on 2026-12-10. Everything stops at 10:00
  GMT-3 on 2026-12-10 by a STOP file; a study cut there stays partial and resumes later.
- **Measures and decision rule:** induced cells at H. Per variant BIG − SMALL on `impute_score`, relative to SMALL,
  15 fold pairs, `report_common.verdict`, 1% SESOI. Block A per mechanism (4 variants): holds if better on 3 or more
  and worse on none; does not hold if better on 1 or fewer or worse on any; partial otherwise. Block B per mechanism
  (2 variants): holds if better on both and worse on none; does not hold if better on neither or worse on any;
  partial otherwise. Four calls. Secondary, no call: masked cells. Beside, no call: the contrast at K and KC, each
  arm's H − K and H − KC, each arm at H against the bar, epochs, wall time. A gate prints, as counts and with no
  score, whether each cell's epochs, K, KC, baselines and configuration equal the recorded run; failing it leaves
  the study standing on its own runs. Disclosed beforehand: in 7 of 360 recorded folds the loss and induced epochs
  coincide, so H is already inside them (4 inside E121's published K means); ticket 81's K and KC against the bar on
  `pendigits_marf_{20,40,60}nan` (other seeds). Never pooled with E119, E121, E113, E116 or E38. No ADR change
  either way; each call's question for the user is written in the ticket.
- **2026-12-09 18:51 GMT-3, chains launched (no score).** At e0f303d on both machines (medusa1 pulled it; `git diff --stat f028729
  HEAD` empty there for `src/`, `train.py`, `main.py`, `opt.py`, `c15_queue.sh` and `wide_huber_run.py`, so E215's
  running cells are untouched). medusa1: `MLFLOW_TRACKING_URI` the leader's tunnel; E218's `--selftest` passed for the
  study and the smoke; `--todo` lists 14, 14, 12 and 12 cells in its four queues; the twelve MAR and MNAR variant files
  equal gorgona8's by md5. Chains started 18:50:55 (gorgona8) and 18:50:57 GMT-3 (medusa1), each waiting for E215's
  queues on its machine; each 10:00 timer process is running.
- **2026-12-09 22:10 GMT-3, gorgona8's queues started (no score):** at 22:06 after E217, no smoke on this machine;
  projected end about 04:00 GMT-3 on 2026-12-10. medusa1's smoke follows E215 there.
- **2026-12-10 00:20 GMT-3, medusa1 launched (no score):** smoke `--checks` exit 0 at 00:13, four queues started then;
  `--gate` on gorgona8's first 6 cells: epochs, K, masked cells, baselines and configuration equal on 6 of 6, KC 3 of 3.
- **2026-12-10 05:07 GMT-3, done, gate passed (no score):** 72 cells done, 0 failed (medusa1 04:54, gorgona8 05:05);
  `--checks` exit 0; `--gate` against E119/E121: epochs, K, masked cells and baselines equal on 72 of 72, KC on 36 of
  36, configuration on the 20 with a recorded file. Read in the morning.
- **16:49 GMT-3, cost stop rule (times only):** not triggered; first SMALL cell per queue 0.72 to 1.30 times its
  recorded wall (limit 2).
- **Results (read once 2026-12-10 16:46 GMT-3 at 888cace; printout unedited in the ticket's Outcome):** BIG − SMALL at
  H better on all 12 variants: block A MAR 4 of 4, MNAR 4 of 4 (−1.05% to −5.84%); block B MAR 2 of 2, MNAR 2 of 2
  (−4.69% to −6.55%).
- **Conclusion (16:49 GMT-3): all four calls hold.** ADR 0037 decision 3's and ADR 0018 decision 4's statements are
  also found at H under MAR and MNAR. A second readout of E119's and E121's trainings. Thinnest: `letter_probit_60nan`
  −1.05%. The lead shrinks at H on all 8 of block A against the recorded readout, not in block B (1 of 4). No ADR
  change; which readout the ADRs cite is the user's.

### E219 · Does the H estimator of step 0a hold on tables its pool never saw? (pre-registered 2026-12-10 12:54 GMT-3)

- **Status:** done 2026-12-10 (read once 20:01 GMT-3): not refuted on all four lines, for the record; pre-registered
  2026-12-10 12:54 GMT-3. On the user's go of 2026-12-09 ("concordo com
  tudo, va" to the plan) and 2026-12-10 ("vamos! comece pelo 3 passo 1d, desenhando isso"), and the user's three
  decisions of 2026-12-10 about 10:40 GMT-3 ("48 células"; "Não refutado + largura"; "Incluir; leituras esperam").
  T86. Step 1d of the plan [2026-12-09-h-replication](plans/2026-12-09-h-replication.md). Ticket
  [imputation-protocol/106](tickets/imputation-protocol/106-h-sentinels.md).
- **Hypothesis:** step 0a's frozen rule (H − K, and H − KC from 40nan, predicted per run from the missing level and
  the loss-to-induced epoch distance, fitted on 252 paid runs of nine tables) keeps its 90% band's coverage on tables
  its pool holds no run of: the twelve new OpenML tables and `gas-drift`. Expectation (percent): new-tables line not
  refuted about 60, `gas-drift` line about 55, a target not refuted about 35.
- **Scenarios:** arm `default`, every cell with `--decode_checkpoint loss --decode_calibration none
  --score_induced_checkpoint --score_calibrated`, tag `experiment = h-sentinels-2026-12-10`, two threads a cell. 52
  new cells, each a rerun of a recorded K run on its seed and machine (patience 0):
  - every new table at 20/40/60/80nan on one seed, by the rule "the seed all of whose cells in that K study carry
    host `medusa`": E198's tables at 8126 and E200's at 7025 on medusa1 (36 cells); E197's three tables have no such
    seed, so ticket 86's first seed, 6237, on gorgona8 (12 cells);
  - `gas-drift` seed 42 at 20/40/60/80nan on gorgona8 (E190's cells).
  - Paid, in the `gas-drift` line: E215's nine `SQ` runs (`gas-drift` 20/40/60nan, seeds 7346/3918/5207). E215's,
    E217's and E218's reads wait until this ticket's and 0a's pre-registration commits are pushed.
  - Beside, no call: E217's twelve `biodeg` runs. E201 and E211 hold no K and no epochs, so none is usable.
  - One chain per machine (`h_sentinel_chain.sh`): source freeze, runner `--selftest`, GPU memory logger. gorgona8:
    E197's twelve cells in four queues take the smoke's role; `gas-drift` (four one-cell queues, 20+40nan then
    60+80nan, the source freeze rechecked before each round) starts only on their `--checks --partial` passing. medusa1: four queues, two per card.
  - Projected: medusa1 about 1.5 to 3 h, gorgona8 about 7 to 12.5 h. No timer.
- **Measures and decision rule:** the read applies 0a's committed procedure once per target on its sha-checked pool's
  training side, per run, whatever 0a's unit; never refitted, never pooled with 0a's read. It refuses unless a dated
  amendment of the ticket, committed and pushed right after 0a's pre-registration push and before E215's and E217's
  reads, carries 0a's pre-registration commit (which must be the one commit that added `h_estimator_report.py`) and
  that script's blob, both matching `git`, with 0a's imports (`report_common.py`, `src/training/config.py`,
  `types.py`) unchanged since that commit; if they moved or `POOL_SHA` fails, the read stops and the user decides. It prints coverage counts only (per line, per level, per machine, and how many sentinels' x lies outside the
  training side's range), never a score, gap, prediction or width.
  - New tables (H from K 48 runs, H from KC 36, 12 tables): per table share p_t, p̄ over tables, SE = sd/√12;
    **refuted** if p̄ + t(0.95, 11)·SE < 0.90 (SE 0: iff p̄ < 0.90). Size 0.027 / 0.023; P(refuted) at true coverage
    80 / 70% 0.50 / 0.93 (K), 0.38 / 0.83 (KC), independent runs. Not monotone in hits: 37 of 48 covered can be
    not refuted where 38 is refuted (ticket 106 gives the pairs).
  - `gas-drift` (H from K 13 runs, H from KC 9): exact binomial, nominal (one table): refuted at ≤ 9 and ≤ 5.
  - Beside each call: nominal power, a one-sided 95% lower bound (p̄ − t·SE; Clopper–Pearson), and on the new tables
    the nominal binomial (refuted at ≤ 39 of 48, ≤ 28 of 36), which does not call.
  - A target is **refuted** when any line is refuted, **not refuted** otherwise; never "passed". Family-wise, nominal:
    0.060 (K), 0.031 (KC). Per level and per machine: no call.
  - Lost cells: rerun unchanged; a cell that cannot finish, or an `SQ` or `biodeg` run failing `measure()` or
    `off_default()` (not rerun), is declared lost by an amendment before the read, and its line is called on the
    reduced n by the same formulas. If 0a's committed `TEST_ONLY` keeps `biodeg` on its training side, the beside
    line is labelled in-sample. If 0a makes one call over both targets, 1d's is refuted when any of its four lines
    is (nominal family-wise rate at most 0.092).
  - Consequence: Step 2's "estimated H" column for a target needs 1d not refuted, 0a passing and 0a's width
    criterion, and never on `nomao`, `biodeg` or the new tables. The cells are spent as a test (ADR 0026): no revised
    estimator is tested on them again. Whatever the calls, the 52 cells are measured H for Step 2.
  - A gate prints, as counts and with no score, whether each cell's epochs, K, KC and baselines equal the recorded
    run's; failing it does not remove a sentinel.
  - Already seen: K of every sentinel (tickets 79, 86, 87, 89, 99); H per variant on E201's seeds (ticket 90) and
    E211's (ticket 98); x on disk in the recorded runs' fold tables, partly published (ticket 99). No sentinel's H or
    x was computed before this entry. E216 was read at 11:39 GMT-3, before this entry's commit: H against the bar
    and the tuned bar on E201's seeds, no K, no x (ticket 106, "Order against the other reads").
- **2026-12-10 12:57 GMT-3, launched (no score).** Both chains at 9dfa575: gorgona8 12:54:15 GMT-3 (E197's tables,
  queues 1 to 4), medusa1 12:54:24 GMT-3 (four queues, two per card); freeze and runner `--selftest` passed on both
  (ticket 106, Notes).
- **2026-12-10 13:32 GMT-3, first cells (no score):** `--checks --partial` and `--gate` by hand on medusa1's first 12
  and gorgona8's first 8 cells: all equal to the recorded runs; gorgona8's checks passed on a rerun after a race between
  a parent and its mirror (ticket 106, Notes). Cache hits so far.
- **2026-12-10 14:25 GMT-3 (no score):** gorgona8's queues 1 to 4 ended 13:38, 12 done, 0 failed; `--gate` equal on 12
  of 12, `--checks --partial` passed, `gas-drift` round 1 started 13:38:41; medusa1 32 of 36 done at 14:24. Ticket 106,
  cut to its 13:32 note by 87c7a73, restored at 5ab2631. **Freeze amendment:** 106's FREEZE line names E220's
  commit 7870ebc and the blob `ba56183c…` of `h_estimator_report.py`, pushed before E215's and E217's reads.
- **2026-12-10 14:40 GMT-3 (no score):** medusa1 done, 36 of 36, 0 failed, its checks and gate equal on 36 of 36;
  copied to gorgona8 (md5 equal); gorgona8's checks and gate over 48 of 52 cells equal on every line; the 48
  artifacts byte-equal to the checked copies. E220 read 14:26 (not refuted, width not met: no estimated column
  follows, ticket 106 note). Left: `gas-drift` seed 42.
- **Correction (2026-12-10 14:39 GMT-3):** the line above is stamped 14:40 without the clock; its commit is 14:35:02,
  so it reads 14:35. E215 was read at 14:35:31, after the freeze line (f969a56, 14:24:47): the nine `SQ` sentinels'
  y is now seen.
- **Correction (2026-12-10 14:40 GMT-3):** the 14:25 stamps (freeze lines here, in ticket 106 and TASKS) read 14:24
  (f969a56, 14:24:47); the 14:39 correction reads 14:38 (9ba32a6, 14:38:15).
- **2026-12-10 19:59 GMT-3 (no score):** all 52 cells done (gorgona8's chain ended 19:53, 0 failed); full `--checks`
  passed on 52, `--gate` equal on every line on 52 of 52 (KC on 39 of 39), artifacts byte-equal on 52. Ready to read.
- **Results (read once 2026-12-10 20:01 GMT-3 at f588c17, 0a frozen at 7870ebc; printout unedited in the ticket's
  Outcome):** H from K: new tables 42 of 48 (p̄ 0.875, lower bound p̄ − t·SE 0.758), `gas-drift` 13 of 13; H from KC:
  new tables 32 of 36 (p̄ 0.889, 0.776), `gas-drift` 9 of 9; `biodeg` beside 10 of 12 and 8 of 9. Clopper–Pearson
  lower bounds 0.717 to 0.794.
- **Conclusion (20:02 GMT-3): not refuted on all four lines, both targets.** For the record only: E220's width criterion
  was met at no level, so no estimated H column follows; the band is wide and covers easily, every lower bound under
  0.90. The 52 cells are measured H for Step 2. The expectation held. The freeze on `report_common.py`, `config.py`,
  `types.py`, 0a's script, the pool's promoted files and tags is released.

### E220 · Can the default decoder's H be predicted from the K and KC of the same run, with the table left out? (pre-registered 2026-12-10 14:24 GMT-3)

- **Status:** done 2026-12-10 (read once 14:26 GMT-3): both targets not refuted, width not met at any level, no
  estimated column; pre-registered 2026-12-10 14:24 GMT-3. On the user's go of 2026-12-09 ("concordo com
  tudo, va" to the plan, whose decision 4 accepts pooling the paid pairs) and the user's four decisions of 2026-12-10
  about 13:20 GMT-3 ("Run (Recomendado)"; "Refutado, 5% no conjunto (Recomendado)"; "Meia-largura <=1% do K
  (Recomendado)"; "Duas chamadas (Recomendado)"). T86. Step 0a of the plan
  [2026-12-09-h-replication](plans/2026-12-09-h-replication.md). Ticket
  [imputation-protocol/107](tickets/imputation-protocol/107-h-estimator.md). CPU only, one read, no training.
- **Hypothesis:** per run, H − K (and H − KC from 40nan) on induced `impute_score`, where H is the loss checkpoint
  with no calibration (ADR 0024), K the induced checkpoint (ADR 0015) and KC K calibrated (ADR 0027), is predicted
  from the missing level and x, the mean distance between the loss and induced checkpoint epochs as a share of the
  decode epochs, well enough that a 90% band, fitted with the run's table left out, holds the measured H at every
  level. Expectation (percent, the lead's guesses): H from K not refuted about 60, H from KC about 60, both refuted about 30; the width
  criterion met at 20 and 40nan about 50, at 60 and 80nan about 25.
- **Scenarios:** 252 paid runs (one per variant and seed) of nine tables, from 22 `experiment` tags, all on
  gorgona8 (231 on torch 2.5.1), finished 2026-10-03 to 2026-11-03: original MCAR files only, today's default
  decoder by resolved parameters (the readout flags apart), `DECODE_PATIENCE` 0; pool sha256 `c7fa38a045488bc0`
  frozen in the script. By level 75, 39, 81 and 57 runs (H from K); KC on the 177 from 40nan. `biodeg`, a
  confirmation table (ADR 0026), is held out and counted, never trained on. Off-MCAR runs are out.
- **Measures and decision rule:** least squares of y on one intercept per level and x; band per level = the
  ceil(0.9 (n + 1))-th smallest absolute residual of each training table predicted without itself; each of the nine
  tables held out of the whole procedure in turn; unit one run (a departure from the plan's variant).
  - Two targets, two calls (H from K at 20 to 80nan, H from KC at 40 to 80nan). A target is **refuted** when any
    level's covered count is at or below the largest k with P(Bin(n, 0.9) ≤ k) ≤ 0.05 / levels: H from K at ≤ 60,
    29, 65, 45 of 75, 39, 81, 57; H from KC at ≤ 30, 66, 45 of 39, 81, 57. Otherwise **not refuted**, never
    "passed". Nominal size 0.0265 and 0.0362; nominal power at true coverage 80% 0.921 and 0.893 (1.000 at 70% and
    50%). Beside: a one-sided 95% Clopper–Pearson lower bound per level. Replaces the plan's "at least 85% at every
    level", which fails an exact 90% band with probability 0.369 and 0.323 at these counts. All these rates take
    runs as independent. Runs of one table move together: if each table at a level were covered or missed whole,
    missed with probability 0.10, an exact band would be refuted with probability about 0.55 (H from K) and 0.54
    (H from KC). With one level alone at 80% coverage and the others at 90%, the chance of refuting is 0.26 to 0.58
    (H from K) and 0.39 to 0.68 (H from KC), depending on the level.
  - Width criterion, per target and level, printed at the read only: the half-width Step 2 would use (the same band
    procedure fitted on every training table) at most 1% of the training tables' mean K (H from K) or KC (H from
    KC) at that level (`biodeg` out of both), the 1% the studies pass to `report_common.verdict` as `sesoi`.
  - Consequence, per level, for Step 2's "estimated H" column (a labelled estimate, never a verdict, development
    tables only): if E219 (ticket 106) refutes a target, 106's "Step 2 is planned by priority alone, unless the user
    decides otherwise" holds. Otherwise from K when this study does not refute H from K and H from K's width is met
    at the level; otherwise, at 40nan and above, from KC when this study refutes H from K, does not refute H from KC,
    and H from KC's width is met at the level; otherwise none. A level where H from K is not refuted but fails its
    width gets no column, with no fallback to KC. E219's cells are measured H for Step 2 whatever the calls.
  - Order: E216 was read at 11:39 GMT-3 (H against the bar on E201's seeds, no K, so no y of any pool run). E215's,
    E217's and E218's reads wait until this ticket's and ticket 106's pre-registrations are pushed. E215's and
    E217's also wait for ticket 106's freeze line, naming this ticket's commit (the one commit that adds
    `h_estimator_report.py`), pushed right after it.
  - Already seen: K − H by variant and by level for E34, E35, E43, E44 and E51 in committed tickets and this log,
    which partly shows the spread of y (near zero on most variants, −0.029 to −0.045 on a few at 60 and 80nan); no
    coefficient, residual, half-width, reference mean of the pool or coverage was computed before this entry.
- **Results (read once 2026-12-10 14:26 GMT-3 at d6b9eaa, blob `ba56183c`, exit 0, stderr empty; printout unedited
  in the ticket's Outcome):** H from K covered 69/75, 34/39, 76/81, 50/57 (92.0, 87.2, 93.8, 87.7%; Clopper–Pearson
  lower bounds 0.848, 0.749, 0.875, 0.782), not refuted; H from KC 34/39, 76/81, 51/57 (87.2, 93.8, 89.5%; 0.749,
  0.875, 0.803), not refuted. Width not met at any level: half-width over its limit 2.04, 2.91, 2.50, 2.54 (K) and
  2.78, 2.58, 2.78 (KC); not met at twice the limit either (beside, no call).
- **Conclusion (14:28 GMT-3): not refuted twice, and no estimated column at any level**, by the case written before
  the read (a target whose width fails gets no column, no fallback). "Not refuted" is weak: every lower bound is under
  0.90, and the two calls share the same 177 runs from 40nan. The band is two to three times wider than the 1% margin
  the verdicts use, so an estimate could not separate a win from a tie. Whatever E219 calls, Step 2 gets no estimate
  from 0a; planning it is the user's. No ADR or default change.

### E221 · Does the default decoder at H beat the bar, tuned or not, on the twelve new OpenML tables, on the K studies' own seeds? (pre-registered 2026-12-10 17:24 GMT-3)

- **Status:** done 2026-12-10 (read once 21:30 GMT-3): E197's tables refuted, E198's supported, E200's mixed;
  pre-registered 2026-12-10 17:24 GMT-3. On the user's go of 2026-12-09 ("concordo com
  tudo, va" to the plan, whose decision 5 amended ADR 0024: H headline, K and KC beside) and the user's decision of
  2026-12-10 about 16:40 GMT-3 ("Tabelas novas, sementes restantes (Recomendado)"). T86. Step 2, item 2 of the plan
  [2026-12-09-h-replication](plans/2026-12-09-h-replication.md). Ticket
  [imputation-protocol/108](tickets/imputation-protocol/108-new-tables-k-seeds-h.md).
- **Hypothesis:** on the seeds of the K studies E197, E198 and E200, the default decoder read at H (the loss
  checkpoint, no calibration) gives the K studies' calls by E197's rule on two blocks, refuted on E197's tables and
  mixed on E200's; on E198's, supported under K at the threshold, H is a little more likely to fall to mixed than to
  stay supported. The family was fixed in the plan on 2026-12-09 (674bae0), before E216's read; the user picked it to
  run first after E216 and E220. Expectation (percent, the lead's guesses): tables of E197 refuted about 85; of
  E198 supported about 40, mixed about 45, refuted about 15; of E200 mixed about 60, refuted about 30, supported about
  10.
- **Scenarios:** arm `default`, every cell with `--decode_checkpoint loss --decode_calibration none
  --score_induced_checkpoint --score_calibrated` and its recorded K run's configuration otherwise (patience 0), tag
  `experiment = new-tables-k-seeds-h-2026-12-10`, two threads a cell. 96 new cells, all on medusa1: every new table at
  20/40/60/80nan on the two K seeds E219 did not run (E197's tables 5080 and 9623, E198's 3362 and 5477, E200's 6391
  and 4586). With E219's 48 cells (ticket 106, seeds 6237, 8126 and 7025) they make the 144 K cells at H.
  - 33 of the 96 were recorded on medusa1 (store `host = medusa`): second readouts, gate expected equal. 63 were
    recorded on gorgona8: fresh H measurements on another machine (E86; ADR 0034, 0035), baseline cache misses
    (the key holds the hostname), K and KC beside from their own trajectory; epochs, K and KC expected to differ,
    the recomputed CPU baselines may be equal; gate informational. E200's seeds split per cell.
  - The K studies' 144 tuned-bar files reused (present and on their K runs' folds, checked 2026-12-10). They were
    computed on gorgona8's CPU but for E200's seeds 4586 and 7025 (medusa1), so the H against tuned bar pair crosses
    machines on 84 of the 144 read runs, against ADR 0035 decision 2 (both arms of a pair on one machine); the K
    studies did so on 27. Guard: the mean-fill fold match on every run; if a new cell fails it, its tuned bar is
    recomputed on medusa1's CPU on that cell's folds before any read (fixed in the ticket).
  - One chain on medusa1 (`new_tables_k_seeds_h_chain.sh`): host check, source freeze, runner `--selftest`, GPU
    memory logger, four queues (two per card, dealt by expected medusa1 walls: 405 minutes each), then `--checks` and
    `--gate`. No smoke: the lead checks the first finished cells by hand on gorgona8 after a copy (queue 2 starts with
    `churn_40nan` at 4586, recorded on medusa1, for an early same-machine gate). Projected about 4.5
    to 8 h, most likely about 6.75 h. No timer.
- **Measures and decision rule:** induced `impute_score` at H. Per variant, three runs (E219's seed and this study's
  two), H minus the bar's best and minus the tuned bar, 15 fold pairs, `report_common.verdict`, margin 1%. Win: better
  than both; loss: worse than either. Per block, the K study's thresholds (12 variants: supported with at least 7 wins
  and at most 1 loss, refuted with at least 4 losses or at most 3 wins; 24: 13 and 3, 8 and 6). Three blocks, three
  calls, never one, each quoted beside E216's call on the same block, never merged with it. Beside, no call (E216's lines): the strong tier, the weak
  tier tuned on the validation mask, baseline means, the count over the 48. K and KC are logged, not read. Never pooled
  with E216 or E201, never differenced against E197, E198 or E200. Confirmation tables (ADR 0026). The read waits for
  E219's read (it refuses until ticket 106 holds an Outcome), because K per variant on these seeds is published and H
  here would give E219's sentinels' y by subtraction. A gate prints, as counts and with no score, whether each cell's
  epochs, K, KC and baselines equal its recorded K run's, in two groups by recording machine; it never blocks. A lost
  cell reruns unchanged; the read refuses an incomplete set. `new_tables_k_seeds_h_run.py`,
  `new_tables_k_seeds_h_report.py`.
  - Already seen: K per variant on these seeds with the bar and the tuned bar on these folds (tickets 86, 87, 89:
    2/4/6, 7/5/0, 16/3/5); H on E201's seeds (E216: 1/3/8, 7/4/1, 13/4/7); E219's 48 cells' checks and gate (equal),
    not their H; E220's outcome (no estimated column). No H of any of the 144 cells was read. Read before this entry,
    none on a new table: E220 (14:26), E215 (14:35), E217 (16:42), E218 (16:46); the user's decision came at about 16:40.
- **2026-12-10 17:41 GMT-3, launched (no score).** Chain on medusa1 at b0d8ff0 from 17:24:16, selftest "36 units"; first
  cells: `churn_40nan` 4586 (same machine) gate equal on every line; `wall-robot-navigation_80nan` 5080 (recorded on
  gorgona8) checks passed on gorgona8 with the tuned-bar fold match on its folds, gate differs on every line including
  the baselines (informational). Ticket 108, Notes.
- **Amendment (2026-12-10 18:19 GMT-3), no score:** on the user's "Os dois (Recomendado)", eight queues instead of four
  (each deal split in two on its card, four cells a card), relaunched after a STOP between cells; units, rule and read
  unchanged. Ticket 108.
- **18:59 GMT-3:** relaunched 18:23:43 at d39f518 with eight queues (13 cells done before, 0 failed); GPU use 99% on
  both cards. Correction in ticket 108: its Reasons' source is the K − H lines ticket 107 lists, not E220's pool.
- **2026-12-10 21:28 GMT-3 (no score):** 96 of 96 done (21:22, 0 failed); copied to gorgona8 (md5 equal); full
  `--checks` passed on 96 with the tuned-bar fold match on all; `--gate` equal on 33 of 33 same-machine cells,
  off-machine 63 differ as expected; artifacts byte-equal on 96. Ready to read.
- **Results (read once 2026-12-10 21:30 GMT-3 at 36a0695; printout unedited in the ticket's Outcome):** win /
  neither / loss against the bar and the K studies' tuned bar: tables of E197 1 / 3 / 8 of 12; of E198 7 / 4 / 1 of
  12; of E200 11 / 6 / 7 of 24. Beside: 19 / 13 / 16 over the 48.
- **Conclusion (21:31 GMT-3): three calls, never one.** E197's tables **refuted**, E198's **supported** (at both edges),
  E200's **mixed** (one loss short of refuted). Each quoted beside E216's on E201's seeds (refuted, supported, mixed),
  never merged; the same words as the K studies' calls. Second readouts and fresh off-machine cells mixed in every
  block; seed and machine confounded. The hypothesis failed on E198's tables. No ADR or default change; T75 is the
  user's.

### E222 · Does the default decoder at H keep E190's standing on gas-drift against the bar and E210's against TabPFN v2, on E190's seeds? (pre-registered 2026-12-10 19:38 GMT-3)

- **Status:** done 2026-12-11 (read once 10:43 GMT-3): against the bar supported, against TabPFN decoder ahead;
  pre-registered 2026-12-10 19:38 GMT-3. On the user's go of 2026-12-09 ("concordo com
  tudo, va" to the plan, whose decision 5 amended ADR 0024: H headline, K and KC beside) and the user's decision of
  2026-12-10 about 18:10 GMT-3 ("Os dois (Recomendado)": densify E221 and run Step 2's first family on medusa1 beside
  it, one `gas-drift` cell a card); placed by seed by the lead under ADR 0035 before the commit (seed 7 on gorgona8,
  where its recorded run and TabPFN file were made, after E219's chain; seed 13 on medusa1). T86. Step 2, item 1 of
  the plan
  [2026-12-09-h-replication](plans/2026-12-09-h-replication.md). Ticket
  [imputation-protocol/109](tickets/imputation-protocol/109-gas-drift-standing-h.md).
- **Hypothesis:** at H (the loss checkpoint, no calibration) the default keeps both standings on `gas-drift`, the
  development wide table (ADR 0026): better than the bar's best on all four variants (E190's call on K/KC, supported)
  and better than TabPFN v2 (ADR 0028) on at least three with none worse (E210's call, decoder ahead). The family was
  fixed in the plan on 2026-12-09 (674bae0), before any H read of the plan. Expectation (percent, the lead's guesses):
  against the bar supported about 85, mixed about 15; against TabPFN decoder ahead about 70, mixed about 28, TabPFN
  ahead about 2.
- **Scenarios:** arm `default`, every cell with `--decode_checkpoint loss --decode_calibration none
  --score_induced_checkpoint --score_calibrated` and its recorded K run's configuration otherwise (patience 0), tag
  `experiment = gas-drift-standing-h-2026-12-10`, threads a cell as the recorded run's. 8 new cells: `gas-drift` at
  20/40/60/80nan on E190's seeds 7 and 13. With E219's four seed-42 cells (ticket 106, gorgona8) they make E190's 12.
  - Every cell a second readout on its recorded run's machine and threads, gate expected equal in both groups,
    baseline cache hit expected. Seed 13 on medusa1 at 8 threads, recorded by E210 there
    (`wide-table-tabpfn-2026-12-06`): E190 also holds seed-13 runs (gorgona8), but E210 moved seed 13 whole to
    medusa1 and fitted its TabPFN there, so its pair is read from E210's run. Seed 7 on gorgona8 at 2 threads,
    recorded by E190 there (2 threads: `c15_queue.sh` hard-coded it until 75642aa, after E190's last cell; the store
    records no thread count).
  - E210's 12 TabPFN files reused (present and on their K runs' cells, checked 2026-12-10); every H against TabPFN
    pair on one machine (ADR 0035 decision 2): 42 and 7 on gorgona8, 13 on medusa1. Machine and threads are
    confounded with seed, as in E210.
  - Two chains. medusa1 (`gas_drift_h_chain.sh`): host check, source freeze, runner `--selftest`, memory check (each
    card at most 16,000 MiB used), GPU memory logger, two queues, one a card, each seed-13 cell on E210's card, then
    `--checks` and `--gate`; 16 compute threads beside E221's 16. gorgona8 (`gas_drift_h_chain_gorgona8.sh`): refuses
    until E219's chain log ends with its chain end and the card holds under 2,000 MiB (E219's two-cell rounds peaked at
    22,099 and 22,103 MiB of 24,564); freeze, `--selftest`, logger, round 1 (20+40nan) then round 2 (60+80nan), the
    freeze rechecked before each, round 2 only once round 1's two cells are finished and pass `--checks --partial` (as
    E219 gated its `gas-drift` rounds), then `--checks --partial` and `--gate`. No smoke: the lead checks medusa1's
    first finished cells by hand on gorgona8. Projected about 3 to 6 h on medusa1 and 5.5 to 8.6 h on gorgona8 after
    E219 ends (E190's seed-7 walls at a miss, E219's hit ratio); gorgona8 done 2026-12-11 about 01:00 to 06:40 GMT-3
    if launched as E219 ends (E219 not ended at 19:34), later by the launch's delay. No timer.
- **Measures and decision rule:** induced `impute_score` at H, per variant over three runs (seeds 42, 7, 13), 15 fold
  pairs, `report_common.verdict`, margin 1%. E190's rule: H minus the bar's best by run; supported with "better" on all
  four, refuted with none, mixed otherwise. E210's rule: H minus TabPFN; decoder ahead with "better" on at least 3 and
  "worse" on none, TabPFN ahead the reverse, mixed otherwise (E210's study rule, chosen by E210's agent, not the
  user). Two calls, never merged. Beside, no call: H against the
  strong tier the runs log and against the strong tier with TabPFN; `rmse_num_z` and `mae_num_z` against TabPFN; every
  imputer's means. K and KC are logged, not read. Never pooled with E215, never differenced against E190's or E210's
  K/KC. The read waits for E219's read (it refuses until ticket 106 holds an Outcome), because K/KC on these seeds is
  published and H here would give E219's `gas-drift` sentinels' y by subtraction. A gate prints, as counts and with no
  score, whether each cell's epochs, K, KC and baselines equal its recorded K run's, by machine; it never blocks. A lost
  cell reruns unchanged; the read refuses an incomplete set. `gas_drift_h_run.py`, `gas_drift_h_report.py`.
  - Already seen: K/KC on these seeds against the bar (E190, ticket 79: supported, 4 of 4) and against TabPFN (E210,
    ticket 97: decoder ahead, 4 of 4), per variant and per seed; H on E212's seeds (E215's `SQ` arm against the bar and
    missForest, beside in ticket 102); E219's seed-42 cells' checks, not their H; E220's outcome (no estimated
    column). No H of any of the 12 cells was read. Read before this entry, none on these seeds at H: E220 (14:26),
    E215 (14:35), E217 (16:42), E218 (16:46); the user's decision came at about 18:10. The expectation was written
    after E215's read, the closest evidence (`gas-drift` at H against the bar on other seeds), so it is not
    independent of it.
- **2026-12-10 20:54 GMT-3, launched (no score):** medusa1 (seed 13) from 19:39, gorgona8 (seed 7) from 19:57 after
  E219's chain ended; seed 13's first two cells checked on both machines and gated equal on every line (2 of 2), the
  TabPFN fold match held; medusa1 memory peak 15,159 MiB a card. Ticket 109, Notes.
- **2026-12-10 23:02 GMT-3 (no score):** seed 13 done on medusa1 (4 of 4, 22:00, gate equal on every line); gorgona8's
  round 1 done (2 of 2, 23:00), its checks passed, round 2 started 23:02; seed 13's cells copied to gorgona8 (md5
  equal), checks passed on 6 and gate equal on every line on all 6. Ticket 109, Notes.
- **2026-12-11 10:41 GMT-3 (no score):** all 8 done (seed 7's round 2 ended 02:13, 0 failed); full `--checks` passed on 8
  with the TabPFN fold match; `--gate` equal on every line on 8 of 8; artifacts byte-equal on 8. Ready to read.
- **Results (read once 2026-12-11 10:43 GMT-3 at 60d39a1; printout unedited in the ticket's Outcome):** H − bar
  −0.0240, −0.0523, −0.0791, −0.1851 (20 to 80nan), all better; H − TabPFN v2 −0.0408, −0.0412, −0.0411, −0.0494, all
  better.
- **Conclusion (10:43 GMT-3): two calls, never merged.** E190's rule at H **supported** (4 of 4); E210's rule at H
  **decoder ahead** (4 of 4, none worse): the same words as E190's and E210's. A second readout (seed 13 from E210's
  medusa1 reruns); seed confounded with machine and threads. The expectation held. No ADR or default change; the
  thesis sentence is the user's.

### E214 · Does the Huber loss's absolute-error gain on `gas-drift` hold on `nomao`, the confirmation wide table, at H? (pre-registered 2026-12-10 23:46 GMT-3)

- **Status:** done 2026-12-11 (read once 16:38 GMT-3), primary refuted, second call supported; pre-registered 2026-12-10 23:46 GMT-3. Deferred by the user on 2026-12-09 ("deixamos e214
  pra depois, registe como pendencia"), decided on 2026-12-10 about 22:59 GMT-3 ("E214 Huber no nomao (Recomendado)":
  the default arm at H plus the Huber arm, delta 0.036, 20 and 40nan, gorgona8's seed after E222). T86. The plan
  [2026-12-09-h-replication](plans/2026-12-09-h-replication.md), section "E214 decided (2026-12-10)". Ticket
  [imputation-protocol/101](tickets/imputation-protocol/101-wide-huber-nomao.md). The id is older than E215 to E222:
  it was reserved for this study in the plan of 2026-12-09, before E215.
- **Hypothesis:** E215's reading (HU better than SQ by `mae_num_z` at H on `gas-drift`, worse by `impute_score`
  nowhere; E212's on K and KC) repeats on `nomao`, the confirmation wide table (ADR 0026: nothing tuned or chosen on
  it), at 20 and 40nan. Expectation (percent, the lead's guesses): primary supported about 45, trades about 20, mixed
  about 20, refuted about 15; second call supported about 85, mixed about 13, refuted about 2. Second call's
  hypothesis: SQ at H better than the bar's best at both levels, as E191 found on K and KC. Written after E215's
  read, so not independent of it.
- **Scenarios:** arms `SQ` (default loss, no flag) and `HU` (`--decode_huber_delta 0.036`, not re-derived on `nomao`),
  every cell with `--decode_checkpoint loss --decode_calibration none --score_induced_checkpoint --score_calibrated`,
  tag `experiment = wide-huber-nomao-2026-12-10`; `nomao_20nan` and `_40nan` (E191's files, hashes asserted), fresh
  seeds 2694, 4817 and 9236 (in no store parameter or tag, state directory or tracked file but as score digits),
  five folds, 12 runs. A unit is a variant and seed, SQ then HU in one queue, so HU reads the baselines SQ cached and
  each pair is on one machine (ADR 0035). gorgona8 one queue (seed 2694), started by its chain once E222's gorgona8
  chain ends with no failed cell left unrerun and the card holds under 2,000 MiB; medusa1 two queues, one a card (seeds 4817 and 9236), from its
  login-shell chain once E222's medusa1 chain has ended (22:00) and each card holds at most 8,000 MiB. 16 threads a
  cell (E191's gorgona8 count; not in the cache key; one count per pair). One cell a card: a `nomao` cell peaked at
  20.7 GB (E191). No smoke and no gate (fresh seeds); the lead checks medusa1's first cells by hand, and a card over
  23,500 MiB there stops gorgona8's chain before it starts. About 10 to 18 h a machine, expected to end on 2026-12-11. No timer.
- **Measures and decision rule:** induced cells at H, per variant over 15 fold pairs, `report_common.verdict`, margin 1%
  of SQ's mean. Primary, HU − SQ on `mae_num_z` and `impute_score`: supported, better by `mae_num_z` on both variants
  and worse by `impute_score` on none; trades, better on both and worse on at least one; refuted, better on none;
  mixed otherwise (E215's rule, "at least 2 of 3" made "both of 2"). Second call, never merged: SQ at H minus the bar's
  best by run (ticket 80's rule, E191's), supported with "better" on both, refuted with neither, mixed otherwise; it is
  the plan's H statement on `nomao`, a pre-registered call as in ticket 109 (E222). Beside, no call: HU − SQ on the
  categorical error (`1 − acc_cat`), the contrast at K and KC, each arm's H − K and H − KC, HU at H against the bar, each arm
  against missForest, `rmse_num_z`, masked cells, epochs, walls. Disclosed: HU's loss checkpoint is picked on the Huber
  validation loss; on `nomao` (89 numerical, 29 categorical columns; `gas-drift` has no categorical column) the flag
  also rescales the numerical loss term against the categorical cross-entropy, so a change in `impute_score` can come
  from either column type; the eight extreme rows of `V81` to `V86` (E191's post hoc) weigh on `impute_score` at both levels
  and no rule removes them; never pooled with or differenced against E191, E212 or E215. No default change and no ADR
  either way. `wide_huber_run.py`, `wide_huber_report.py` (`WIDE_HUBER_TABLE=nomao`),
  `wide_huber_nomao_chain.sh`, `wide_huber_nomao_chain_gorgona8.sh`.
  - Already seen: E212's and E215's Outcomes (supported, 3 of 3, on `gas-drift`); E191's Outcome on `nomao` (the
    default better than the bar on all four levels on K and KC; degenerate at 60 and 80nan); E191's cost test (seed
    3131, off the store). Nothing on these seeds, no H on `nomao`.
- **2026-12-10 23:57 GMT-3, launched (no score):** medusa1 (seeds 4817 and 9236) from 23:47 at 213da7f; gorgona8's chain
  waits for E222's end. Two RUNNING parents with the right tag, arm, host and readout; 8,770 MiB a card. Ticket 101.
- **2026-12-11 10:41 GMT-3 (no score):** medusa1 done, 8 of 8, 0 failed (10:32), peak 20,694 MiB a card; gorgona8 (seed
  2694) started 02:17, 20nan's pair done, 40nan running.
- **2026-12-11 10:44 GMT-3 (no score):** medusa1's 8 cells copied to gorgona8 (md5 equal), `--checks --partial` passed;
  10 finished parents with mirrors, gorgona8's 40nan SQ running.
- **2026-12-11 16:27 GMT-3 (no score):** gorgona8 done, 4 of 4, 0 failed (16:24); full `--checks` passed on 12 of 12; in
  the store 12 finished parents (`medusa` 8, `gorgona8` 4), each with one mirror, artifacts sha256-equal 12 of 12. Ready
  for the one read.
- **2026-12-11 16:38 GMT-3 (no score):** asked before the read, the user kept the second call as a pre-registered call
  ("Manter como chamada (Recomendado)"); the report unchanged since 213da7f.
- **Results (read once 2026-12-11 16:38 GMT-3 at 04755f4; ticket 101's Outcome holds the unedited printout):** primary,
  HU − SQ at H: `nomao_20nan` `mae_num_z` +0.0047 [+0.0036, +0.0058] worse, `impute_score` +0.0443 [+0.0313, +0.0573]
  worse; `nomao_40nan` `mae_num_z` +0.0063 [+0.0043, +0.0082] worse, `impute_score` +0.0829 [+0.0618, +0.1040] worse.
  Second call, SQ at H − bar on `impute_score`: 20nan −0.0601 [−0.0811, −0.0392] better, 40nan −0.0926 [−0.1122,
  −0.0731] better. Beside: categorical error moved by 0.0001 or less, `rmse_num_z` worse (+0.058, +0.111); HU − SQ
  worse at K and KC too; HU's loss checkpoint earlier and wider than SQ's.
- **Conclusion (16:39 GMT-3): primary refuted** (HU better by `mae_num_z` on 0 of 2, worse by both measures on 2 of
  2): E215's Huber gain on `gas-drift` does not carry to `nomao` at H. **Second call supported** (2 of 2): E191's
  standing of the default against the bar holds at H at 20 and 40nan on fresh seeds. Never merged, never pooled with
  or differenced against E191, E212 or E215. No ADR or default change.

### E223 · Does E184's sliced Wasserstein loss term lower the output's sliced score at H, the deployable readout? (pre-registered 2026-12-11 15:03 GMT-3)

- **Status:** done 2026-12-11 (read once 22:38 to 22:58 GMT-3), E184's block refuted, E185's block mixed; pre-registered 2026-12-11 15:03 GMT-3. On the user's go of 2026-12-09 ("concordo com tudo,
  va" to the plan, whose decision 5 amended ADR 0024: H headline, K and KC beside) and two decisions of the user on
  2026-12-11. At about 13:00 GMT-3, "Termo sliced em H (Recomendado)": the next Step 2 family in the plan's order. At
  about 14:20 GMT-3, "medusa1 agora, os dois braços": "Retrain the H control and the sliced arm on medusa1, 156 cells,
  four per card. Fresh measurements, no gate against the recorded runs. Starts now; time similar, maybe less." T86.
  Step 2 of the plan [2026-12-09-h-replication](plans/2026-12-09-h-replication.md). Ticket
  [imputation-protocol/110](tickets/imputation-protocol/110-sliced-loss-h.md).
- **Hypothesis:** at H (the loss checkpoint, no calibration) the term lowers the output's `sw_score` (the sliced
  Wasserstein distance between filled and true rows, over the mean/mode fill's), as E184 asked on K and S, where E184
  (ticket 73) and E185 (ticket 74) were both mixed and the term stayed off. Expectation (percent, the lead's guesses,
  written under the first draft and left unrevised): E184's 18 variants mixed about 70, refuted about 25, supported
  about 5; E185's 8 mixed about 65, supported about 15, refuted about 20.
- **Scenarios:** two arms trained fresh on medusa1. `CTRL` is E219's recipe (`--decode_checkpoint loss
  --decode_calibration none --score_induced_checkpoint --score_calibrated`) at `DECODE_SW_WEIGHT` 0, today's default at
  H. `LH` adds `--decode_sw_weight 0.8` (E184's weight). Tag `experiment = sliced-loss-h-2026-12-11`, `arm` `CTRL` or
  `LH`. On E184's 18 MCAR variants and E185's 8, seeds 101/202/303, five folds: 78 units, 156 cells. A unit's two
  cells run CTRL then LH in one queue on one card (ADR 0035). Eight queues, four a card, 2 threads a cell for the
  trainer (16 of 32 physical cores; lightgbm and missForest fit at 8 threads outside that bound, and since the baseline
  cache key holds the hostname, each CTRL cell likely fits them and its LH cell reads CTRL's entries), dealt longest
  first by the recorded L walls scaled for medusa1 (E221 against E219: 0.5 on GPU-bound tables, 1.72 on small ones).
  Loads are 425 to 446 min, so about 7 to 10 h, possibly longer (the CTRL fits are not in the walls; no bound measured). The configurations equal the recorded runs' on gorgona8's disk,
  configuration only: CTRL's is the E184/E185 K run's and E174's H run's, LH's is the L run's, but for the readout
  (and the keys added since). The plan said 78 new cells against E174's recorded H on gorgona8; E174's H stays beside
  as published (ticket 67), with no difference against it. Three of E184's 18 variants are `biodeg`'s, a confirmation
  table since ADR 0026 decision 3 (2026-11-30, after E184's grid): nothing is chosen on them.
- **Measures and decision rule:** each arm's test-fold ledgers scored by E182's code (`sw_score`, `dist_score`,
  `impute_score`) on the output at H, uncalibrated at every level; fold-pair rule with seed agreement, margin 0.01 of
  CTRL's mean. Two calls, never merged, E184's and E185's rules word for word but for the readout: LH − CTRL on
  `sw_score` over the variants whose shuffled control (from CTRL's files) reaches 0.10; supported if better on half or
  more and worse on at most 2 (E184's 18) or 1 (E185's 8); refuted if better on a sixth or fewer; mixed otherwise.
  Secondary, no rule: `impute_score` and `dist_score`, each arm's kept epochs, each arm against E182's best strong
  baseline. Beside: E184/E185's published L − K call per variant and how many calls repeat at H. The gate against the
  recorded runs is dropped: no cell is a second readout, and E86 found that values differ between the machines. The
  gate is now on one machine (counts only, never blocks): CTRL against LH on every baseline column (LH reads CTRL's
  cache entries, so this checks the same folds and a cache hit, not a refit) and on the store's pretraining loss
  series. If it differs on a unit, the calls are printed again without that variant, and the first
  calls stand. hgb's score against the recorded L run is printed beside, never in a leave-out. A labelled reprint
  without `biodeg`'s three variants always follows; a flag question goes to the user only if a block is supported in
  both its first call and that reprint, citing both blocks; blocks that disagree are reported by block; a block whose
  shuffled control passes on no variant has no call. LH's H selects on the plain validation loss (the term acts only
  in training). Read once on gorgona8 after the copy (`rsync -a`), while gorgona8 leads the store. A parent a killed
  cell left RUNNING is ignored only when a dated amendment names it (`KILLED <run id>`). E174's `impute_score` level of H on this grid is published
  (ticket 67), and E213 (ticket 100) read E174's H on `impute_score` only. No default change and no ADR whatever the
  result.
- **Results:** read once on gorgona8 from 22:38 GMT-3 at 427b9e2, exit 0, sha256 `d069c460cc5f…`; 156 of 156
  cells, the gate equal on 78 of 78, the shuffled control passing on all 26 variants. LH − CTRL on `sw_score` at H:
  E184's 18 better on 1 (`spambase_20nan`, −0.191), worse on 1 (`biodeg_20nan`, +0.011), **refuted**; E185's 8 better
  on 4 (`pendigits_80nan`, `electricity_20/40/80nan`), worse on 3 (`pendigits_20nan`, `pendigits_40nan`,
  `letter_20nan`), **mixed**. Without `biodeg`: E184's 15 better on 1, worse on 0, refuted; E185's unchanged. Cost on
  `impute_score`: LH worse on 7 of 18 and 7 of 8. The call at K equal at H on 14 of 18 and 3 of 8 (fresh trainings
  on another machine, so not the readout alone).
- **Conclusion:** at H, the deployable output, the term does not lower the sliced score on E184's tables (refuted:
  "stays off" holds more firmly than at K) and is mixed on E185's, as at K. No flag question; the term stays off. No
  default change, no ADR. Development tables, MCAR, three seeds, medusa1 only.
- **Sources:** ticket 110; `scripts/experiments/sliced_loss_h_run.py`, `sliced_loss_h_report.py`,
  `sliced_loss_h_chain.sh`; state `/scratch/diogoneiss/trident-2026-12-11-sliced-loss-h` on medusa1, copied to
  `/scratch2/diogoneiss/trident-2026-12-11-sliced-loss-h/medusa1/results` on gorgona8.
- **2026-12-11 15:06 GMT-3, launched (no score):** medusa1 from 15:04 at c5680ab, eight queues, four cells a card.
  Decision times corrected to about 13:00 and 14:20. Ticket 110.
- **2026-12-11 22:37 GMT-3, chain ended, copy and full checks (no score):** 156 cells done on medusa1 by 22:26, none
  failed; copied to gorgona8 (md5 equal, 2,808 files); `--checks` passed on 156 of 156 with the store; the gate equal
  on 78 of 78 on both same-machine lines (no leave-out), hgb beside 78 of 78; artifacts byte-equal 156 of 156. Ticket
  110.
- **2026-12-11 23:00 GMT-3, read once and Outcome:** E184's block refuted, E185's mixed; stays off at H. Ticket 110.

### E224 · At H, is MAR's effect on the fill's standing lower on kr-vs-kp's first gap draw than on its later draws? (pre-registered 2026-12-11 17:46 GMT-3)

- **Status:** done 2026-12-12 (read once 01:32 GMT-3), confirmed (fragile); pre-registered 2026-12-11 17:46 GMT-3. On the user's go of 2026-12-09 ("concordo com tudo,
  va" to the plan, whose decision 5 amended ADR 0024: H headline, K and KC beside) and the user's decision of
  2026-12-11, about 16:38 GMT-3: "E196 em H". T86. Step 2 of the plan [2026-12-09-h-replication](plans/2026-12-09-h-replication.md)
  (the off-MCAR utility superset E196). Ticket [imputation-protocol/111](tickets/imputation-protocol/111-off-mcar-contrast-h.md).
- **Hypothesis:** E196's (ticket 85, not settled at K: C = −0.0097 [−0.0183, −0.0011], by seed −0.0137, +0.0024,
  −0.0178): MAR's effect on the downstream standing of the default's fill is lower on `kr-vs-kp`'s first gap draw than
  on its three later draws, the fill now being H (the loss checkpoint, no calibration). Expectation (percent, the
  lead's guess, before the first cell): not settled about 60,
  confirmed about 20, equivalent about 15, reversed about 5. Not a replication: the same 72 trajectories as E196, whose
  K read is published; the call is about H only and does not revise E196's.
- **Scenarios:** a second readout of E196's 72 trainings: its 24 variants (four MAR gap draws `marf`/`marfd<k>` and
  their controls `marfctl`/`marfctld<k>` at 20, 40 and 60nan) × seeds 4409/8243/4673, each with its recorded
  configuration (a control pinned to its MAR sibling's) and E219's recipe (`--decode_checkpoint loss
  --decode_calibration none --score_induced_checkpoint --score_calibrated`), decode patience 0, on gorgona8 card 0,
  four cells at a time in E196's deal, 2 threads a cell (derived, not recorded). Tag `experiment =
  off-mcar-contrast-h-2026-12-11`, `arm = default`. Then E196's CPU cells (forest and logistic regression on the H
  runs' fold ledgers, 4 threads) in the chain after the GPU. About 5.5 to 9 h of GPU (8.6 h at E196's walls) and 1 h
  of CPU.
- **Measures and decision rule:** E196's, word for word but for the readout: D = [F1(H) − F1(missing)] under MAR minus
  the same under the control, per (seed, fold); primary C = D(draw 1) − D(draws 2 to 4), 15 replicates, plain 95% t
  interval with every seed agreeing, margin 0.01: confirmed / reversed / not confirmed (equivalent) / not settled,
  "fragile" and "beyond the margin" as E196. Secondary and beside lines as E196 (each draw's D, draws 2 to 4, all four;
  draw 1 against each later draw, forest means, logistic, the imputation side at H). E196's printed read beside,
  labelled K at 20 and 40nan and KC at 60nan, never pooled or differenced; never pooled with E192 to E194. Gate: E219's
  equality counts against E196's recorded runs (epochs, K and KC beside, baselines; KC on the 24 cells at 60nan only),
  informational, printed by the read, which says "the same trajectories" only when they are all equal; E196's pair
  gate blocks the CPU cells and the read, as do the full checks, a partial set and a stale cell. No default change and
  no ADR.
- **Results:** read once on gorgona8 at 28159eb, exit 0, sha256 `59cc293c6cfb…`; 72 cells, the gate equal on every line.
  C = D(draw 1) − D(draws 2 to 4) at H −0.0133 [−0.0206, −0.0059] (corrected [−0.0302, +0.0036]), by seed −0.0172,
  −0.0028, −0.0197: **confirmed (fragile)**, not beyond the margin. Logistic beside −0.0052, not settled. Draws 2 to 4
  +0.0046 (MAR raises the fill's standing, fragile); all four +0.0013, equivalent. E196's printed K/KC read beside:
  −0.0097, not settled (seed 8243 +0.0024). H better than the bar on 11 of 12 per mechanism.
- **Conclusion:** at H, on `kr-vs-kp`'s four fixed MAR draws, the first draw lowers MAR's effect on the forest's
  standing of the fill relative to the later draws, with every seed agreeing but the corrected interval including 0.
  About H only; E196's "not settled" stands as read; nothing is pooled with E192 to E196. No default change, no ADR.
- **Sources:** ticket 111; `scripts/experiments/off_mcar_contrast_h_run.py`, `off_mcar_contrast_h_report.py`,
  `off_mcar_contrast_h_chain.sh`; state `/scratch2/diogoneiss/trident-2026-12-11-off-mcar-contrast-h` on gorgona8.
- **2026-12-11 17:48 GMT-3, launched (no score):** gorgona8 from 17:46 at 44a9d91, four queues on card 0; four RUNNING
  parents, host gorgona8, `loss`/`none`. Ticket 111.
- **2026-12-11 18:16 GMT-3 (no score):** first four cells done 18:14; `--checks --partial` passed, gate equal on 4 of 4
  on every line; in 20 of 20 folds the loss and induced epochs differ and the ledger holds a different fill on the same
  cells and truths, so the CPU cells read H's fill. GPU end about 02:10 on 2026-12-12.
- **2026-12-12 01:28 GMT-3, chain ended, full checks (no score):** 72 GPU cells and 72 CPU cells done, none failed, freeze
  held (01:26). `--checks` passed on 72 with the store; the gate equal on every line (72 of 72; KC 24 of 24); ledgers
  hold H's fill in 358 of 360 folds, one equal-epoch fold identical and one differing only by the recorded run's
  calibration; artifacts byte-equal 72 of 72. Ticket 111.
- **2026-12-12 01:34 GMT-3, read once and Outcome:** confirmed (fragile). Ticket 111.

### E225 · At H, is the 10,000-row decoder's loss on `mimic-wide` still rows, not steps? (pre-registered 2026-12-11 23:48 GMT-3)

- **Status:** done 2026-12-12 (read once 05:04 GMT-3), refuted; pre-registered 2026-12-11 23:48 GMT-3. On the user's go of 2026-12-09 ("concordo com tudo,
  va" to the plan, whose decision 5 amended ADR 0024: H headline, K and KC beside) and the user's decision of
  2026-12-11, about 23:04 GMT-3: "mimic-wide em H". T86. Step 2 of the plan
  [2026-12-09-h-replication](plans/2026-12-09-h-replication.md) (mimic-wide's capped arms). Ticket
  [mimic/18](tickets/mimic/18-wide-table-matched-steps-h.md).
- **Hypothesis:** E180's (mimic/17, refuted at M and K: "rows" on both primaries), at H: part of the 10,000-row
  decoder's loss is steps, S better than C on both primaries. Expectation (the lead's guess, before the first cell):
  refuted about 75, mixed about 20, supported about 5.
- **Scenarios:** E180's three arms (F the full table, C 10,000 rows, S 10,000 rows at the full table's optimizer
  steps) on `mimic-wide_natural`, `mimic-wide-donor_tmatch_20nan` and `mimic-wide-donor_mcar_20nan`, seeds 42/7/13: 27
  cells, all trained fresh on medusa1 with E180's configurations but `--decode_checkpoint loss --decode_calibration
  none`, M (natural) or K and KC (donor) scored beside on the same trajectory. Eight queues, four a card, 2 threads a
  cell. Tag `experiment = mimic-wide-steps-h-2026-12-11`. About 10 to 20 h.
- **Measures and decision rule:** E180's, unchanged but for the readout: per variant C − F, S − C, S − F on
  `impute_score` at H, fold-pair rule with seed agreement, margin 1% of F's mean, and E180's table of readings;
  primaries natural and `tmatch`: supported if both read "steps" or "both", refuted if both read "rows", mixed
  otherwise. Beside: the same at M/K/KC on these cells, E180's printed readings, E178's TabPFN means (not paired).
  Read once on gorgona8 after the copy. No default change and no ADR.
- **Results:** 27 of 27 cells on medusa1, none failed; read once on gorgona8, 05:04 GMT-3 at `ddc47ad`, printout
  sha256 `1fed1b44…` (ticket mimic/18's Outcome). At H, `impute_score`, fold-pair t with seed agreement:
  | variant | F | C | S | C − F | S − C | S − F | share recovered | reading |
  |---|---|---|---|---|---|---|---|---|
  | natural (primary) | 0.6654 | 0.6818 | 0.6854 | +0.0164 [+0.0157, +0.0171] | +0.0036 [+0.0026, +0.0047] | +0.0200 [+0.0192, +0.0209] | −22% | rows |
  | `tmatch` (primary) | 0.9087 | 0.9195 | 0.9215 | +0.0108 [+0.0096, +0.0120] | +0.0019 [+0.0005, +0.0033] | +0.0127 [+0.0114, +0.0141] | −18% | rows |
  | `mcar` (secondary) | 0.7176 | 0.7312 | 0.7335 | +0.0136 [+0.0118, +0.0154] | +0.0023 [+0.0009, +0.0037] | +0.0159 [+0.0144, +0.0174] | −17% | rows |

  Every seed agrees on every contrast. Beside, no call: "rows" on these cells at M (natural), K and KC (donor);
  E180's readings (gorgona8, its readout) "rows" on all three, set beside, not differenced (another machine).
  TabPFN v2 beside as printed, not paired: F −0.0990, −0.0575, −0.0040; C −0.0826, −0.0467, +0.0096.
- **Conclusion:** refuted (expectation refuted about 75): at H too, the 10,000-row decoder's loss on `mimic-wide` is
  the rows; the full table's steps make the capped arm slightly worse, not better. E180's sentence holds at the
  deployable readout. `mimic-wide` only, seeds 42/7/13, medusa1; no default change and no ADR.
- **Sources:** ticket mimic/18; `scripts/experiments/mimic_wide_steps_h_run.py`, `mimic_wide_steps_h_report.py`,
  `mimic_wide_steps_h_chain.sh`; state `/scratch/diogoneiss/trident-2026-12-11-mimic-wide-steps-h` on medusa1, copied to
  `/scratch2/diogoneiss/trident-2026-12-11-mimic-wide-steps-h/medusa1/results` on gorgona8.
- **2026-12-11 23:49 GMT-3, launched (no score):** medusa1 from 23:48 at 643ca4b, eight queues, four cells a card; 8
  RUNNING parents, host medusa, `loss`/`none`. Ticket mimic/18.
- **2026-12-12 01:20 GMT-3 (no score):** first cell done 01:15 (87 min, a matched-steps cell); copied, `--checks
  --partial` passed on gorgona8 with the store and E180's configuration and cell counts. Ticket mimic/18.
- **2026-12-12 05:02 GMT-3 (no score):** chain ended 04:59, 27 done, 0 failed, freeze held; copied, md5 lists equal (486
  files), `--checks` passed on 27 of 27 with the store and E180's runs, artifacts' sha256 equal 27 of 27, no dead
  parent. Ticket mimic/18.

### E226 · Do H's and TabPFN v2's fills hold on a distributional score that sees the rows (E182's sliced Wasserstein)? (pre-registered 2026-12-12 00:38 GMT-3)

- **Status:** done 2026-12-12 (read once 00:38 to 00:55 GMT-3), Primary 1 mixed, Primary 2 supported; pre-registered 2026-12-12 00:38 GMT-3. On the user's request of 2026-12-11 about 23:04 GMT-3
  ("seria legal tambem ter algo prs rodar as outras metricas como sliced wasserstein no tab pfn") and decision of
  2026-12-12 about 00:20 GMT-3 ("E174 com H e 0b (Recomendado)"). T86; step 0b's sliced level of the plan
  [2026-12-09-h-replication](plans/2026-12-09-h-replication.md) (not its downstream part). Ticket
  [imputation-protocol/112](tickets/imputation-protocol/112-tabpfn-sliced-h.md).
- **Hypothesis:** (1) at H, TRIDENT is not worse than the best strong baseline on `sw_score` (E182's at Kc: mixed);
  (2) H is not worse than TabPFN v2 on `sw_score`. Expectation: (1) mixed about 60, supported 30, refuted 10; (2)
  refuted about 50, mixed 35, supported 15. E223's fresh H on medusa1 (worse than the strong tier on 7 of 26) was
  seen before writing them.
- **Scenarios:** no training: E174's H ledgers and TabPFN v2 cell files on the 26 MCAR variants, seeds 101/202/303
  (78 units, gorgona8), scored by E182's `sliced_run.run` unchanged (group `reference`); E182's strong refits read as
  they are (six tables fitted on medusa1, disclosed).
- **Measures and decision rule:** E182's: per variant fold-pair rule with seed agreement, margin 0.01 of the
  opponent's mean; over the variants the shuffled control passes (0.10), supported if H worse on a quarter or fewer,
  refuted on half or more, mixed otherwise, inconclusive under 13. Two calls never merged; `dist_score`,
  `impute_score` and TabPFN − strong secondary; E182's Kc call beside; a labelled reprint without `biodeg`. No default
  change and no ADR.
- **Results:** read once on gorgona8 at 8c59257, exit 0, sha256 `00916062d225…`; the control passes on all 26.
  Primary 1, H − the best strong baseline on `sw_score`: better 12 / no difference 5 / worse 9, **mixed** (without
  `biodeg` 10 / 5 / 8 of 23, mixed); worse on the four `credit-g` variants, `biodeg_80nan`, `vehicle_80nan`,
  `spambase_20nan`, `electricity_80nan`, `pendigits_80nan`. Primary 2, H − TabPFN v2 on `sw_score`: better 14 / no
  difference 7 / worse 5, **supported** (without `biodeg` 13 / 5 / 5 of 23, supported); worse on `kc2_20nan`,
  `kc2_40nan`, `vehicle_20nan`, `vehicle_40nan`, `electricity_80nan`. Beside: H − TabPFN on `dist_score` 12 / 8 / 6,
  on `impute_score` 8 / 7 / 11. Post-read check: H − TabPFN on `impute_score` equals E174's printed means on all 26. TabPFN − strong, secondary: `sw_score` 10 / 6 / 10,
  `dist_score` 10 / 2 / 14, `impute_score` 16 better / 7 none / 1 equivalent / 2 worse.
- **Conclusion:** at H, TRIDENT's fill stands against the strong tier on the rows' sliced distance as Kc's did in E182 (mixed),
  and is not behind TabPFN v2's on it on 21 of 26 variants (supported), while TabPFN leads on `impute_score` on 11. No
  default change, no ADR; step 0b's downstream part stays the user's.
- **Sources:** ticket 112; `scripts/experiments/tabpfn_sliced_report.py`; E174's state
  `/scratch/diogoneiss/trident-2026-11-10-hybrid-thesis-seeds`, E182's `/scratch/diogoneiss/trident-2026-11-18-sliced/csv`;
  scores under `/scratch2/diogoneiss/trident-2026-12-12-tabpfn-sliced-h/csv` on gorgona8.
- **2026-12-12 00:58 GMT-3, read once and Outcome:** Primary 1 mixed, Primary 2 supported. Ticket 112.

### E227 · Does H's fill help a downstream forest more than leaving the gaps, and does E186's split by table hold at H? (pre-registered 2026-12-12 09:12 GMT-3)

- **Status:** done 2026-12-12 (read once 10:00 GMT-3), call 1 no difference, call 2 holds; pre-registered 2026-12-12 09:12 GMT-3. On the user's decision of 2026-12-12 about 08:44
  GMT-3 ("quero fazer isso", to "a parte downstream do sliced do passo 0b, que é a célula do E186 em H"). T86; step
  0b's downstream part of the plan [2026-12-09-h-replication](plans/2026-12-09-h-replication.md). Ticket
  [imputation-protocol/113](tickets/imputation-protocol/113-sliced-utility-h.md).
- **Hypothesis:** (1) at H, a forest on H's fill is ahead of one on the gaps left missing, pooled (E186 at K:
  +0.0033, fragile); (2) E186's split by table holds at H. Expectation: (1) fill about 40, no difference 50, missing
  10; (2) holds about 65, partly 30, does not hold 5.
- **Scenarios:** no training: E186's downstream cell (`sliced_utility.run` unchanged) with E174's H ledgers in K's
  place, 26 MCAR variants × seeds 101/202/303 (78 files, gorgona8 CPU); fills missing, naive, H, truth; forest
  (primary) and logistic; `own` (primary) and `complete`. A second readout of E186's trainings (one trajectory), not
  a replication; never pooled with E186, E187 or E206.
- **Measures and decision rule:** call 1, F1(H) − F1(missing), forest, `own`, pooled per (seed, fold) over the 26,
  plain 95% t interval: fill / missing / no difference, fragile if the Nadeau–Bengio interval does not share it;
  call 2, of E186's 14 per-variant calls, holds if at least 10 repeat and none is opposite, does not hold if fewer
  than 7 repeat or two or more are opposite, partly otherwise (E187's thresholds). Beside: E186's printout with H,
  per-variant lines, H − K with no call, the lines without `biodeg`. No default change and no ADR.
- **Results:** read once on gorgona8 at `acb07c9`, exit 0, sha256 `4e5599b0…` (ticket 113's Outcome); the
  checkpoint-free forest rows equal E186's on every row. Call 1, pooled F1(H) − F1(missing), forest, `own`: −0.0016
  [−0.0063, +0.0031] (NB [−0.0124, +0.0092]), **no difference** (E186's K beside +0.0033, fragile). Call 2: of E186's
  14 calls H repeats 12 (3 fragile), opposite 0, no difference 2 (`electricity_40nan`, `credit-g_60nan`), **holds**.
  Outside the rule: `vehicle_80nan`, `pendigits_80nan` read missing, fragile. Without `biodeg`: pooled −0.0021, 11 of
  13 repeat. Beside: logistic +0.0330, `complete` forest +0.0428 (both H).
- **Conclusion:** at H the pooled gain of filling for a forest is not shown, and E186's split by table holds (fill
  helps on the numerical tables, leaving the gaps on `kr-vs-kp` 40 to 80nan and `credit-g_80nan`). A second readout
  of E186's trainings, not a replication. No default change, no ADR.
- **Sources:** ticket 113; `scripts/experiments/sliced_h_report.py`; E174's state
  `/scratch/diogoneiss/trident-2026-11-10-hybrid-thesis-seeds`; files under
  `/scratch2/diogoneiss/trident-2026-12-12-sliced-utility-h`.
- **2026-12-12 10:00 GMT-3 (no score):** 78 of 78 fits (09:12 to 09:22), `--checks` exit 0, the checkpoint-free forest rows equal
  E186's on every row, logistic rows equal too. Ticket 113.

### E228 · Is the occlusion map faithful on H, the deployable model? E78's and E88's designs at H (pre-registered 2026-12-12 10:20 GMT-3)

- **Status:** supported (both blocks); read 2026-12-14 02:44 and 03:37 GMT-3; pre-registered 2026-12-12 10:20 GMT-3. On the user's decision of 2026-12-12 about 09:59 GMT-3 ("1 na
  gorgona8, 2 na medusa1 (Recomendado)"). T38, T86. Ticket
  [imputation-interpretability/07](tickets/imputation-interpretability/07-occlusion-map-h.md).
- **Hypothesis:** the occlusion map is faithful on H: block a (E78's 40nan MCAR cells) and block b (E88's MNAR and
  MAR cells at 60nan). Expectation: a supported about 80, mixed 15, refuted 5 (gate yes about 85); b supported about
  65, mixed 30, refuted 5.
- **Scenarios:** 66 cells trained fresh on gorgona8 with ADR 0024's H recipe (K and KC beside), the map read in
  place on H after each fold (shown equal to the run's H ledger by `--check-h`). Block a 30 cells (E78's variants
  and seeds), block b 36 (E84's 12 shifted variants, 101/202/303). Four queues, block a then b, about 7 to 8 h.
- **Measures and decision rule:** E78's and E88's unchanged but for the readout: per real variant faithful if D's
  95% t interval lies above the 1% SESOI and every seed above 0, not faithful if below; a supported at 7 or more of 9
  and none not faithful, refuted at 4 or fewer; b supported at 10 or more of 12 and none not faithful, refuted at 5
  or fewer; mixed otherwise. Gate C on `synthblock_40nan` (AUROC above 0.8). K's counts beside, never differenced.
  No default change and no ADR.
- **Amendment (2026-12-13 21:25 GMT-3):** gorgona8 lost on 2026-12-12 at about 12:14 GMT-3; in the leader's last
  copy (11:57) 1 of block a's 30 cells had finished and 4 were training. State on gorgona8 only; not relaunched.
  Correction (2026-12-14 00:25 GMT-3): the cells are fresh trainings, so they could move to medusa1 with a new tag
  and state, on the user's go (ticket 07).
- **Amendment (2026-12-14 00:48 GMT-3):** moved to medusa1 on the user's go ("dou o ok para mover o e228 pra ca"):
  all 66 cells retrained there under new tags `occlusion-h-40nan-2026-12-14` and `occlusion-h-mechanisms-2026-12-14`,
  block a on card 0 and block b on card 1; the gorgona8 attempt (tags `-2026-12-12`) is abandoned and never read.
  New files only (`occlusion_h_medusa.py`, `run_occlusion_h_medusa_queue.sh`). No change to cells, seeds or rule.
- **Results:** on medusa1 (moved, 66 fresh cells). Block a faithful on 8 of 9 (`kc2_40nan` inconclusive, +0.008),
  gate C passed (AUROC 0.968); block b faithful on 11 of 12 (`kc2_probit_60nan` inconclusive). K (E78, E88): 9 of 9
  and 11 of 12.
- **Conclusion:** the map is faithful to H as to K at 40nan MCAR and at 60nan off MCAR; `kc2_40nan` is the one
  call that moves. No default change.
- **Sources:** ticket imputation-interpretability/07; `scripts/experiments/occlusion_map.py` (`--study e228a|e228b`),
  `run_occlusion_queue.sh`, `occlusion_h_chain.sh`; states `/scratch2/diogoneiss/trident-2026-12-12-occlusion-h-a` and
  `-b`.
- **2026-12-12 10:20 GMT-3 (no score):** chain launched on gorgona8 at 36f2266; four queues of block a; the store holds
  4 RUNNING parents, host gorgona8, `loss`/`none`; `letter_40nan` resolved with 4 layers (today's default, disclosed).
- **2026-12-12 11:48 GMT-3 (no score):** first cell done 11:46 (86 min); `--check-h --partial` passed, the map is read on H.

### E229 · Do the large-table defaults hold at H under MCAR? E104's, E116's and E109's trainings read again at H (pre-registered 2026-12-12 10:48 GMT-3)

- **Status:** in progress; pre-registered 2026-12-12 10:48 GMT-3. On the user's decision of 2026-12-12 about 09:59 GMT-3 ("1 na
  gorgona8, 2 na medusa1 (Recomendado)"). T86. Ticket
  [imputation-protocol/114](tickets/imputation-protocol/114-large-tables-h.md).
- **Hypothesis:** at H, P600 is better than M450 (ADR 0036, block P from E104; block Q from E109) and the bigger
  encoder better than the small one (ADR 0037, block E from E116), on pendigits and letter under MCAR. Expectation:
  P holds about 60, partial 30, does not hold 10; E holds 70, partial 25, does not hold 5; Q supported about 60.
- **Scenarios:** 54 cells, each a recorded cell retrained on its recording machine with its recorded configuration and
  ADR 0024's H recipe (K and KC beside): block P 24 (seeds 1357 gorgona8, 2468/3579 medusa1), E 24 (6161 gorgona8,
  7171/8181 medusa1), Q 6 (2121/3232/4343 medusa1). A gate compares K/KC beside and the checkpoint epochs with the
  record. medusa1 first (about 2 to 3 h), gorgona8 after E228 (about 5 to 6.5 h).
- **Measures and decision rule:** per variant second arm minus first on induced `impute_score` at H, relative, 15
  fold pairs, `report_common.verdict`, 1% SESOI; P and E hold if better on 3 or more of 4 and worse on none, do not
  hold if better on 1 or fewer or worse on any, partial otherwise; Q supported if better. Beside: masked cells, K and
  KC, H − K, the bar, epochs. Never pooled with E101 to E121 or E218. No default change and no ADR.
- **Amendment (2026-12-13 21:25 GMT-3):** gorgona8 lost on 2026-12-12 at about 12:14 GMT-3; medusa1's cells logged
  through it and failed from 12:32 (6 done, 32 failed). medusa1 leads since 2026-12-13 11:58 (epoch 6). The 32 cells
  were relaunched at 21:21 on the user's order, as designed; gorgona8's 8 units wait. No change to design or rule.
- **Results:** pending.
- **Conclusion:** pending.
- **Sources:** ticket imputation-protocol/114; `scripts/experiments/large_tables_h_run.py`, `large_tables_h_report.py`,
  `large_tables_h_chain.sh`; states `/scratch/diogoneiss/trident-2026-12-12-large-tables-h` (medusa1) and
  `/scratch2/diogoneiss/trident-2026-12-12-large-tables-h` (gorgona8).
- **2026-12-12 11:11 GMT-3 (no score):** medusa1 launched 10:49 at 11b37d1; smoke 4 of 4, `--checks` exit 0; four queues from 11:11.

### E230 · Is H's fill ahead of the four strong imputers by downstream PR AUC, as E203 found for K? E203's comparison on E208's H fills (pre-registered 2026-12-14 01:23 GMT-3)

- **Status:** leads in all three mechanisms; read once 2026-12-14 01:52 GMT-3; pre-registered 2026-12-14 01:23 GMT-3. On the user's go of 2026-12-14 about 00:45 GMT-3 ("ok, faça o 1 a
  4. dou o ok para mover o e228 pra ca", item 2). T86. Ticket
  [imputation-protocol/115](tickets/imputation-protocol/115-strong-utility-h.md).
- **Hypothesis:** a question. Does E203's lead of TRIDENT's fill (K) over missForest, condexp, SoftImpute and ICE
  hold at H? Expectation: leads under MCAR about 65, under MAR about 60, under MNAR about 50.
- **Scenarios:** E208's 66 units (22 variants, seeds 5311/6823/7457, five folds). H's fills are E208's ledgers. The
  four imputers are refitted per fold on medusa1's CPU as in E203. E146's logistic regression and MLP. No training,
  no K or KC (E208 was H only).
- **Measures and decision rule:** E203's. PR AUC (E202), mean of the two learners. Primary: per mechanism and
  imputer, H − imputer, `complete`, with the project's rule and no margin (12 calls). Per mechanism H leads if higher
  than 2 or more of 4 and lower than none, trails if lower than 2 or more and higher than none, neither otherwise.
  Macro-F1 beside; only a reversal carries a meaning. E203's sanity anchor. Lines without `biodeg` beside. Never
  pooled with E203.
- **Results:** H − imputer by PR AUC higher against all four under MCAR (+0.0043 to +0.0171) and MAR (+0.0061 to
  +0.0408); under MNAR higher against condexp, SoftImpute and ICE, no verdict against missForest (−0.0049 [−0.0107,
  +0.0008]). Macro-F1 beside: no reversal; MNAR missForest lower there (−0.0097). E208's rows reproduced exactly.
- **Conclusion:** E203's lead over the strong tier holds at H with the same pattern. No default change.
- **Sources:** ticket imputation-protocol/115; `scripts/experiments/strong_utility_h_run.py`; state
  `/scratch/diogoneiss/trident-2026-12-14-strong-utility-h` (medusa1).

### E231 · Does ADR 0018's bigger encoder at 20nan under MCAR hold at H (fresh seeds, on P600)? (pre-registered 2026-12-14 01:23 GMT-3)

- **Status:** holds; read once 2026-12-14 04:06 GMT-3; pre-registered 2026-12-14 01:23 GMT-3. On the user's go of 2026-12-14 about 00:45
  GMT-3 ("ok, faça o 1 a 4. dou o ok para mover o e228 pra ca", item 3). T86. Ticket
  [imputation-protocol/116](tickets/imputation-protocol/116-encoder-20nan-h.md).
- **Hypothesis:** the bigger encoder (4 layers, feed-forward 256, final norm) beats the small one at H (ADR 0024) on
  pendigits_20nan and letter_20nan under MCAR, on today's promoted configuration (P600, ADR 0036). E38 read it on K
  at 256/450 and cannot be read again; E229 does not cover 20nan.
- **Scenarios:** arms SMALL and BIG over each variant's promoted file, ADR 0024's recipe on every cell; seeds 2342,
  3453, 4564 (fresh); 12 cells on medusa1, card 1, two queues; tag `experiment=encoder-20nan-h-2026-12-14`.
- **Measures and decision rule:** per variant BIG − SMALL on the induced `impute_score` at H, relative, 15 fold
  pairs, `report_common.verdict`, 1% SESOI; holds if BIG is better on both and worse on none, does not hold if better
  on neither or worse on any, partial otherwise (E121's rule). Beside: masked, K and KC, H − K/KC per arm, arm
  against the bar, epochs, time.
- **Results:** BIG − SMALL at H −5.14% on `pendigits_20nan` and −6.34% on `letter_20nan`, both better, every seed;
  K −5.07/−6.30%, KC −7.10/−7.73% beside; H − K equivalent in every arm.
- **Conclusion:** ADR 0018's 20nan MCAR gain holds at H on P600 (co-tuned, disclosed). No default change.
- **Sources:** ticket imputation-protocol/116; `scripts/experiments/encoder_20nan_h_run.py` (runner, checks, read);
  tag `experiment=encoder-20nan-h-2026-12-14`; state `/scratch/diogoneiss/trident-2026-12-14-encoder-20nan-h`.

### E232 · Does H keep K's standing against missForest on E44's confirmation set? (pre-registered 2026-12-14 01:23 GMT-3)

- **Status:** some calls differ; read once 2026-12-14 01:24 GMT-3. Pre-registered before the read on the user's go of 2026-12-14 ("ok, faça o 1 a 4"). T86.
  Ticket [imputation-protocol/117](tickets/imputation-protocol/117-confirmation-h-missforest.md).
- **Hypothesis:** H, the deployable readout, keeps K's standing against missForest (12 / 1 / 2) on the 15 confirmation
  variants. Step 0b's confirmation block, missForest half; the tuned bar's half needs E42's files on gorgona8.
- **Scenarios:** E44's 45 runs (`confirmation-2026-10-17`, seeds 707/808/909), H beside K on one trajectory
  (DECODE_PATIENCE 0); missForest live on the same cells. Read from E44's tag only (not the ADR 0037 reruns). No
  training, CPU only, medusa1.
- **Measures and decision rule:** per variant, H − missForest on induced `impute_score`, 15 fold pairs, E44's verdict
  rule (t-interval and seed agreement, ±1% equivalence); the tally stated as is, no study-level threshold; 80nan apart
  and the across-tables Wilcoxon secondary; K − missForest and changed calls beside. Read once.
- **Results:** H − missForest better 10 / no difference 3 / worse 2 over 15 variants (K beside 12 / 1 / 2); at 80nan
  3 / 1 / 2; across tables 4 of 6 below zero, Wilcoxon p = 0.156. Moved: `vehicle_40nan` and `kc2_80nan`, better →
  no difference. Worse as at K: `vehicle_80nan` +0.0504, `biodeg_80nan` +0.0602.
- **Conclusion:** at H the confirmation set's line against the untuned missForest is 10 / 3 / 2, two wins fewer than
  K's; stated at H with K beside. Tuned bar's half waits for gorgona8. No default change.
- **Sources:** ticket imputation-protocol/117; `scripts/experiments/confirmation_h_missforest.py`; printout
  `/scratch/diogoneiss/e232-read.txt`.

### E233 · Does the occlusion map hold on H at 20nan and 80nan? E85's design read at H (pre-registered 2026-12-14 11:55 GMT-3)

- **Status:** 20nan supported, 80nan refuted; read once 2026-12-15 15:31 GMT-3; pre-registered 2026-12-14 11:55 GMT-3. On the user's go of 2026-12-14 ("Ok, rode", then
  "sim, siga" to pre-registering now and starting when the cards are free). T38, T86. Ticket
  [imputation-interpretability/08](tickets/imputation-interpretability/08-occlusion-map-grid-h.md).
- **Hypothesis:** the occlusion map is faithful on H at 20nan, and K's refutation at 80nan repeats on H. Expectation:
  20nan supported about 75, mixed 20, refuted 5 (gate yes about 85); 80nan refuted about 55, mixed 35, supported 10.
- **Scenarios:** E85's 60 cells (nine real tables and `synthblock` at 20nan and 80nan, E85's seeds), trained fresh
  on medusa1 with ADR 0024's H recipe (K and KC beside), the map read in place on H after each fold (shown equal to
  the run's H ledger by `--check-h`). Eight queues, four a card, started by a watcher once both cards hold no compute
  process for 10 minutes (another user's job held them at pre-registration); about 3 to 4 h once started.
- **Measures and decision rule:** E85's unchanged but for the readout, per rate on its own: per real variant
  faithful if D's 95% t interval lies above the 1% SESOI and every seed above 0, not faithful if below; supported at
  7 or more of 9 and none not faithful, refuted at 4 or fewer, mixed otherwise. Gate C on `synthblock_<rate>` (AUROC
  above 0.8). K's counts (E85: 8 of 9 at 20nan, 4 of 9 at 80nan) beside, never differenced. No default change and no
  ADR.
- **Amendment (2026-12-15 08:12 GMT-3):** the other user's queue held both cards for about 20 h; on the user's word
  ("assim que o processo dele parar por uns momentos pode lançar") the watcher launches at the first 5-second check
  with both cards free (`POLL`). It launched at 09:19 GMT-3. No change to cells, seeds or rule.
- **Results:** 60 of 60 cells, 09:20 to 15:17 GMT-3 on 2026-12-15, none failed; `--check-h` passed. 20nan faithful on
  9 of 9 (D top 3 +0.050 on `kc2` to +0.863 on `kr-vs-kp`), gate C AUROC 0.991; 80nan faithful on 4 of 9
  (`pendigits`, `letter`, `electricity`, `vehicle`), not faithful on `spambase`, `kc2`, `credit-g`, `biodeg`,
  `kr-vs-kp` inconclusive, gate C AUROC 0.840. K (E85): 8 of 9 and 4 of 9, AUROC 0.994 and 0.853.
- **Conclusion:** the map's per-rate pattern on H is K's: supported at 20nan, refuted at 80nan on the same tables.
  With E228, faithful on H at 20 and 40nan MCAR; 60nan MCAR waits for E234. No default change.
- **Sources:** ticket imputation-interpretability/08; `scripts/experiments/occlusion_h_grid.py`,
  `run_occlusion_h_grid_queue.sh`, `e233_wait_and_launch.sh`; state
  `/scratch/diogoneiss/trident-2026-12-14-occlusion-h-grid`.

### E234 · Does the occlusion map hold on H at 60nan MCAR? E79's design read at H (pre-registered 2026-12-15 11:31 GMT-3)

- **Status:** supported; read once 2026-12-15 18:02 GMT-3; pre-registered 2026-12-15 11:31 GMT-3. On the user's go of 2026-12-15 ("sim", to E234
  chained after E233 "pra não perdermos as gpus"). T38, T86. Ticket
  [imputation-interpretability/09](tickets/imputation-interpretability/09-occlusion-map-60nan-h.md).
- **Hypothesis:** the occlusion map is faithful on H at 60nan MCAR. Expectation: supported about 55, mixed 40,
  refuted 5 (E79 was at the bar); gate yes about 80.
- **Scenarios:** E79's 30 cells (nine real tables and `synthblock` at 60nan, E79's seeds), trained fresh on medusa1
  with ADR 0024's H recipe (K and KC beside), the map read in place on H after each fold (shown equal to the run's H
  ledger by `--check-h`). Eight queues, four a card, started by a chain when E233's queues end; about 1.5 to 2 h.
- **Measures and decision rule:** E79's unchanged but for the readout: per real variant faithful if D's 95% t
  interval lies above the 1% SESOI and every seed above 0, not faithful if below; supported at 7 or more of 9 and
  none not faithful, refuted at 4 or fewer, mixed otherwise. Gate C on `synthblock_60nan` (AUROC above 0.8). K's
  counts (E79: 7 of 9) beside, never differenced; read on its own, never pooled with E233. No default change and no
  ADR.
- **Amendment (2026-12-15 11:45 GMT-3, and notes at 12:29 and 13:02):** on the user's word ("a gpu 0 esta
  subutilizada") queues started by hand as each card freed (1 to 3 at 11:45, 4 at 12:29, 5 to 8 at 13:02) instead of
  all at once from the chain. Same cells, seeds, recipe and rule.
- **Results:** 30 of 30 cells, 11:45 to 17:29 GMT-3 on 2026-12-15, none failed; `--check-h` passed. Faithful on 8 of
  9 (D top 3 +0.019 on `credit-g` to +0.214 on `vehicle`), not faithful on none, `kc2` inconclusive (+0.008
  [−0.008, +0.024]); gate C AUROC 0.916. K (E79): 7 of 9 (`kc2`, `credit-g` inconclusive), AUROC 0.914.
- **Conclusion:** supported: on H the map is faithful at 60nan MCAR. With E228 and E233, the thesis states the map's
  faithfulness on H as "20 to 60nan, MCAR"; 80nan refuted on H as on K. No default change.
- **Sources:** ticket imputation-interpretability/09; `scripts/experiments/occlusion_h_sixty.py`,
  `run_occlusion_h_sixty_queue.sh`, `e234_after_e233.sh`; state
  `/scratch/diogoneiss/trident-2026-12-15-occlusion-h-60`.

### E235 · Does a decoder that can tell a real gap from its own masks read the gap pattern under MNAR, on H? E81's design read at H (pre-registered 2026-12-15 18:41 GMT-3)

- **Status:** A supported, B stands; read once 2026-12-15 21:15 GMT-3; pre-registered 2026-12-15 18:41 GMT-3. On the user's go of 2026-12-15 ("rode!", to the
  lead's "Sigo com o E81?"). T38, T86. Ticket
  [imputation-interpretability/10](tickets/imputation-interpretability/10-gap-reliance-h.md).
- **Hypothesis:** on H as on K, the null arm (`--decode_gap_token null`) reads the gap pattern under moderate
  self-masking and not under MCAR, and is less accurate than the mask arm everywhere. Expectation: A mixed about 55,
  supported 25, refuted 20; B "stands" about 85.
- **Scenarios:** E81's 66 cells (biodeg at 60nan at MCAR and probit slopes 0.25/0.5/1.0/2.0; `vehicle`, `kc2`,
  `spambase` `_probit_60nan` with their MCAR twins; arms null and mask; seeds 101/202/303), trained fresh on medusa1
  with ADR 0024's H recipe (K and KC beside); on arm null, S read in place on H after each fold (shown equal to the
  run's H ledger by `--check-h`). Eight queues; 1 to 4 on card 0, 5 to 8 on card 1 once another user's process leaves
  it (or on card 0 after 1 to 4). About 2 to 2.5 h with both cards.
- **Measures and decision rule:** A (primary, E81's rule on S, SESOI 0.01 scaled units): supported if S at slope 2.0
  lies above +0.01 with every seed above 0 and S at MCAR does not lie above +0.01; refuted if S at slope 2.0 does not
  lie above 0; mixed otherwise. B (ADR 0014 under MNAR, on H): per variant null − mask on H's induced `impute_score`,
  fold-paired, 1% SESOI of the mask arm; over the seven MNAR variants "stands" if null is better on none, otherwise
  back to the user with the variants named. K's E81 results (mixed; null worse on 11 of 11) beside, never differenced.
  No default change and no ADR.
- **Results:** 66 of 66 cells, 18:41 to 21:05 GMT-3 on 2026-12-15, none failed; `--check-h` passed. A: S at slope
  2.0 +0.1112 [+0.1036, +0.1189], at MCAR −0.0023 → supported. B: null − mask on H worse on 7 of 7 MNAR variants
  (+0.020 to +0.119), better on none → stands. Dial on H −0.002, +0.020, +0.035, +0.078, +0.111, strictly rising (K in
  E81 collapsed to +0.005 at slope 2.0). Mask arm's H equals E234's on 12 cells to 0.0.
- **Conclusion:** on H the null decoder reads the gap pattern under self-masking, rising with the tilt, and not under
  MCAR; E81's mixed was K's collapse at slope 2.0. Reading it does not pay: ADR 0014's mask default stands under MNAR
  on H. No default change.
- **Sources:** ticket imputation-interpretability/10; `scripts/experiments/gap_reliance_h.py`,
  `run_gap_reliance_h_queue.sh`, `e235_card1_when_free.sh`; state
  `/scratch/diogoneiss/trident-2026-12-15-gap-reliance-h`.

### E236 · Does TRIDENT v2 beat v1, the baselines and TabPFN v2 on held-out tables and seeds? (pre-registered 2026-12-17 GMT-3)

- **Status:** done (mixed), closed 2026-12-19; pre-registered 2026-12-17 GMT-3. On the user's go of 2026-12-17 ("congelar o TRIDENT v2 =
  `b2-pretrain` ... partir agora para a bateria confirmatória limpa"). Ticket
  [imputation-protocol/118](tickets/imputation-protocol/118-trident-v2-confirmation.md).
- **Hypothesis:** the v2 bundle (`configs/v2.json`: H, fold preprocessing, row masking, PLE + GELU, pre-training
  300/450), chosen in exploration, beats v1 (`configs/v1.json`) and the live baselines, and at least ties TabPFN v2, on
  tables and seeds the exploration never touched.
- **Scenarios:** Block 1, the 12 OpenML tables of E197/E198/E200 × MCAR 20–80nan × seeds 7001–7003, v2 and v1 (144
  runs each), TabPFN v2 offline, ReMasker (paper rule) on the 8 numerical tables; Block 2, pendigits, letter, vehicle,
  biodeg, the same arms plus a four-row ablation (v1, + row mask, B2, v2) and a dedicated timing pass; Block 3, the
  same four tables at `marf_60nan` and `probit_60nan`; Block 4, MIMIC-IV natural and tmatch variants, held for the
  fixed-bounds rebuild on gorgona8.
- **Measures and decision rule:** per variant a Nadeau–Bengio 95% interval on 15 fold pairs of `impute_score`;
  across tables a Wilcoxon over per-table mean relative gaps, Holm across opponents; panel RMSE, MAE, macro-F1,
  `dist_score`, time. Block 1 supported if p < 0.05 with v2 ahead, MAE and `dist_score` not worse, and v2 worse on at
  most 3 of 48 variants; refuted if p < 0.05 the other way or worse on more than 12; else mixed. Blocks 2–3 on
  per-variant tallies (ticket). Read once per block.
- **Amendment 2026-12-17 (before any read):** the primary p is unadjusted, Holm over the five opponents; the MAE
  gate over the 10 tables with numerical cells; macro-F1 (4 tables) and ReMasker's power stated; Block 3 pooled (ticket).
- **Amendment 2026-12-17 17:44 GMT-3 (user's word, before any read):** TabPFN v2 also on Blocks 2–3 (offline, same
  folds); the timing pass widened to v1, TabPFN v2 and ReMasker, with `fit_seconds` and `impute_seconds` apart
  (`scripts/explore/timing_cell.py`, after the queue empties); the read adds per-table, per-rate, per-table-type and
  pendigits/letter breakdowns, all descriptive (ticket).
- **Amendment 2026-12-17 18:31 GMT-3 (before the timing pass ran):** timing read per arm as the median fold, TRIDENT's
  inference as a [forward passes, impute window] bracket; the card polled every 30 s; the pass keeps no score (ticket).
  Then, on the user's word: `impute_seconds` is TRIDENT's forward passes alone; `fit`/`predict`/`total_seconds` per arm;
  `exclusive` per item; the pass runs only on a card free of other users' jobs, else the user is asked (ticket).
- **Results (partial, Block 1, read once 2026-12-18 07:25 GMT-3;
  [report](reports/e236-block1.md)):** 144 / 144 runs per arm, no FAILED. Primary call v2 against v1 **mixed**:
  median gap −0.3%, Wilcoxon p = 0.569 over 12 tables, MAE and `dist_score` gates pass, variants 9 better / 34 none /
  5 worse of 48. v2 ahead of the bar (Holm p = 0.012), missForest (0.031) and ReMasker (0.031); no call against
  `strong_live` (0.233) or TabPFN v2 (+2.1% for v2, Holm p = 0.054, 3 / 22 / 23). At 80nan v2 against v1 6 / 6 / 0.
  v2's summed fold time 2× v1's (indicative). On the user's word, the full v2 bundle is not promoted; no ADR before
  Blocks 2–4 are read (ticket). **Blocks 2–3, read once 2026-12-18 09:20 GMT-3** ([Block 2](reports/e236-block2.md),
  [Block 3](reports/e236-block3.md)), no FAILED: Block 2 v2 against v1 mixed (5 / 10 / 1 of 16), bar supported,
  missForest, `strong_live` and TabPFN v2 mixed (TabPFN 5 / 6 / 5); ablation v1 + row against v1 5 / 7 / 4, B2
  against v1 + row 5 / 11 / 0, v2 against B2 0 / 11 / 5. Block 3 v2 against v1 refuted (1 / 5 / 2 of 8), bar,
  missForest, `strong_live` supported, TabPFN v2 mixed (2 / 4 / 2). **Block 4 (MIMIC-IV, descriptive), read once 2026-12-18 21:19 GMT-3**
  ([report](reports/e236-block4.md)), 18 / 18 runs per arm, no FAILED: v2, v1 and B2 nearly tie (v2 against v1
  0 / 6 / 0, B2 against v2 0 / 6 / 0, B2 against v1 0 / 5 / 1, worse on `mimic-wide-donor_tmatch_20nan` by 0.3%) at summed fold hours 32.1 / 18.6 / 12.2; v2 ahead of missForest 6 / 0 / 0, the bar
  and `strong_live` 3 / 3 / 0 each, TabPFN v2 plain 4 / 1 / 1 (−5.2%), TabPFN v2 PM on the natural variants 1 / 2 / 0
  (−1.0%; MAE +5.3%, PM ahead). Limitations: cohort-level percentile clip; TabPFN's 10,000-row context cap on `mimic-wide`.
- **Amendment 2026-12-18 10:16 GMT-3 (user's word, before any Block 4 cell ran):** Block 4 runs now on medusa1's
  MIMIC-IV tables (checksums as `datasets/external_tables.sha256`), declaring their cohort-level 0.5/99.5 percentile
  clip (`build_mimic.py`) as a limitation; arms v2, v1 and B2, TabPFN v2 plain and with 20% NaN in its context on the
  natural variants; descriptive (ticket).
- **Timing pass (read 2026-12-19, [report](reports/e236-timing.md)):** 20 / 20 items, all `exclusive=true`. Training:
  B2, v1 and v2 cost the same within 17% (B2 / v1 0.93–1.01×, v2 / v1 0.87–0.92×); Block 1's 2× summed hours for v2
  came from shared cards. ReMasker trains 4.0–7.0× longer than B2. Inference: TabPFN v2's predict is 419–1,532× B2's
  forward passes; ReMasker's 1.2–3.1×; from scratch (train plus impute) TabPFN v2 takes 0.08–0.59× B2's time (ticket).
- **Amendment 2026-12-19 00:57 GMT-3 (user's go, before any timing number was read):** card 0 stays exclusive to the
  timing pass while E237 runs beside it on card 1 (card 0's queue daemon stopped until the pass ends); stated beside the
  timing numbers (ticket).
- **Conclusion:** v2 does not beat v1: mixed on Block 1 (the primary call), mixed on Block 2, refuted on Block 3, tied
  on MIMIC-IV; both are ahead of the bar, missForest and ReMasker and behind TabPFN v2 without a call. The Block 2
  ablation pointed at B2 (v2 without pre-training), replicated as a tie in E237; the timing pass found the three
  arms equally costly to train. The user's decision of 2026-12-19: B2 under the protocol is the imputation reference
  ([ADR 0039](adr/0039-the-imputation-protocol-and-b2-as-its-reference-configuration.md)); no code default moves.
- **Sources:** ticket imputation-protocol/118; `configs/v1.json`, `configs/v2.json`; `scripts/explore/cell.py`,
  `card_daemon.sh`, `tabpfn_cell.py`, `scoreboard.py`; MLflow tags `stage=confirm`, `experiment=e236-*`; state
  `/scratch/diogoneiss/explore/e236-*`.

### E237 · Does B2 (v2 without pre-training, 750 decode epochs) beat v1 and v2 on E236's Blocks 1 and 3? (pre-registered 2026-12-18 GMT-3)

- **Status:** done (mixed), read 2026-12-19; pre-registered 2026-12-18 GMT-3, on the user's go of 2026-12-18 ("quero avaliar o braço
  congelado `B2` ... também nos Blocos 1 (144 células) e 3 (24 células)"). Ticket
  [imputation-protocol/119](tickets/imputation-protocol/119-b2-follow-up.md). A follow-up of E236; E236's Outcome is
  unchanged.
- **Hypothesis:** B2 (`configs/v2.json` with `EPOCHS_PRE` 0, `EPOCHS_DECODE` 750), better than v1 + row on 5 of 16
  Block 2 variants and worse on none, and v2 worse than B2 on 5 of 16, beats v1 and v2 on E236's Block 1 and Block 3.
- **Scenarios:** B2 on Block 1 (12 tables × MCAR 20–80nan × seeds 7001–7003, 144 runs) and Block 3 (`pendigits`,
  `letter`, `vehicle`, `biodeg` × `marf_60nan`, `probit_60nan` × the same seeds, 24 runs), same folds; v1, v2, the
  live baselines, TabPFN v2 and ReMasker reused from E236.
- **Disclosures:** not held out for B2: Blocks 1 and 3 were read for every other arm, and B2 was picked from Block 2's
  ablation; B2 against v2 changes pre-training and decode epochs together (ticket).
- **Measures and decision rule:** E236's. Block 1: two calls with E236's primary rule, B2 against v1 and B2 against v2,
  Holm over the two; B2 against the five opponents with Holm over five. Block 3: E236's tally rule pooled over 8
  variants. Read once after all 168 runs (ticket).
- **Amendment 2026-12-18 11:09 GMT-3 (user's word, before any E237 cell ran):** held; the 168 cells wait outside the queue
  until the user's go, to leave the cards to another user after Block 4 (ticket).
- **Amendment 2026-12-19 00:34 GMT-3 (user's go, before any E237 cell ran):** resumed; the cells return to the queue
  when E236's timing pass ends, on the same `src/`; the read adds B2 against each Block 1 baseline, descriptive
  (`e236_baselines.py --e237`) (ticket).
- **Results (read once 2026-12-19 06:46 GMT-3;** [Block 1](reports/e237-block1.md), [Block 3](reports/e237-block3.md),
  [baselines](reports/e237-block1-baselines.md)**):** 168 / 168 runs, no FAILED. Block 1: B2 against v1 **mixed**
  (−0.1%, Holm p = 0.939, 6 / 37 / 5), against v2 **mixed** (+0.3%, Holm p = 0.939, 1 / 46 / 1); `dist_score` gates
  favour B2 (p = 0.034 and 0.0005). Opponents: B2 ahead of the bar (Holm p = 0.024), missForest (0.048), ReMasker
  (0.031); no call against `strong_live` (0.266) or TabPFN v2 (+2.5%, 0.054, 3 / 20 / 25). Block 3: against v1 mixed
  (1 / 7 / 0), v2 mixed (3 / 5 / 0), bar supported (6 / 2 / 0), TabPFN v2 mixed (2 / 4 / 2). Summed fold hours, Block 1:
  B2 11.4, v1 14.3, v2 28.9 (indicative).
- **Conclusion:** B2 ties v1 and v2 on accuracy at the lowest cost and the best `dist_score`; like them it is ahead of
  the bar, missForest and ReMasker and behind TabPFN v2 without a call. Not held out for B2 (ticket).
- **Sources:** ticket imputation-protocol/119; `configs/v2.json`; `scripts/explore/cell.py`, `card_daemon.sh`,
  `e236_read.py`; MLflow tags `stage=confirm`, `experiment=e237-*`; state `/scratch/diogoneiss/explore/e237-*`.

### E238 · Stronger baselines on the E236 folds, and a short downstream reading (pre-registered 2026-12-19 GMT-3)

- **Status:** done (B2 ahead of MaCoDE, ReMasker and not-MIWAE on `impute_score`; Front 2 descriptive), read
  2026-12-19/20; pre-registered 2026-12-19 GMT-3, on the user's go of 2026-12-19 ("Frente 1 · Mais baselines
  fortes nas mesmas dobras (fold_preprocessing=fold, seeds 7001–7003)"; "Frente 2 · Avaliação downstream curta
  (classificação + clustering)"). Ticket
  [imputation-protocol/120](tickets/imputation-protocol/120-baselines-and-downstream.md). E236's and E237's rules and
  Outcomes are unchanged; ADR 0039 stands; B2 (`configs/b2.json`) is frozen and not retrained; no configuration or
  default is chosen from E238.
- **Hypothesis:** the question is where B2 stands against three further deep rivals refit on E236's folds, and whether
  its `impute_score` standing carries over to a classifier and a clustering read on the filled test folds.
- **Scenarios:** Front 1, all rivals refit per training fold under fold preprocessing, seeds 7001–7003, 5 folds, mean/mode
  logged and checked against the B2 runs at rtol 1e-6 before any read: MaCoDE on Blocks 1–4 (234 items; ticket 07's
  settings with declared departures: inductive fit, posterior-mean fill, PyTorch's default `dim_feedforward`);
  ReMasker (paper rule) on Blocks 2–3 (72 items; the 18 `letter` items on the SONIC SLURM cluster), not on Block 4 (the user's decision: ReMasker only on purely numerical tables); not-MIWAE on Block 3
  `probit_60nan` (12 items, CPU; `notmiwae_mean` primary, draws beside). Fill-only refits for Front 2: ReMasker on Block
  1's 8 numerical tables at 60/80nan (48), TabPFN v2 on the downstream scenarios (108). Front 2, 108 (variant, seed)
  units × 5 folds (Block 1 and Block 2 at 60/80nan, Block 3 `probit_60nan`): truth, the five classics, B2 (ledger
  fills), TabPFN v2, ReMasker, MaCoDE; logistic regression, MLP and random forest fitted on truth-filled non-test rows
  (macro-F1, PR-AUC), KMeans fitted the same way, the same centroids for every fill (ARI against the truth partition; the user approved this and the descriptive Front 2 on 2026-12-19).
- **Disclosures:** nothing is held out: every table and seed was read in E236/E237 and B2 was chosen after Block 2;
  the rivals' settings were seen on Block 2–3 tables under other seeds (E48, E157–E160, E73); these seeds leave no
  untouched confirmation set; the downstream slice was chosen after reading `impute_score`; GPU refits drift from
  E236's recorded scores (ticket).
- **Measures and decision rule (the agent's choice, E236's machinery):** per variant a Nadeau–Bengio 95% interval on
  15 fold pairs of `impute_score`, B2 against the rival. MaCoDE Block 1: Wilcoxon over the 12 tables' mean relative
  gaps, alpha 0.05, a family of one, "B2 ahead / behind / no call", tally of 48 beside. Blocks 2–3 (MaCoDE, ReMasker)
  and not-MIWAE: E236's tally rule. MaCoDE Block 4 descriptive. MAE and `dist_score` beside (`dist_score` missing for
  MaCoDE's three Block 4 natural variants, which export no fills). Front 2 descriptive, no
  call: per scenario and method, the median over variants of B2 − method and per-variant Nadeau–Bengio better/worse/none counts;
  preview (truth, classics, B2, TabPFN v2) then full read, the preview not revised. Read once per stage; FAILED
  items reported, not rerun without the user's go (ticket).
- **Amendment 2026-12-19 13:37 GMT-3 (before any read; no E238 score seen):** Front 2's GPU fills are checked against
  the offline CSV of the same fit, `impute/induced/baseline/<m>/impute_score`, rtol 1e-6, atol 0; the full stage is a
  separate CSV set (truth, B2, ReMasker, MaCoDE), so preview rows are never recomputed; two extra stops per fold
  (observed test cells equal the sibling's, categorical fills spelt as a truth value); each Front 2 read prints its
  refit's drift from E236's recorded scores (TabPFN v2 at the preview, ReMasker Block 1 at the full read). Front 1:
  a stage is also stopped by a call-bearing `impute_score` that is not finite on a fold; a variant with a reported
  problem (mismatch, FAILED) is excluded and reported once the user names it, n stays the block's full count and the
  Block 1 Wilcoxon runs over the tables left (ticket).
- **Amendment 2026-12-20 01:47 GMT-3 (the user's go: "aplique a correção"; committed in `69c435b`), before any MaCoDE
  read:** 4 MaCoDE items FAILED (`cmc_60nan` s7001, `cmc_80nan` s7001–s7003) on a training batch with no cell to
  predict (`loss.backward()` on a constant zero loss); `src/training/macode.py` now skips such a batch (`69c435b`),
  changing no finished item, and the 4 items were rerun from a snapshot of that commit; the other 230 stand (ticket).
- **Amendment 2026-12-20 12:10 GMT-3 (after closure; the user's request: "quero o painel 100% completo nos 4 blocos
  para todos os 13 baselines"), pre-registered before any export; Status, Results and Conclusion unchanged:** a
  descriptive metrics panel, B2 against 13 baselines (the 9 classics; ReMasker on numerical tables, Blocks 1–3;
  MaCoDE; `notmiwae_mean` on `probit_60nan`; TabPFN v2, pure everywhere and PM on the MIMIC natural variants) on
  `impute_score`, RMSE, MAE, macro-F1 (frozen records only), `dist_score` and `sw_score` (from fills: B2's ledgers, E238's
  fills, new exports into `/scratch/diogoneiss/explore/e238-panel/`). Each refit's fills are gated against the ledger's
  cells and the recorded `impute_score` (rtol 1e-6; drift up to 0.005 read and flagged, beyond it excluded from
  `dist_score` and SW). SW is E182's sliced 1-Wasserstein adapted to the fold, categoricals one-hot over the training
  fold's vocabulary (the user's decision) plus an unseen slot, divided by √2. Summary: medians of relative gaps,
  Nadeau–Bengio tallies, and in Block 1 an unadjusted Wilcoxon; no call. Not held out; no recorded number, Outcome or
  ADR 0039 changes. Report `docs/reports/e238-metrics-panel.md` (ticket
  [120, Addendum 2026-12-20](tickets/imputation-protocol/120-baselines-and-downstream.md)).
- **Amendment 2026-12-20 13:54 GMT-3, before the panel's first read:** the reader's rules (gap = mean over paired
  folds of (B2 − method) / method, not E236–E238's ratio of paired means; whole-item exclusion on any failing fold;
  the read stops on a fold rebuild that does not reproduce its run; training-fold vocabulary) are fixed in ticket
  [120](tickets/imputation-protocol/120-baselines-and-downstream.md), with `scripts/explore/e238_panel.py`.
- **Metrics panel read 2026-12-20 18:34 GMT-3 (descriptive, [report](reports/e238-metrics-panel.md)):** medusa1's card 0
  fell at 15:43 and the 147 missing GPU fills ran on SLURM (two references identical); coverage complete, nothing
  excluded. RMSE (z): B2 lower than every baseline in every block except TabPFN v2 in Block 1 (+2.7%, 3 / 18 / 19).
  `dist_score` and `sw_score`: B2's lead is smaller and not uniform; in Block 1 HGB, LightGBM and MaCoDE are ahead of
  B2 on more variants than behind (`dist_score` +10.8%, +4.1%, +9.4%), and MaCoDE is ahead on MIMIC (+17.2%,
  0 / 2 / 4); B2 is ahead of TabPFN v2 on both (Block 1 `sw_score` −6.5%, 18 / 23 / 7). Ticket
  [120](tickets/imputation-protocol/120-baselines-and-downstream.md), Outcome of the metrics panel.
- **Results (read once per stage;** [not-MIWAE](reports/e238-notmiwae.md), MaCoDE
  [Block 1](reports/e238-macode-b1.md), [2](reports/e238-macode-b2.md), [3](reports/e238-macode-b3.md),
  [4](reports/e238-macode-b4.md), ReMasker [Block 2](reports/e238-remasker-b2.md), [3](reports/e238-remasker-b3.md),
  downstream [preview](reports/e238-downstream-preview.md), [full](reports/e238-downstream-full.md)**):** not-MIWAE
  2026-12-19 13:59 and the preview 14:27 GMT-3 (snapshot `5ef8ed3`); MaCoDE 2026-12-20 01:50, ReMasker 01:51–01:52, the
  full read 01:55 GMT-3 (snapshot `69c435b`, reader code as in `5ef8ed3`). Coverage complete, nothing excluded.
  - Front 1 (gap (B2 − rival) / rival, negative: B2 ahead): MaCoDE Block 1 **B2 ahead** (median per-table gap −12.1%,
    Wilcoxon p = 0.000977, 39 / 9 / 0 of 48; MAE −14.0%, 34 / 3 / 3); but **MaCoDE's `dist_score` is better on 21 of
    48** (18 / 9 / 21, median +8.9%). Block 2 **B2 ahead** (15 / 0 / 1, −14.6%; worse on `letter_20nan` +3.0%;
    `dist_score` −0.8%, 3 / 8 / 5, +19.5% at 80nan); Block 3 **B2 ahead** (8 / 0 / 0, −16.5%; `dist_score` −9.9%,
    5 / 2 / 1); Block 4 descriptive −10.7%, 6 / 0 / 0 (`dist_score` +3.1%, 0 / 2 / 1, on the 3 `tmatch_20nan` variants).
  - ReMasker Block 2 **B2 ahead** (16 / 0 / 0, −7.0%; MAE −7.5%, 15 / 1 / 0), but **`dist_score` at 80nan +25.1%,
    0 / 2 / 2**; Block 3 **B2 ahead** (8 / 0 / 0, −9.3%; `dist_score` −27.8%, 8 / 0 / 0).
  - not-MIWAE (mean fill), `probit_60nan`: **B2 ahead** at the rule's minimum (2 / 1 / 1 of 4, −3.6%), **worse on
    `vehicle_probit_60nan`** (+5.4%; MAE +11.3%, `dist_score` +12.3%); draws fill (descriptive) 1 / 2 / 1
    (−3.0%), 3.6652 on `biodeg`.
  - Front 2 (descriptive, no call; B2 − method, positive: B2's fill reads better; logistic PR-AUC at Block 1 60/80nan,
    Block 2 60/80nan, Block 3): truth −0.0997, −0.2438, −0.1857, −0.4689, −0.1965, B2 better on no variant (KMeans ARI
    −0.2975 to −0.7378); `mean_mode` +0.0189 to +0.2246, worse on no variant; MaCoDE +0.0325, +0.0355, +0.0782,
    +0.0590, +0.0908; ReMasker (8 tables in Block 1) +0.0160, +0.0328, +0.0285, +0.0423, +0.0428. **TabPFN v2 ahead of
    B2 on PR-AUC in Block 1** (60nan −0.0048, 1 / 8 / 3; 80nan −0.0094, 1 / 8 / 3; worse on 2–3 of 12 per learner)
    **and at Block 2 80nan** (−0.0205, 0 / 3 / 1); B2 ahead of it at Block 2 60nan (+0.0106) and Block 3 (+0.0152).
  - Disclosures: the 4 MaCoDE FAILED items fixed and rerun before any MaCoDE read (amendment); the 18 `letter` ReMasker
    items on SONIC (`e238-slurm-letter`), its reference item `vehicle_60nan` s7001 identical to medusa1's but for
    `fit_seconds` (CSV and the 5 fills files byte-identical); the "Blocks 2 and 3" stages printed twice (once per block
    mode) from the same data, no call redone; the TabPFN v2 and ReMasker Block 1 refits reproduced E236's recorded
    `impute_score` exactly (drift 0 on 540 and 240 fold pairs).
- **Conclusion:** on `impute_score` B2 is ahead of MaCoDE, ReMasker and not-MIWAE in every called stage (not-MIWAE at
  the rule's minimum, worse on `vehicle`) and of MaCoDE on MIMIC-IV descriptively; it does not lead on `dist_score`
  against MaCoDE in Block 1 (21 of 48 worse, +8.9%) or Block 2 (3 / 8 / 5) or ReMasker at Block 2 80nan (+25.1%).
  Downstream (descriptive), B2's fill reads better than the classics, MaCoDE and ReMasker (every median but
  missForest's logistic F1 at Block 2 80nan, −0.0029), but behind TabPFN v2's on PR-AUC in Block 1 and at Block 2
  80nan, and every fill stays far from truth's. Not held out. No default or configuration is chosen from E238;
  [ADR 0039](adr/0039-the-imputation-protocol-and-b2-as-its-reference-configuration.md) stands (ticket).
- **Sources:** ticket imputation-protocol/120; `configs/b2.json`; `src/training/macode.py`, `remasker.py`;
  `scripts/experiments/macode_run.py`, `remasker_run.py`, `not_miwae.py`, `notmiwae_run.py`, `fold_fills_export.py`; `scripts/explore/tabpfn_cell.py`, `offline_mean_mode_check.py`, `e236_read.py`, `e238_read.py`, `e238_downstream.py`; B2 state `/scratch/diogoneiss/explore/e23[67]-*`;
  E238 state `/scratch/diogoneiss/explore/e238-offline/`, `e238-slurm-letter/`; code: launch snapshot of `5b6207d`,
  readers `5ef8ed3`, MaCoDE fix `69c435b` (snapshots `/scratch/diogoneiss/e238-code`, `-b`, `-c`).

### E239 · B2 one component at a time on Block 2 (pre-registered 2026-12-22 GMT-3)

- **Status:** done
- **Hypothesis:** each of B2's choices (row mask, PLE, GELU, no pre-training) helps on its own; E236's Block 2 ablation
  moved PLE, GELU, pre-training and decode length together, so it cannot say.
- **Scenarios:** four arms, each `configs/b2.json` with one key changed (`MASK_RULE=dynamic`,
  `NUMERICAL_EMBEDDING=linear`, `ACTIVATION=relu`, `EPOCHS_PRE=300`); `pendigits`, `letter`, `vehicle`, `biodeg` × MCAR
  20/40/60/80nan × seeds 7001–7003, 192 cells on the SLURM cluster; B2 reused from `e236-b2-b2` if two reference cells match.
- **Measures and decision rule:** `impute_score`, E236's tally rule over the 16 variants, B2 against each arm; by rate, MAE,
  `dist_score` and training time beside, no call. Not held out; nothing is chosen from it.
- **Amendment 2026-12-22 16:44 GMT-3, before any read:** the GELU and pre-training arms moved from the cluster to medusa1
  (`e239-nogelu-medusa1`, `e239-pre-medusa1`), same commit, grid and seeds; the other two stay on the cluster.
- **Results (read once 2026-12-22 21:07 GMT-3):** four mixed calls, B2 better / none / worse of 16: without the row mask 5 / 7 / 4 (worse on 4 of
  8 at 20–40nan, better on 4 of 4 at 80nan), linear embedding 4 / 12 / 0, ReLU 0 / 16 / 0, with pre-training 1 / 15 / 0 (B2 41.4%
  fewer training seconds, indicative). Tables in `docs/reports/e239-ablation.md`.
- **Conclusion:** no single component earns a call. The row mask trades low rates for high ones; PLE helps on some variants and never
  hurts; GELU and leaving pre-training out make no detectable difference, the latter saving the stage's time.
- **Sources:** ticket [121](tickets/imputation-protocol/121-b2-ablation-and-gas-drift.md); `configs/b2.json`.

### E240 · B2 on gas-drift (pre-registered 2026-12-22 GMT-3)

- **Status:** done
- **Hypothesis:** B2 stays ahead of the live baselines and TabPFN v2 on a 128-column table, as the older decoder did
  (E210, E222).
- **Scenarios:** `gas-drift` MCAR 20/40/60/80nan × seeds 7001–7003, 12 B2 cells on medusa1; TabPFN v2, MaCoDE and ReMasker
  refit on the same folds.
- **Measures and decision rule:** `impute_score`, E236's tally rule over the 4 variants, per opponent; read twice (TabPFN v2
  and live baselines first, MaCoDE and ReMasker after). Not a fresh table (disclosures in the ticket).
- **Results, second read (2026-12-22 17:30 GMT-3), taken first because its items were in:** B2 ahead of MaCoDE (4 / 0 / 0 of 4, median
  `impute_score` gap −32.0%) and of ReMasker (3 / 1 / 0, −20.3%; level at 80nan, where ReMasker's MAE is better). Tables in
  `docs/reports/e240-gas-drift-macode-remasker.md`.
- **Results, first read (2026-12-22 19:12 GMT-3):** B2 ahead of the bar (4 / 0 / 0 of 4, median `impute_score` gap −26.3%), missForest and
  `strong_live` (2 / 2 / 0, −9.8% each) and TabPFN v2 (4 / 0 / 0, −17.7%). Its MAE is worse than TabPFN v2's at 20–60nan (median +22.4%,
  0 / 1 / 3) and than missForest's at 20 and 40nan. Tables in `docs/reports/e240-gas-drift-tabpfn-classics.md`.
- **Conclusion:** on this table B2 leads every opponent on `impute_score`, by fewer large errors; the typical error of TabPFN v2 and,
  at low rates, missForest is smaller. One table, not fresh.
- **Sources:** ticket [121](tickets/imputation-protocol/121-b2-ablation-and-gas-drift.md); `configs/b2.json`.

### E241 · Tuned simple baselines on B2's folds (S3 / X29, pre-registered 2026-12-22 GMT-3)

- **Status:** done
- **Hypothesis:** B2 (H) stays ahead of the simple baselines when each has a validation tuning budget, on Blocks 1 and 3.
- **Scenarios:** `baseline_budget_run.py` (kNN, HGB, LightGBM grids of ADR 0022) under `BUDGET_FOLD_PREPROCESSING=fold`, on the folds of
  `e237-b1-b2` (12 tables × MCAR 20/40/60/80nan) and `e237-b3-b2` (4 tables × `marf_60nan`, `probit_60nan`), seeds 7001–7003:
  168 items, CPU only, on medusa1. No training, nothing written to the store.
- **Measures and decision rule:** induced `impute_score`. Two tuned bars: `_tuned_masked` (chosen on masked observed cells, deployable:
  the fair comparison with H) and `_tuned` (chosen on the gaps' truth, an oracle). Per variant, a win is better than both the bar and
  the tuned bar, a loss worse than either; tallied per block; Wilcoxon over Block 1's 12 tables against the tuned bar alone;
  Nadeau–Bengio at 1/4 (primary) and 2/7, the old t rule beside. The untuned bar's half was already read in E237.
- **Amendment 2026-12-22 21:55 GMT-3, before the read, no score seen:** the user gave section S3's thresholds. The call is against the oracle
  tuned bar, the masked one beside. Block 1: supported with ≥ 26 wins and ≤ 6 losses of 48, refuted with ≥ 16 losses or ≤ 12 wins.
  Block 3: supported with ≥ 4 wins and ≤ 1 loss of 8, refuted with more losses than wins. Block 1 needs at least 44 variants.
- **Results (read once, 2026-12-22 23:43 GMT-3; 168 of 168 items):** Block 1, double requirement against the oracle tuned bar: win / neither /
  loss 21 / 18 / 9 of 48, **mixed**; against the masked bar 21 / 20 / 7. Wilcoxon over the 12 tables: oracle bar −3.0%, p = 0.077, no call;
  masked bar −3.2%, p = 0.042. Block 3: 6 / 2 / 0 of 8 with either bar, **supported** (MNAR 4 / 0 / 0, MAR 2 / 2 / 0). Tables in
  `docs/reports/e241-tuned-bar.md`.
- **Conclusion:** the hypothesis holds on Block 3 and only in part on Block 1. Tuning takes 8 of B2's 29 wins over the untuned bar, on
  small, mixed or categorical tables (`churn`, `cmc`, `diabetes`, `tic-tac-toe`); on tables with many related numerical columns B2
  keeps its lead at every rate.
- **Sources:** ticket [122](tickets/imputation-protocol/122-tuned-bar-on-b2-folds.md); ADR 0022.

### E242 · B2 against HyperImpute on Blocks 1–3 (X34, pre-registered 2026-12-23 GMT-3)

- **Status:** done (done)
- **Hypothesis:** B2 (inductive, one configuration) stays level with or ahead of HyperImpute, which chooses learners per column and sees
  the test rows' observed cells.
- **Scenarios:** HyperImpute 0.1.17, package defaults, stacked training and test rows (transductive), CPU pool, on the folds of
  `e237-b1-b2`, `e236-b2-b2` and `e237-b3-b2`, seeds 7001–7003: 216 items on medusa1's CPU. B2 is not retrained. An xgboost repair is
  active and its uses counted.
- **Measures and decision rule:** induced `impute_score`. Block 1: Wilcoxon over the 12 tables, Holm over the protocol's 5 opponents (5p as
  its upper bound until all are read), the 48-variant tally beside; Blocks 2 and 3: at least half better and at most 1 worse;
  `dist_score`, `sw_score` and MAE beside; a second read with failed folds at 1.0 if any fold fails.
- **Amendment 2026-12-23 02:07 GMT-3, before the read:** the user set the Holm family to the opponents this batch runs, HyperImpute and GAIN (HyperImpute alone if GAIN stops at its S0);
  raw p and 5p beside, the latter descriptive.
- **Results:** 216 items, 1,080 folds, 0 failed. Block 1: median table gap −5.7%, p 0.0522 (2p 0.104, 5p 0.261), 21 better / 20 none / 7 worse of 48; worse on all four rates of `wdbc`, `splice` 20 and 40nan, `texture_20nan`. Block 2: 8 / 8 / 0 of 16, all eight on `pendigits` and `letter`. Block 3: 5 / 2 / 1 of 8 (MAR 3 / 1 / 0, MNAR 2 / 1 / 1). Beside, B2's `dist_score` is 10 / 16 / 22 on Block 1, 2 / 6 / 8 on Block 2 and 1 / 1 / 6 on Block 3; `sw_score` 11 / 17 / 20, 3 / 6 / 7 and 1 / 1 / 6. The xgboost repair acted 629 times, on `cmc` and `churn` only.
- **Conclusion:** **Block 1 no call, Blocks 2 and 3 supported.** p ≥ 0.05, so GAIN's p cannot change Block 1. B2 imputes values at least as well as a transductive AutoML imputer, and its fills are further from the truth's distribution more often than closer.
- **Sources:** ticket [123](tickets/imputation-protocol/123-hyperimpute-on-b2-folds.md); `docs/reports/hyperimpute-s0.md`.

### E243 · B2 against the best strong classic on distribution (X28) (pre-registered 2026-12-23 GMT-3)

- **Status:** done (done)
- **Hypothesis:** B2's fills are closer to the truth's distribution than those of the best strong classic.
- **Scenarios:** no training; `missForest`, `condexp`, `SoftImpute`, `ICE` and B2 from E237's, E236's and E238's fills, Blocks 1–3, seeds 7001–7003; the opponent is picked per run on the score read.
- **Measures and decision rule:** Block 1 Wilcoxon over 12 tables on `dist_score` and on `sw_score`, Holm over the two; tallies, Blocks 2 and 3 and the shuffled-truth control beside.
- **Results:** Opponent picked per run on the score read. Block 1: `dist_score` median table gap +21.7%, Holm p 0.185, 12 / 13 / 23 of 48; `sw_score` +10.3%, p 0.47, 14 / 13 / 21. Block 2: 4 / 9 / 3 and 6 / 7 / 3 of 16; Block 3: 4 / 3 / 1 and 5 / 2 / 1 of 8. Beside, opponent picked on `impute_score`: Block 1 −13.2% (raw p 0.016) and −15.1% (raw p 0.012), 29 / 16 / 3 and 27 / 16 / 5. `impute_score` on Block 2: 14 / 2 / 0 against `bar`, 8 / 7 / 1 against `strong_live`.
- **Conclusion:** **No call on either score.** The hypothesis is not supported: a classic picked with the test scores in hand is at least as close to the truth's distribution on Block 1. Against the classic one would pick on `impute_score`, B2 is closer, without a call.
- **Sources:** ticket [124](tickets/imputation-protocol/124-offline-reads-on-b2-fills.md).

### E244 · Signed bias shift under MNAR (X26 / S1) (pre-registered 2026-12-23 GMT-3)

- **Status:** done (supported)
- **Hypothesis:** under MNAR every imputer falls below the truth; B2 falls least.
- **Scenarios:** no training; `probit_60nan` against `60nan` on `biodeg`, `vehicle`, `pendigits`, `letter`; B2 and the nine classics, in units of the complete table's training-row spread.
- **Measures and decision rule:** supported if B2 ranks first on at least 3 of 4 tables and is separated on at least 2; refuted if behind on at least 2; a ranking with TabPFN v2, ReMasker and MaCoDE beside.
- **Amendment 2026-12-23 02:07 GMT-3, before the read:** the protocol's formula: rank by |mean Δ|, orient each method's fold values by the sign of its own mean, no fold-wise absolute value;
  separated is against the second-ranked method, behind is against any classic closer to zero.
- **Results:** B2 ranks first of 10 on all four tables, separated from the second on `pendigits` (−0.066 [−0.077, −0.056]) and `letter` (−0.032 [−0.041, −0.023]), behind none. Same call in the older unit and at 2/7. With TabPFN v2, ReMasker and MaCoDE added: first on 3, separated on 2, behind on none; TabPFN v2 is level on `biodeg` and `vehicle`.
- **Conclusion:** **Supported.** B2 loses the least ground, not none: its fills under MNAR still average 0.15 to 0.27 training standard deviations below the truth.
- **Sources:** ticket [124](tickets/imputation-protocol/124-offline-reads-on-b2-fills.md).

### E245 · Dispersion and an equal-weight mixture against TabPFN v2 (X27 / S2) (pre-registered 2026-12-23 GMT-3)

- **Status:** done (supported)
- **Hypothesis:** B2's fills keep more of the truth's spread than TabPFN v2's, and their errors are complementary.
- **Scenarios:** no training; fills of B2 and TabPFN v2 on Blocks 1–3, seeds 7001–7003.
- **Measures and decision rule:** |r − 1|, Wilcoxon over Block 1's 10 tables with numerical columns; tallies on Blocks 2 and 3; the mixture better than both on at least 13 of 40 variants is complementary, at most 3 is not.
- **Results:** |r − 1|: Block 1 21 / 18 / 1 of 40, median table difference −0.054, p 0.00391 over 10 tables; Block 2 16 / 0 / 0; Block 3 7 / 1 / 0. Mixture better than both on 9 of 40 (the rule needs 13); against B2 31 / 8 / 1, against TabPFN v2 12 / 22 / 6.
- **Conclusion:** **Dispersion supported on the three blocks; mixture no call.** Both methods still shrink the spread, more as the rate rises.
- **Sources:** ticket [124](tickets/imputation-protocol/124-offline-reads-on-b2-fills.md).

### E246 · Descriptives J, K and D17 (pre-registered 2026-12-23 GMT-3)

- **Status:** done (done)
- **Hypothesis:** none; descriptive.
- **Scenarios:** no training; J from Block 3 and Block 2 scores, K from the `marf` and `marfctl` files, D17 from every per-variant verdict of E236–E238.
- **Measures and decision rule:** no call; D17 lists the verdicts and block calls that change at 2/7. Recorded outcomes are not rewritten.
- **Results:** D17: the 17 reports were reproduced line for line at 1/4; at 2/7, 47 better and 46 worse verdicts become none, and B2 against missForest and against `strong_live` on E237's Block 3 go from mixed (5 / 1 / 2) to supported (5 / 2 / 1). J, B2: `pendigits` −8.3%, `letter` −2.5%, `vehicle` −7.3%, `biodeg` +16.6% (TabPFN v2 +17.0%, missForest +16.8% there). K: median absolute shift 0.12 to 0.35 standard deviations in the `marf` files against 0.01 to 0.05 in the controls.
- **Conclusion:** Descriptive. The published calls do not depend on 1/4 against 2/7 except two, which 2/7 would favour; the recorded outcomes stay. `impute_score` is relative to mean/mode, so a negative J does not mean MNAR is easier. The MAR files do shift the hidden values and the controls do not.
- **Sources:** ticket [124](tickets/imputation-protocol/124-offline-reads-on-b2-fills.md).

### E247 · MIMIC transplants for B2 and TabPFN v2 (S11, B-15) (pre-registered 2026-12-23 GMT-3)

- **Status:** done (done)
- **Hypothesis:** none; descriptive.
- **Scenarios:** B2 and TabPFN v2 on `mimic-{sofa,cardio,wide}-donor_{trand,mcar}_20nan` (18 + 18) and TabPFN v2 PM on `tmatch_20nan` (9), seeds 7001–7003, SLURM.
- **Measures and decision rule:** fold-paired `tmatch − trand` and `trand − mcar` for each method and for B2's gaps; no call.
- **Results:** 63 runs, 0 failed; read complete. `trand − mcar` (the blocks): B2 +0.053 on `mimic-cardio` and +0.193 on `mimic-wide`, TabPFN v2 +0.129 and +0.244; nothing on `mimic-sofa`. B2 − TabPFN v2 goes from +0.048 (mcar) to −0.029 (trand) on `mimic-cardio` and from −0.001 to −0.053 on `mimic-wide`. `tmatch − trand` (dependence on the row): no difference for B2 on the three; TabPFN v2 +0.025 on `mimic-cardio` only. TabPFN v2 PM (20% extra gaps in its context) recovers all of its deficit to B2 on `mimic-cardio` (+0.003, none) and half on `mimic-wide` (B2 ahead by 0.026); on `mimic-sofa` it is worse than plain TabPFN v2 by 0.011.
- **Conclusion:** Descriptive, no call; three transplants of one source. B2's lead over TabPFN v2 on MIMIC appears with the block structure, not under MCAR.
- **Sources:** ticket [125](tickets/imputation-protocol/125-b2-cluster-lots.md).

### E248 · B2 with the epoch kept by `sw_score` (X35) (pre-registered 2026-12-23 GMT-3)

- **Status:** done (supported)
- **Hypothesis:** keeping the epoch by the masked cells' `sw_score` lowers the test `sw_score`.
- **Scenarios:** 72 B2 runs with `DECODE_CHECKPOINT=masked DECODE_METRIC=sw_score` on Block 1 at 60 and 80nan, against `e237-b1-b2`, SLURM; one smoke cell first.
- **Measures and decision rule:** `sw_score` over 24 variants: supported with at least 12 better and at most 2 worse, refuted with at most 4 better; `impute_score` and `dist_score` beside.
- **Results:** 72 runs, 0 failed; read complete. `sw_score` at NB 1/4: 12 / 12 / 0 of 24, median −15.1% (60nan 4 / 8 / 0, 80nan 8 / 4 / 0); at NB 2/7, 10 / 14 / 0. Beside, no call: `dist_score` 12 / 12 / 0, median −19.3%; `impute_score` 1 / 20 / 3, median +0.3%, worse on `climate-model-simulation-crashes_80nan` (+15.4%), `churn_60nan` (+6.7%) and `churn_80nan` (+8.9%). The kept epoch is later: median 361 against 134 for the lowest validation loss.
- **Conclusion:** **Supported, exactly at the threshold of 12**; at the 2/7 ratio the same rule would give mixed. A deployable choice that trades a little `impute_score` on some tables for a distribution closer to the truth's. Block 1 at 60 and 80nan only, on tables already read; no default changes.
- **Addendum 2026-12-23 08:33 GMT-3, post hoc and descriptive (no call):** on the same 24 variants, the epoch by `sw_score` turns B2's median gap from behind to ahead against the best strong classic picked on the score read (`sw_score` +15.6% to −9.7%, `dist_score` +17.8% to −9.9%), HyperImpute, transductive (+10.4% to −8.4%, +22.1% to −12.6%) and MaCoDE (+7.7% to −11.7%, +13.2% to −12.4%), and widens its lead over TabPFN v2. Over the 12 tables the new lead is not significant against the best classic (p 0.30 and 0.47) or MaCoDE (0.15 and 0.20); against HyperImpute p 0.034 and 0.077, not adjusted. `impute_score` pays: 14/8/2 to 9/12/3 against HyperImpute, 2/6/16 to 3/3/18 against TabPFN v2.
- **Sources:** ticket [125](tickets/imputation-protocol/125-b2-cluster-lots.md).

### E249 · MAR against its uniform control (X30 / S5) (pre-registered 2026-12-23 GMT-3)

- **Status:** done (no cost detected (low power))
- **Hypothesis:** B2's gap to the strong classics is the same under MAR as when the same columns lose cells uniformly.
- **Scenarios:** 12 B2 runs and 12 TabPFN v2 fits on `marfctl_60nan` of `vehicle`, `biodeg`, `pendigits`, `letter`, SLURM; tuned baselines on the controls, medusa1's CPU.
- **Measures and decision rule:** fold-paired (B2 − `strong`, the best of the strong classics and TabPFN v2) under `marf_60nan` minus the same under `marfctl_60nan`, per table; `bar` secondary.
- **Amendment 2026-12-23 02:07 GMT-3, before the read:** the protocol's rule: supported (MAR costs B2 ground) if worse on at least 2 tables and better on none; no cost detected (low power) if
  worse on none; mixed otherwise; no refuted.
- **Results:** Read once 2026-12-23 08:06 GMT-3 at `64bf246` ([report](reports/e249-mar-against-its-control.md)). Difference of differences in `impute_score` (above 0, MAR costs B2 ground): against `strong`, which is TabPFN v2 on every seed, pendigits −0.0093 (better), letter +0.0033, vehicle −0.0384, biodeg +0.0047, the last three with intervals over zero; against `bar`, letter +0.0082 (worse), the other three over zero. NB 2/7 gives the same counts.
- **Conclusion:** No cost of the MAR mechanism detected against the strongest opponent, with four tables and low power; a small cost on `letter` against the boosted trees, where B2 stays ahead. This is absence of evidence, not evidence of no cost.
- **Sources:** ticket [125](tickets/imputation-protocol/125-b2-cluster-lots.md).

### E250 · MNAR at 80nan (X32) (pre-registered 2026-12-23 GMT-3)

- **Status:** done (done)
- **Hypothesis:** B2 stays level with or ahead of the live baselines and TabPFN v2 at 80nan under MNAR, as at 60nan.
- **Scenarios:** 12 B2 runs and 12 TabPFN v2 fits on `probit_80nan` of `vehicle`, `biodeg`, `pendigits`, `letter`, SLURM.
- **Measures and decision rule:** `impute_score`, E236's tally rule over the 4 tables, one call per opponent (`bar`, `strong_live`, TabPFN v2).
- **Results:** Read once 2026-12-23 08:19 GMT-3 at `578d5a0` ([report](reports/e250-mnar-at-80nan.md)). `impute_score`, better / none / worse over 4 tables and median gap: TabPFN v2 2/2/0, −1.2% (better on pendigits and letter); `strong_live` 2/2/0, −4.8% (the same two); `bar` 1/2/1, −0.9% (better on pendigits, worse on letter). MAE beside: 1/2/1 against TabPFN v2 (worse on biodeg), 2/2/0 against the other two. NB 2/7 keeps every `impute_score` count.
- **Conclusion:** At 80nan under MNAR B2 is level with or ahead of TabPFN v2 in `impute_score`, by small margins; the boosted trees stay ahead on letter. Scores run from 0.745 to 0.975 for B2, so little is recovered over the mean/mode fill, least of all on biodeg.
- **Sources:** ticket [125](tickets/imputation-protocol/125-b2-cluster-lots.md).

### E251 · The MNAR bias on five more pairs, and the slope (X31 / S4) (pre-registered 2026-12-23 GMT-3)

- **Status:** done (mixed)
- **Hypothesis:** E244's, on five new pairs.
- **Scenarios:** 33 B2 runs and 33 TabPFN v2 fits on 11 variants of `biodeg`, `vehicle`, `kc2`, `spambase`, SLURM, whatever E244 says; the classics' fills on medusa1's CPU. `kc2` and `spambase` are exploration tables.
- **Measures and decision rule:** supported if B2 ranks first on at least 4 of 5 pairs and is separated on at least 2; refuted if behind on at least 2; B2 against `bar` on the 5 `probit` variants, tally rule; the slope curve on `biodeg_60nan` beside.
- **Amendment 2026-12-23 02:07 GMT-3, before the read:** ranking, separated and behind as amended in E244.
- **Results:** 33 of 33 runs and 33 of 33 fits. Shift: B2 first on 4 of 5 pairs, second on `biodeg` 20nan (0.056 against ICE's 0.055), separated on 0, behind on 0. With TabPFN v2 beside, first on 3 and behind it on `spambase` (0.164 against 0.122). Slope on `biodeg_60nan`: rank 2, 1, 1, 1 among the classics from 0.25 to 2, separated only at 1. `impute_score` against `bar` 2 / 3 / 0 (mixed), against TabPFN v2 2 / 3 / 0 (no call). [Report](reports/e251-mnar-bias-more-pairs.md).
- **Conclusion:** Mixed on both calls. The direction of E244 repeats, without the separation the rule asks for; three of the five pairs are exploration tables.
- **Sources:** ticket [125](tickets/imputation-protocol/125-b2-cluster-lots.md).

### E252 · Downstream reading on MAR, MIMIC and low rates (X36) (pre-registered 2026-12-23 GMT-3)

- **Status:** done (done)
- **Hypothesis:** none; descriptive.
- **Scenarios:** E238's readers and KMeans on 117 more units: `marf_60nan` (12), MIMIC `tmatch_20nan` (9), MCAR 20 and 40nan (96); medusa1's CPU.
- **Measures and decision rule:** macro-F1, PR-AUC and ARI, B2 against each method, medians and Nadeau–Bengio tallies; no call.
- **Results:** 117 of 117 units, none stopped at the gate. Against TabPFN v2: MAR 0 better on every reader and measure, 1 to 3 worse of 4 (logistic F1 −0.017, forest F1 −0.018); MIMIC 1 / 2 / 0 throughout; 20nan 0 better, 1 to 4 worse of 16; 40nan 1 to 3 better, 0 to 3 worse. Against HGB and missForest B2 is worse on at most 1 variant per cell at any group. Against the complete rows (truth), logistic F1 loses 0.016 at 20nan, 0.039 at 40nan, 0.080 on MAR and 0.012 on MIMIC.
- **Conclusion:** Descriptive, no call. TabPFN v2's fills serve the readers slightly better under MAR; elsewhere the two are nearly level.
- **Sources:** ticket [126](tickets/imputation-protocol/126-downstream-mar-mimic-low-rates.md).

### E253 · B2 against GAIN on Blocks 1–3 (pre-registered 2026-12-23 GMT-3)

- **Status:** done (supported)
- **Hypothesis:** B2 imputes better than GAIN (`loss_alpha` 100, 10,000 iterations, inductive) on the same folds.
- **Scenarios:** 216 items (Blocks 1–3, seeds 7001–7003, five folds) on medusa1's CPU; S0 green, −0.24% against the official code.
- **Measures and decision rule:** E242's: Wilcoxon over 12 tables on `impute_score`, Holm over HyperImpute and GAIN; tallies on Blocks 2 and 3; other scores beside.
- **Results:** 216 items, 1,080 folds, 0 failed. Block 1: median table gap −24.2%, raw p 0.000488, Holm p 0.000977, 44 / 4 / 0 of 48. Block 2 16 / 0 / 0, Block 3 8 / 0 / 0 (MAR and MNAR 4 / 0 / 0 each). HyperImpute after Holm: p 0.0522, no call. Beside, `dist_score` 34 / 9 / 5 and `sw_score` 33 / 13 / 2 on Block 1; GAIN is closer to the truth's distribution on `climate-model-simulation-crashes` and `splice` at some rates.
- **Conclusion:** **B2 ahead on Block 1, supported on Blocks 2 and 3.** GAIN runs with the corrected `loss_alpha` of 100 and without tuning.
- **Sources:** ticket [129](tickets/imputation-protocol/129-gain-on-b2-folds.md).

### E254 · Sensitivity of B2 to its hyperparameters (pre-registered 2026-12-23 GMT-3)

- **Status:** done (done)
- **Hypothesis:** none; descriptive.
- **Scenarios:** 8 one-change arms on Block 2 tables at 60nan, 96 runs plus 4 time references, cluster.
- **Measures and decision rule:** each arm against `e236-b2-b2` in `impute_score`, `dist_score`, `sw_score`, time; no call.
- **Results:** Read once 2026-12-23 15:52 GMT-3 at `f3b4305` ([report](reports/e254-b2-hyperparameters.md)). Median gap to B2 in `impute_score` / `dist_score` / `sw_score` over 4 tables: 1 layer +0.9 / +12.1 / +15.0%; 4 layers −0.7 / −7.7 / −10.2%; width 64 +0.2 / +5.0 / +4.6%; width 256 +0.1 / −1.7 / −2.6%; low mask +0.8 / −2.2 / −2.0%; high mask −0.4 / +0.7 / +0.5%; 300 epochs +1.1 / +4.1 / +2.3%; 1200 epochs −0.6 / −1.0 / −0.6%. Every separation is on `pendigits` or `letter`.
- **Conclusion:** Descriptive, no call. B2's `impute_score` barely moves with width 256, 1200 epochs or a higher mask rate; one layer, width 64 and 300 epochs cost on the two large tables. Four layers lead on `dist_score` and `sw_score` there (2/2/0 each) for about 1.24 times the training time: a lead picked on read data, needing its own confirmation. B2's configuration does not change.
- **Sources:** ticket [127](tickets/imputation-protocol/127-b2-second-cluster-lot.md).

### E255 · B2 on 10,000 training rows of mimic-wide (B-22) (pre-registered 2026-12-23 GMT-3)

- **Status:** done (done)
- **Hypothesis:** none; descriptive.
- **Scenarios:** `TRAIN_ROWS=10000` on `natural` and `tmatch_20nan`, 6 runs, cluster.
- **Measures and decision rule:** paired against B2 without the cap and TabPFN v2 plain and PM; rows and steps change together; no call.
- **Amendment 2026-12-23 15:23 GMT-3, before the read:** `mimic-wide_natural` seed 7001 counts although marked FAILED: its scores were complete on disk and only the MLflow logging after them failed (ticket 127).
- **Results:** Read once 2026-12-23 17:50 GMT-3 at `8c9fa5c` ([report](reports/e255-b2-10k-rows.md)). Gaps of the capped B2 on `natural` / `tmatch_20nan`, all separated unless noted. Against B2 on all rows: `impute_score` +3.9% / +1.5%, MAE +7.1% / +2.0%, `dist_score` +10.0% / +3.0%. Against TabPFN v2: −9.3% / −4.2%, −8.0% / −2.5%, −1.9% (none) / −18.5%. Against TabPFN v2 PM: +0.5% / −1.3%, +5.0% / +0.9%, −3.2% (none) / −10.8%.
- **Conclusion:** Descriptive, no call. B2's lead over plain TabPFN v2 on this table does not come from seeing more rows. Its lead over PM on `impute_score` holds on `tmatch` only, and MAE goes to PM on both. The cap also cuts the optimiser steps to about a fifth, so the cost to B2 is not of rows alone; one table.
- **Sources:** ticket [127](tickets/imputation-protocol/127-b2-second-cluster-lot.md).

### E256 · not-MIWAE on more MNAR (pre-registered 2026-12-23 GMT-3)

- **Status:** done (done)
- **Hypothesis:** none; descriptive.
- **Scenarios:** `probit_80nan` on 4 tables and 3 slopes on `biodeg_60nan`, 21 items, medusa1 CPU.
- **Measures and decision rule:** B2 against `notmiwae_mean` in `impute_score`, MAE, `dist_score`; no call.
- **Results:** Read once 2026-12-23 08:22 GMT-3 at `e5485ea` ([report](reports/e256-not-miwae-mnar.md)). B2 against not-MIWAE's mean fill over 7 variants, better / none / worse and median gap: `impute_score` 7/0/0, −7.6%; MAE 5/2/0, −11.1%; `dist_score` 6/1/0, −16.6%. Signed bias on `biodeg_60nan` at slopes 0.25, 0.5, 1 and 2: B2 −0.18, −0.25, −0.37, −0.56; not-MIWAE −0.29, −0.37, −0.50, −0.66.
- **Conclusion:** The imputer built for MNAR does not overtake B2 at 80nan or on steeper slopes; both underfill more as the slope grows. Descriptive, no call; the slope is read on one table, and not-MIWAE runs with the settings of E238.
- **Sources:** ticket [127](tickets/imputation-protocol/127-b2-second-cluster-lot.md).

### E257 · X35's selector on Block 3 (pre-registered 2026-12-23 GMT-3)

- **Status:** done (done)
- **Hypothesis:** none; descriptive.
- **Scenarios:** `DECODE_CHECKPOINT=masked DECODE_METRIC=sw_score` on Block 3, 24 runs, cluster.
- **Measures and decision rule:** against `e237-b3-b2` in `sw_score`, `dist_score`, `impute_score`, MAR and MNAR apart; no call.
- **Results:** Read once 2026-12-23 16:07 GMT-3 at `6a8f7f9` ([report](reports/e257-sw-selector-block3.md)). Against `e237-b3-b2` over 8 variants, median gap and better / none / worse: `sw_score` −1.6%, 1/7/0 (MAR 0/4/0, MNAR 1/3/0); `dist_score` −2.3%, 1/7/0 (MAR 0/4/0, MNAR 1/3/0); `impute_score` +0.1%, 0/7/1 (MAR 0/3/1, MNAR 0/4/0). Ahead on `letter_probit_60nan`, behind on `letter_marf_60nan` in `impute_score` (+2.0%).
- **Conclusion:** Descriptive, no call. On MAR and MNAR at 60nan the selector's distributional gain is small and separates on one variant of eight, at almost no cost in `impute_score`. E248 carries the call, on Block 1.
- **Sources:** ticket [127](tickets/imputation-protocol/127-b2-second-cluster-lot.md).

### E258 · Downstream of HyperImpute's and GAIN's fills (pre-registered 2026-12-23 GMT-3)

- **Status:** done (done)
- **Hypothesis:** none; descriptive.
- **Scenarios:** E238's 108 units and E252's 117, medusa1 CPU.
- **Measures and decision rule:** macro-F1, PR-AUC, ARI against B2, medians and tallies; no call.
- **Results:** 225 of 225 units, 0 stopped; the refitted B2 and truth equal the stored ones. Seven readings (LR, MLP and RF by macro-F1 and PR-AUC, KMeans by ARI), nine groups of variants. Against GAIN: every median positive, worse on at most 1 variant of a group; MAR and MNAR logistic macro-F1 +0.208 and +0.227, 4 / 0 / 0 each. Against HyperImpute: medians from −0.0075 to +0.0578, worse on at most 3 of 16 variants (40nan, MLP macro-F1, 5 / 8 / 3); on MNAR 2 or 3 better of 4 and none worse.
- **Conclusion:** Descriptive, no call, no Holm. HyperImpute is transductive and GAIN inductive; GAIN has no fills on MIMIC.
- **Sources:** ticket [128](tickets/imputation-protocol/128-cpu-extras.md).

### E259 · Three diagnostics on saved results (pre-registered 2026-12-23 GMT-3)

- **Status:** done (done)
- **Hypothesis:** none; descriptive.
- **Scenarios:** offline, no training.
- **Measures and decision rule:** breakdowns; no call.
- **Results:** S32: 3 / 20 / 25 of 48 against TabPFN v2, median gap +2.4%, rising from +1.5% at 20nan to +4.3% at 80nan (1 / 1 / 10); worst tables `wdbc` (+12.3%) and `mfeat-zernike` (+6.1%). S34: no loss or score on the validation mask was recorded; `impute/masked/impute_score` on the test rows separates the 8 variants above 1.0 (all four rates of `climate-model-simulation-crashes`, and 80nan of `tic-tac-toe`, `cmc`, `diabetes`, `splice`) with AUC 1.00. B-17: better than the class-conditional mean/mode on 9 of 16, worse on 3, all at 80nan.
- **Conclusion:** Descriptive. Hiding observed cells showed, on these 48 MCAR variants, where B2 falls behind mean/mode. It was looked for after the fact and not tested under MAR or MNAR.
- **Sources:** ticket [128](tickets/imputation-protocol/128-cpu-extras.md).

### E260 · HyperImpute on Block 4's transplants (pre-registered 2026-12-23 GMT-3)

- **Status:** done (done)
- **Hypothesis:** none; descriptive.
- **Scenarios:** `tmatch_20nan` on 3 donor tables, 9 items, medusa1 CPU, transductive.
- **Measures and decision rule:** B2 against it in `impute_score`, MAE, `dist_score`, `sw_score`; no call.
- **Results:** 9 items, 45 folds, 0 failed. `impute_score`: `mimic-sofa` −23.8%, `mimic-cardio` −18.0%, `mimic-wide` −15.1%, all better; MAE the same way (−17 to −30%). `dist_score`: better on `mimic-wide`, none on the other two. `sw_score`: better on `mimic-cardio`, none on `mimic-sofa`, worse on `mimic-wide`.
- **Conclusion:** Descriptive, no call. HyperImpute scores above 1.0, behind mean/mode, on all three.
- **Sources:** ticket [128](tickets/imputation-protocol/128-cpu-extras.md).

### E261 · Censor-MNAR on the large tables (`t100`, pre-registered 2026-12-23 GMT-3)

- **Status:** done (P1 supported; P2 refuted; P3 supported)
- **Hypothesis:** H1d on a second self-censoring family: when a column's lowest or highest values go missing with certainty, every imputer
  leans toward the observed side; the question is whether B2 still beats `bar` and TabPFN v2, and leans less.
- **Scenarios:** B2 (`configs/b2.json`, readout H) and TabPFN v2 on 23 new variants of `letter`, `pendigits`, `gas-drift`, `texture`,
  `wall-robot-navigation` and `mimic-wide-donor` (data seed 8060): 10 at the MCAR counts of 40 and 60nan, 1 at MIMIC's MCAR counts, 6 by the
  MissBench paper's rule (q = 0.25) and their 6 uniform controls. The nine classics with fills; MIWAE and not-MIWAE on the CPU, also on
  the 11 MCAR partners. Seeds 7001–7003, five folds, already used on these tables (deviation from ADR 0026, declared).
- **Measures and decision rule:** P1, B2's aligned bias above 0 on all 17 Censor variants. P2, `impute_score` on the 10 primary variants against
  `bar` and TabPFN v2, Holm over the two within a variant: supported if better on at least 5 and worse on at most 1, refuted if worse on more
  than better. P3, not-MIWAE − MIWAE on |bias|, Censor minus MCAR, where both score under 1.0. `sw_score` and `dist_score` co-primary, beside.
  P4 to P6 descriptive (ranking of shifts, against `probit_60nan`, against the LOD reference). Nadeau–Bengio at 1/4; 2/7 and t beside.
- **Amendment 2026-12-23, before any cell ran:** `gas-drift` waits, by the user's word. Five tables: 19 new variants, 8 primary, 14 Censor.
  P1 over 14; P2 supported if better on at least 4 of 8 and worse on at most 1. B2 and TabPFN v2 run on the cluster, the rest on medusa1's CPU.
- **Results:** Read once 2026-12-23 19:19 GMT-3 at `22eb7b8` ([report](reports/e261-censor-mnar.md)). P1 supported: B2's aligned bias above 0 on 14 of 14.
  P2 refuted twice: `impute_score`, better / none / worse of 8, 0/2/6 against `bar` (gaps +0.1% to +21.8%) and 0/1/7 against TabPFN v2 (−0.1% to +17.8%);
  `sw_score` 0/3/5 and 2/1/5, `dist_score` 0/2/6 and 1/2/5. Outside the call, MIMIC and q = 0.25: 1/0/5 and 1/1/4. Censor minus MCAR, B2 loses ground on 8 of 8
  against `bar` and 6 of 8 against TabPFN v2. P3 supported: not-MIWAE adds less bias than MIWAE on 6 of 6. Mean rank of the shift: not-MIWAE 1.0, HGB 4.4,
  TabPFN v2 4.9, LightGBM 5.2, B2 5.6.
- **Conclusion:** B2's advantage does not extend to deterministic censoring: its mean is ahead of `bar`'s on the eight MCAR partners and behind it on the eight primary
  variants, separated on six. Descriptively, it does not lean less than gradient boosting or TabPFN v2 here, unlike under `probit` (E244 supported, E251 mixed). Modelling the
  mechanism helps: not-MIWAE moves least on all eight primary pairs. Five tables, seeds read before; 4 cells outside the primary variants came from medusa1 (note in the ticket).
- **Sources:** ticket [130](tickets/imputation-protocol/130-censor-mnar.md); `datasets/generate_censor.py`, `datasets/censor_manifest.json`.

### E262 · X37: B2 on eight tables no run had read (pre-registered 2026-12-24 GMT-3)

- **Status:** done (P1 supported; shelved and reopened by the user on 2026-12-24, before any run)
- **Hypothesis:** B2's Block 1 standing (E237) holds on tables outside every earlier choice: ahead of `bar` and missForest, no call against
  `strong_live`, not ahead of TabPFN v2.
- **Scenarios:** B2 (`configs/b2.json`, readout H) and TabPFN v2 on eight OpenML tables drawn by a fixed rule (four numerical, four mixed): 32 MCAR variants
  (20 to 80nan), 8 MAR and 4 probit MNAR at 60nan. Seeds 7001–7003, five folds, 132 items an arm, on the cluster. TabPFN v2 is capped at ten categories a target column.
- **Measures and decision rule:** `impute_score`. P1, against `bar` on MCAR: supported if Wilcoxon p < 0.05 with B2 ahead and worse on at most 4 of 32; refuted if
  p < 0.05 with `bar` ahead or worse on more than better. P2, missForest, `strong_live` and TabPFN v2, Holm over three. P3, MAR and MNAR against `bar` and TabPFN v2 by
  E236's tally rule. Beside: the other metrics, by type and by rate. Read once.
- **Amendment 2026-12-24, before any run:** by the user, `theorem-proving` (17.3% repeated rows) is out and the next of the drawn order, `hazelnut`, takes its place;
  the study runs in two lots of four tables and is read once, after both.
- **Results:** 132 / 132 runs an arm, 0 failed. P1, `bar`: −2.7%, p 0.0234, 19/12/1 of 32. P2: missForest −8.9% (Holm p 0.070, 24/8/0), `strong_live` −1.8% (0.109, 18/13/1), TabPFN v2 +0.5% (0.461, 6/22/4), no call on any. P3, MAR: `bar` 3/5/0 of 8 mixed, TabPFN v2 1/4/3 refuted; probit: `bar` 2/1/1 of 4 supported, TabPFN v2 1/2/1 mixed. MAE against TabPFN v2 3/12/17.
- **Conclusion:** **P1 supported:** B2's advantage over the simple bar holds on tables no TRIDENT run had read. It is level with TabPFN v2 under MCAR and behind it under MAR. Report: `docs/reports/e262-new-tables.md`.
- **Sources:** ticket [131](tickets/imputation-protocol/131-x37-new-tables.md); `datasets/select_x37_tables.py`, `datasets/build_x37_tables.py`.

### E263 · MAR on Block 1's 12 tables, two rates (pre-registered 2026-12-24 GMT-3)

- **Status:** done (level mixed by opponent; no MAR cost detected)
- **Hypothesis:** B2's standing under MCAR (E237) holds when gaps depend on observed columns, and MAR costs it no ground against the strong classics.
- **Scenarios:** `marf_{20,60}nan` and their uniform controls on 12 tables, seeds 7001–7003. B2 and TabPFN v2 on all 48; MaCoDE, ReMasker (8 tables), HyperImpute and GAIN on the 24 MAR variants.
- **Measures and decision rule:** `impute_score`. Level, per rate: Wilcoxon over 12 tables, Holm over eight opponents. Cost: (B2 − `strong`) and (B2 − `bar`), MAR minus control, Wilcoxon over 12 tables,
  Holm over the two rates. `dist_score`, `sw_score` and MAE beside. Read once.
- **Amendment 2026-12-24 10:00 GMT-3, before the read:** B2 also runs on medusa1; the cluster's copy counts whenever it finished. The reads wait until no B2 job of these lists is alive (ticket 132).
- **Results:** Every item present, 0 failed. 20nan: B2 behind TabPFN v2 (+3.3%, Holm p 0.029), ahead of MaCoDE (−12.2%), ReMasker (−27.3%) and GAIN (−27.5%); no call on `bar`, missForest, `strong_live`, HyperImpute. 60nan: ahead of `bar` (−3.5%, Holm p 0.0488), missForest (−7.0%), MaCoDE (−11.2%), ReMasker (−16.5%) and GAIN (−21.0%); no call on `strong_live`, TabPFN v2 (+3.3%, 0/6/6), HyperImpute. Cost of MAR: none detected at either rate, against `strong` or `bar`. `dist_score` is worse than `bar`'s at the median (+20%, +24%). MAE is worse than TabPFN v2's (+31.1% and +25.3%; no table better).
- **Conclusion:** **No cost of MAR detected.** Under MAR, B2 is ahead of the deep imputers at both rates and of the simple bar at 60nan, and behind TabPFN v2 at 20nan. Report: `docs/reports/e263-mar.md`.
- **Sources:** ticket [132](tickets/imputation-protocol/132-block1-mechanisms.md); `datasets/e263_tables.sha256`.

### E264 · Two MNAR mechanisms on Block 1's 8 numerical tables (pre-registered 2026-12-24 GMT-3)

- **Status:** done (probit: ahead of bar; censor: no call)
- **Hypothesis:** B2 is ahead of `bar` under `probit` self-masking and behind it under deterministic censoring (E261).
- **Scenarios:** `probit_60nan` and `censor_60nan`, two of the latter's tables from E261. B2, TabPFN v2, MaCoDE, HyperImpute, GAIN, not-MIWAE; ReMasker under `probit` only.
- **Measures and decision rule:** `impute_score`, Wilcoxon over 8 tables per mechanism. Primary family `bar` and TabPFN v2, Holm over two; the other opponents apart and descriptive, since Holm over nine cannot
  reach 0.05 with eight tables. Signed bias, `dist_score`, `sw_score` and MAE beside. Read once.
- **Amendment 2026-12-24 10:00 GMT-3, before the read:** B2 also runs on medusa1; the cluster's copy counts whenever it finished. The reads wait until no B2 job of these lists is alive (ticket 132).
- **Amendment 2026-12-24 10:27 GMT-3, before the read:** two descriptive readings, no call: B2 against the LOD reference under censoring, and each mechanism's cost to B2 against MCAR at 60nan (rivals `bar` and TabPFN v2).
- **Results:** every item present, 0 failed. `probit`: ahead of `bar` (−5.9%, Holm p 0.0469, 6/2/0), no call on TabPFN v2 (−0.2%, 2/4/2). `censor`: no call on `bar` (+0.2%, 0/6/2) or TabPFN v2 (+0.2%, 1/4/3). Descriptive: not-MIWAE ahead under censoring (+4.7%, 1/3/4); LOD, told the side, ahead on 7 of 8 tables; bias toward the observed side +0.27 SD (`probit`) and +1.28 SD (`censor`); against MCAR, censoring costs B2 ground to `bar` on 6 of 8 tables, `probit` on 1.
- **Conclusion:** **Ahead of `bar` under self-masking, no call under censoring.** The hypothesis holds for `probit` and was not confirmed for censoring, where most tables leave every method near the mean fill and B2 is 21.8% behind `bar` on `texture`. Report: `docs/reports/e264-mnar.md`.
- **Sources:** ticket [132](tickets/imputation-protocol/132-block1-mechanisms.md); `datasets/e263_tables.sha256`.

### E265 · Downstream under MAR and MNAR on Block 1 (pre-registered 2026-12-24 GMT-3)

- **Status:** done (descriptive)
- **Hypothesis:** none tested; descriptive.
- **Scenarios:** E238's downstream protocol on `marf_{20,60}nan` (12 tables), `probit_60nan` and `censor_60nan` (8 each), 120 units, over every exported fill.
- **Measures and decision rule:** macro-F1 and PR-AUC of LR, MLP and RF, KMeans ARI; medians and Nadeau–Bengio tallies; no call.
- **Results:** 120 of 120 units, 0 failed. B2 minus method, median forest macro-F1 at MAR 20 / MAR 60 / self-masking / censoring: TabPFN v2 −0.004 / −0.006 / +0.001 / +0.002; HGB +0.000 / −0.001 / +0.030 / −0.007; HyperImpute −0.000 / +0.003 / +0.001 / −0.008; mean/mode +0.015 / +0.066 / +0.297 / +0.004; not-MIWAE +0.006 (self-masking) and −0.104 (censoring, 1/2/5); truth −0.019 / −0.068 / −0.182 / −0.523.
- **Note 2026-12-24:** these classifiers train on complete rows. With imputed training rows (E268) the loss under censoring falls from 0.52 to 0.10–0.14 and not-MIWAE's lead mostly goes.
- **Conclusion:** Descriptive, no call. B2's fills are mostly level downstream with the strongest methods under MAR and self-masking; under censoring they cost the forest 0.52 of macro-F1 against the truth, and not-MIWAE's fills are the more useful. Report: `docs/reports/e265-downstream-mechanisms.md`.
- **Sources:** ticket [132](tickets/imputation-protocol/132-block1-mechanisms.md); `datasets/e263_tables.sha256`.

### E266 · Four learned imputers on X37's eight tables (pre-registered 2026-12-24 GMT-3)

- **Status:** done
- **Hypothesis:** as on the earlier tables, B2 is ahead of MaCoDE, GAIN and ReMasker, with no call on HyperImpute.
- **Scenarios:** E262's 44 variants, seeds 7001–7003 and folds. MaCoDE, HyperImpute (transductive) and GAIN on all; ReMasker on the four numerical tables (24 variants). B2's runs are E262's, read before this registration and not rerun.
- **Measures and decision rule:** `impute_score`. MCAR: Wilcoxon over 8 tables, Holm over MaCoDE, HyperImpute and GAIN; ReMasker by the tally rule. MAR and `probit`: the tally rule per method. RMSE, MAE, macro-F1, `dist_score` and `sw_score` beside. Read once.
- **Amendment 2026-12-24 17:30 GMT-3, before the read:** 23 of ReMasker's 72 items run on medusa1 instead of the cluster; the cluster's copy counts whenever both exist (ticket 133).
- **Results:** 468 of 468 items. MCAR: B2 ahead of MaCoDE (-10.9%, 28 / 4 / 0), HyperImpute (-10.5%, 24 / 8 / 0) and GAIN (-31.9%, 26 / 6 / 0), Holm p 0.023 each; ReMasker mixed (-9.0%, 9 / 5 / 2 of 16). MAR and `probit`: supported against all four. Beside, under MCAR: MaCoDE and HyperImpute are ahead by count on `dist_score`, `sw_score` and macro-F1. HyperImpute's fills explode on `taiwan-bankruptcy`; the call holds without that table.
- **Conclusion:** B2's lead in error over MaCoDE and GAIN holds on tables it was not chosen on, and extends to HyperImpute there. No lead over ReMasker is claimed under MCAR. Report: `docs/reports/e266-learned-imputers-new-tables.md`.
- **Sources:** ticket [133](tickets/imputation-protocol/133-learned-imputers-on-new-tables.md); `scripts/explore/e266_read.py`.

### E267 · Choosing an imputer by hiding observed cells (registered 2026-12-24 GMT-3)

- **Status:** done (descriptive)
- **Hypothesis:** the candidate that scores best on masked observed cells is close to the best on the hidden ones under MCAR, and less so under MNAR.
- **Scenarios:** no training. B2, TabPFN v2, MaCoDE and nine classics on Block 1's variants (MCAR 20–80nan, MAR 20 and 60nan, self-masking and censoring at 60nan), seeds 7001–7003; X37's tables beside, without MaCoDE.
- **Measures and decision rule:** descriptive, the scores on the hidden cells had been read, those on the masked ones had not. Per fold, the lowest masked `impute_score` is picked and read on the induced cells: regret against the best in hindsight, and against always-B2 and always-TabPFN v2. The choice "holds" at a level with a median regret of at most 2% and no more variants worse than better against always-B2.
- **Results:** median regret of the pick at MCAR 20/40/60/80nan 3.2/1.3/1.1/0.7%, MAR 20/60nan 3.9/3.7%, self-masking 1.0%, censoring 0.4%; X37's tables 0.2–1.7%. On the same 8 tables at 60nan, MAR is 4.3 points above MCAR (8 of 8, p 0.0078, uncorrected); self-masking and censoring are level with it. No variant where the pick is worse than always-B2. Always-TabPFN v2: regret 0.2–0.9% under MCAR and MAR, where always-B2 has 2.9–4.7%.
- **Conclusion:** Hiding observed cells picks a near-best imputer under MCAR from 40nan and under MNAR, not under MAR. The hypothesis was wrong about MNAR. Under MCAR and MAR a user loses less by always taking TabPFN v2 than by choosing. Report: `docs/reports/e267-choosing-an-imputer.md`.
- **Sources:** ticket [134](tickets/imputation-protocol/134-choosing-an-imputer-and-imputed-training-rows.md); `scripts/explore/e267_read.py`.

### E268 · Classifiers trained on imputed rows (registered 2026-12-24 GMT-3)

- **Status:** done (descriptive)
- **Hypothesis:** none tested; descriptive.
- **Scenarios:** Block 1 under MCAR and MAR at 20 and 60nan, self-masking and censoring at 60nan, 192 units, over the stored fills. Training rows take the fill of the fold in which they were test rows.
- **Measures and decision rule:** macro-F1 and PR-AUC of logistic regression, MLP, forest and gradient-boosted trees, the last also without imputation; medians and Nadeau–Bengio tallies; no call.
- **Results:** 192 of 192 units, 0 failed. Outside censoring B2 is level with or ahead of every imputer but TabPFN v2 (B2 −0.000 to −0.017 of macro-F1, mostly no difference per variant). Boosted trees, B2 minus no imputation: +0.005, −0.003, +0.005, +0.000 at MCAR 20/60 and MAR 20/60, −0.002 under self-masking, −0.069 (0/1/7) under censoring. Training on B2's fills instead of complete rows gains 0.38–0.48 under censoring.
- **Conclusion:** Imputing the training rows too does not change B2's standing. A classifier that reads gaps itself does not clearly gain from B2's fills, and loses under censoring. E265's 0.52 loss and not-MIWAE's lead under censoring came mostly from training on complete rows. Report: `docs/reports/e268-imputed-training-rows.md`.
- **Sources:** ticket [134](tickets/imputation-protocol/134-choosing-an-imputer-and-imputed-training-rows.md); `scripts/explore/e268_downstream.py`.

### E269 · The shuffled-truth control under MAR and MNAR (registered 2026-12-24 GMT-3)

- **Status:** done (descriptive)
- **Hypothesis:** none tested; descriptive. Expected: `dist_score` near 0 for the control everywhere, `impute_score` above 1 except under MNAR; MAR like its matched MCAR; the control's `sw_score` well below its MCAR level under censoring, where every hidden cell sits in one tail.
- **Scenarios:** each column's truths permuted among its scored cells (E182), on E263's 48 variants and E264's 16 plus the same eight tables at MCAR 60nan, seeds 7001–7003, 216 runs already stored. CPU only.
- **Measures and decision rule:** the control's three scores by level; the variants where its `sw_score` reaches E182's floor of 0.10; B2, TabPFN v2 and missForest against it. No call.
- **Results:** 216 of 216 runs. The control's `dist_score` is 0.000 at every level and its `impute_score` 1.28–1.41 (0.77 under censoring). Its median `sw_score`: 0.77 and 0.49 under MAR at 20 and 60nan, 0.39 under self-masking, 0.13 under censoring. It beats B2 on `sw_score` on the same 6 of 12 tables under MAR and matched MCAR, and on 8 of 8 under censoring.
- **Conclusion:** The distribution scores go beside `impute_score`, never in its place, with the control's line printed. Under censoring no imputer reaches the hidden tail. Report: `docs/reports/e269-shuffled-control.md`.
- **Sources:** ticket [135](tickets/imputation-protocol/135-shuffled-control-mar-mnar.md); `scripts/explore/e269_read.py`.

### E270 · TabPFN v3.5 against v2, and B2 against v3.5 (registered 2026-12-24 GMT-3)

- **Status:** done
- **Hypothesis:** v3.5 ahead of v2 on most tables, by a few percent, and B2 behind v3.5 under MCAR.
- **Scenarios:** v3.5 in v2's column-wise wrapper, 8 estimators, without v2's caps, seeds 7001–7003. Stage 1: Block 1's 12 tables at MCAR 20 to 80nan (144 items). Stage 2: X37's eight tables, 44 variants (132). Stage 3: MAR at 20 and 60nan, self-masking and censoring at 60nan (120). B2 and v2 are not rerun. Code: `feat/tabpfn-v35` at `ce40408` (amended before any item ran).
- **Measures and decision rule:** `impute_score`. Stage 1, and again stage 2 on its MCAR variants: P1, v3.5 against v2; P2, B2 against v3.5; two-sided Wilcoxon over tables, Holm over the two. An ordering is general only when both stages call it. Mechanisms: E236's tally rule per level. Beside, without a call: MAE, macro-F1, `dist_score`, `sw_score` with the shuffled control. One read a stage.
- **Results:** 396 of 396 items, none left out. P1: v3.5 ahead of v2, -6.6% on Block 1 (35 / 13 / 0 of 48, Holm p 0.00098) and -3.3% on the new tables (26 / 6 / 0 of 32, 0.016). P2: B2 behind v3.5, +8.4% (0 / 4 / 44, 0.00098) and +4.6% (0 / 8 / 24, 0.016). B2 is also behind under MAR 20nan (+16.2%), MAR 60nan (+9.7%) and self-masking; mixed under censoring, where v3.5 is behind v2 (0 / 6 / 2). On `sw_score` and `dist_score` under MCAR no difference is detected between B2 and v3.5.
- **Conclusion:** Both orderings are general by the registered rule. v3.5 becomes the article's upper reference; v2 stays, since every mechanism study has it. Reports: `docs/reports/e270-tabpfn-v35-stage1-block1.md`, `-stage2-new-tables.md`, `-stage3-mechanisms.md`.
- **Stage 4, registered 2026-12-25 GMT-3 before its items ran:** the rest of E236's grid, Blocks 2 to 4 (30 variants, 90 items), `impute_score` by E236's tally rule per level group, no general claim; and v3.5 under v2's 10,000-row cap on the four variants where it binds (12 items), descriptive. One read.
- **Stage 4, results (read 2026-12-25 02:32 GMT-3, 102 of 102 items):** v3.5 against v2 supported in all five groups (29 / 1 / 0 of 30). B2 against v3.5 refuted under MCAR (0 / 0 / 16, +20.7%), MAR (0 / 0 / 4), self-masking (0 / 0 / 4) and MIMIC `tmatch` (0 / 1 / 2, +3.1%); mixed on MIMIC's natural gaps (1 / 1 / 1). On `sw_score` under MCAR B2 is behind here (2 / 4 / 10, +13.4%). The longer context adds at most 1.4%: the gain is the version's. Report: `docs/reports/e270-tabpfn-v35-stage4-large-and-clinical.md`.
- **Sources:** ticket [136](tickets/imputation-protocol/136-tabpfn-v2-vs-v35.md); `scripts/explore/e270_read.py`.

### E271 · Ways to impute with TabPFN v3.5: column-wise means against OTBench's sequential sampler (registered 2026-12-25 GMT-3)

- **Status:** done (exploration, no call)
- **Hypothesis:** drawing instead of predicting costs `impute_score`; feeding fills to later columns costs little; 8 estimators against 1 give under 2%.
- **Scenarios:** 24 arms from the same fitted predictors: 8 or 1 estimators; the row's other gaps left empty or fed with earlier columns' fills; mean, median, a draw, or OTBench's near-zero-temperature sample. The 18 variants of the exploration set, seed 11.
- **Measures and decision rule:** descriptive, exploration tables only, no claim and no default. `impute_score`, MAE, macro-F1, `dist_score`, `sw_score` against `e8_alone_mean`, this repository's way.
- **Results:** 18 of 18 variants ([report](reports/e271-ways-to-impute-with-tabpfn.md)). OTBench's way against this repository's: `impute_score` +40.3% (0 / 5 / 13), `sw_score` +8.1% (6 / 7 / 5). By step: 1 estimator -0.3%, feeding +3.2%, near-mode sampling +35.4%. One draw at temperature 1: `impute_score` +36.9%, `sw_score` -53.9% (14 / 3 / 1).
- **Conclusion:** The gap comes from sampling, not from the number of estimators; feeding earlier fills costs a little and helps on no variant. The near-zero temperature has neither the mean's error nor the draw's distribution. One seed on exploration tables; E273 tests OTBench's way on the confirmation tables.
- **Sources:** ticket [137](tickets/imputation-protocol/137-ways-to-impute-with-tabpfn.md); `scripts/explore/e271_routes.py`.

### E272 · Every remaining study against TabPFN v2, repeated with v3.5 (registered 2026-12-25 GMT-3)

- **Status:** done
- **Hypothesis:** v3.5 ahead of v2 in most groups, so B2's standing against TabPFN gets worse or stays; no conclusion on a mechanism's cost changes sign.
- **Scenarios:** the 210 items v2 ran on confirmation tables and E270 does not cover, seeds 7001–7003: `gas-drift` (E240), MIMIC's patterns with and without 20% extra context gaps (E236, E247), MAR's rate-matched control (E249, E263), self-masking at 80nan (E250), its other pairs and slopes (E251), censoring at 20 and 40nan, by quartile and its control (E261). v3.5 as in E270. Nothing else is rerun.
- **Measures and decision rule:** each study's own measure, comparison and rule, v3.5 in v2's place; per study, *stands* or *changes*. No new claim across studies. One read a study, when its items are whole.
- **Results:** 210 of 210 items. *Stands:* E249 and E263 (no cost of MAR detected, 3 of 3 lines) and E261 (censoring, 4 of 4). *Changes:* E240 (`gas-drift`, B2 from 4 / 0 / 0 to 0 / 2 / 2, +9.4%), E236 block 4 with E247 (MIMIC, 14 of 27 lines stand; plain context, B2 from 4 / 2 / 0 to 1 / 2 / 3 of 6), E250 (self-masking at 80nan, from 2 / 2 / 0 to 0 / 0 / 4, +2.8%), E251 (bias, 1 of 8 lines stands).
- **Conclusion:** B2's leads over TabPFN in these studies were leads over v2: with v3.5 only `mimic-wide_natural` with a plain context is left among them (-1.2%). Real gap patterns still cost TabPFN more than B2 on `cardio` and `wide`, without turning the order. Reports: `docs/reports/e272-*-v35.md`.
- **Sources:** ticket [138](tickets/imputation-protocol/138-v2-studies-repeated-with-v35.md); `scripts/explore/e272_read.py`.

### E273 · OTBench's way to impute with TabPFN v3.5, on the confirmation tables (registered 2026-12-25 GMT-3)

- **Status:** done
- **Hypothesis:** OTBench's way is behind this repository's on `impute_score`, so the article's choice does not hold TabPFN back; on `sw_score` it may lead.
- **Scenarios:** ten of E271's arms on E270's 132 variants of stages 1 to 3, seeds 7001–7003 (396 items). Registered before E271's read, whose results choose nothing here.
- **Measures and decision rule:** MCAR, Block 1 (12 tables) and again X37 (8). P1, `e1_fed_near` against `e8_alone_mean` on `impute_score`; P2, the same on `sw_score`; P3, B2 against `e1_fed_near` on `impute_score`. Two-sided Wilcoxon over tables, Holm over the three; general only when both sets call it the same way. Steps and mechanisms: descriptive.
- **Results:** 396 of 396 items, none left out. P1: OTBench's way behind ours, +22.2% on Block 1 (0 / 11 / 37 of 48, Holm p 0.0015) and +21.8% on X37 (0 / 5 / 27 of 32, 0.023), general. P2: no call (+7.0% and +0.7%). P3: no call (B2 -11.4%, 31 / 12 / 5, p 0.22; -17.0%, 23 / 6 / 3, 0.16). The near-zero temperature sample costs +22%; 1 estimator against 8 and feeding earlier fills cost under 1%. Under censoring at 60nan OTBench's way leads on both scores.
- **Conclusion:** This repository's wrapper is the one that favours TabPFN v3.5 on cell error. B2 is behind v3.5 used our way and not separated from it used OTBench's way. Report: `docs/reports/e273-otbench-way-confirmed.md`.
- **Sources:** ticket [139](tickets/imputation-protocol/139-otbench-way-confirmed.md); `scripts/explore/e271_routes.py`, `scripts/explore/e273_read.py`.

### E274 · B2 with 4 layers, on tables it was not picked on (registered 2026-12-25 GMT-3)

- **Status:** in progress
- **Hypothesis:** 4 layers lead on `sw_score` on the larger tables, with no loss on `impute_score`.
- **Scenarios:** `configs/b2.json` with `LAYERS=4` against B2's own runs: X37's 8 tables at MCAR 20 to 80nan (96 runs) and Block 1's 12 at 60 and 80nan (72), seeds 7001–7003.
- **Measures and decision rule:** per set, `sw_score` and `dist_score`, two-sided Wilcoxon over tables, Holm over the two. *Confirmed* when `sw_score` favours 4 layers on both sets and `impute_score` is worse on at most 3 variants of 56 by Nadeau–Bengio at 1/4. No default changes on this alone.
- **Results:**
- **Conclusion:**
- **Sources:** ticket [140](tickets/imputation-protocol/140-b2-four-layers.md).

### E275 · A draw instead of the mean as TabPFN v3.5's fill (registered 2026-12-25 GMT-3)

- **Status:** done
- **Hypothesis:** the draw leads the mean and B2 on `sw_score`, and is level or behind downstream.
- **Scenarios:** three draws at temperature 1 and the mean, from the same predictors, on E270's 132 variants of stages 1 to 3, seeds 7001–7003 (396 items). Downstream: E268's procedure on its 64 variants.
- **Measures and decision rule:** Block 1, MCAR. P1, draw against mean on `sw_score`; P2, B2 against draw on `sw_score`; P3, draw against mean on PR-AUC averaged over four classifiers (20 and 60nan). Two-sided Wilcoxon over 12 tables, Holm over the three. P1 and P2 again on X37's 8 tables; general only when both sets agree. The shuffled truth is read beside every `sw_score`.
- **Results:** 396 of 396 items and 192 of 192 downstream units. P1: draw ahead of the mean on `sw_score`, -37.9% on Block 1 (36 / 4 / 8 of 48, Holm p 0.0093) and -49.6% on X37 (25 / 4 / 3 of 32, 0.016), general. P2: B2 behind the draw, +72.5% (0 / 5 / 43, 0.0015) and +130.6% (1 / 4 / 27, 0.016), general. P3: draw behind the mean downstream, PR-AUC -0.0247 (0 / 9 / 15 of 24, 0.0015), Block 1 only. `impute_score` 45.1% and 39.9% worse. Probabilities averaged over the draws: PR-AUC -0.0057 (p 0.20, no call).
- **Conclusion:** a draw improves the filled table's distribution and worsens its cells and the classifiers trained on it. B2 is level with v3.5 on `sw_score` only while v3.5 fills with its mean. Under censoring no arm passes the shuffled truth. Report: `docs/reports/e275-draw-instead-of-mean.md`.
- **Sources:** ticket [141](tickets/imputation-protocol/141-draws-from-tabpfn.md); `scripts/explore/e271_routes.py`, `scripts/explore/e275_downstream.py`, `scripts/explore/e273_read.py`.

### E276 · Two new draws of Block 1's gaps (registered 2026-12-25 GMT-3)

- **Status:** in progress
- **Hypothesis:** B2's order against TabPFN v3.5, HGB and missForest does not depend on which cells were hidden.
- **Scenarios:** draws 2 and 3 of Block 1 at 60nan under MCAR and MAR (48 variants, the shipped mechanisms with new seeds), seeds 7001–7003. B2 (144 cells, with HGB and missForest beside) and v3.5 (144 items).
- **Measures and decision rule:** `impute_score` primary, `sw_score` secondary, three opponents by two mechanisms. A line whose draw 1 has Wilcoxon p below 0.05 *holds* when draws 2 and 3 keep the sign of its median gap and the tally word does not turn. The order does not depend on the draw when every such primary line holds.
- **Results:**
- **Conclusion:**
- **Sources:** ticket [142](tickets/imputation-protocol/142-new-draws-of-the-gaps.md); `datasets/generate_mcar_draws.py`, `datasets/generate_mar_draws.py`.

### E277 · A draw for every method (registered 2026-12-25 GMT-3)

- **Status:** in progress
- **Hypothesis:** part of the order on `sw_score` comes from filling with a mean, not from the model.
- **Scenarios:** B2, TabPFN v3.5, MaCoDE, HGB and missForest, each with its mean and with the same residual draw, on Block 1 at MCAR 20 and 60nan, seeds 7001–7003. Numbers: the fill plus an error on fold k's own validation rows, every observed cell hidden once in five disjoint masks. Classes: sampled from the method's predicted probabilities. All five are fitted again (72 items each), B2 with its weights saved.
- **Measures and decision rule:** primary, B2 against v3.5 on `sw_score`, both with the residual draw, two-sided Wilcoxon over 12 tables, p < 0.05. Secondary, B2 against the other three, Holm over three. The same tests on the mean fills say whether an order belongs to the method or changes with the readout. v3.5's own draw is descriptive. Downstream by E268's procedure, no call.
- **Results:**
- **Conclusion:**
- **Sources:** ticket [143](tickets/imputation-protocol/143-a-draw-for-every-method.md).

### E278 · Cost of the gaps against cost of the choice, with imputed training rows (registered 2026-12-25 GMT-3)

- **Status:** in progress
- **Hypothesis:** at 80nan the gaps cost less than the article's 0.238 of PR-AUC, and still more than twice the choice of imputer at 60 and 80nan.
- **Scenarios:** E268's procedure on stored fills, Block 1 at MCAR 40 and 80nan and three MIMIC tables with transplanted gaps, seeds 7001–7003 (81 units); TabPFN v3.5's mean added. No imputer is trained.
- **Measures and decision rule:** descriptive, no call. Cost of the gaps: complete table minus the best imputer. Cost of the choice: best minus worst of the article's strong five. Medians over tables, logistic PR-AUC first. The article's "two to five times" stays if the ratio at 60 and 80nan rounds to between 2 and 5.
- **Results:**
- **Conclusion:**
- **Sources:** ticket [144](tickets/imputation-protocol/144-downstream-40-80-and-mimic.md); `scripts/explore/e278_downstream.py`.

### E279 · Signed bias of TabPFN v3.5 under MNAR (registered 2026-12-25 GMT-3)

- **Status:** done
- **Hypothesis:** v3.5 has the smallest bias under self-masking and is level with v2 under censoring.
- **Scenarios:** E264's measure and code on v3.5's stored fills, 8 numerical tables of Block 1 at `probit_60nan` and `censor_60nan`, seeds 7001–7003. No model runs.
- **Measures and decision rule:** descriptive, no call. Mean aligned bias per table, and v3.5's absolute bias against five methods' with Nadeau–Bengio intervals at 1/4.
- **Results:** 48 of 48 items. Self-masking: mean bias +0.223, the smallest of 17 methods; smaller than B2's on 7 tables of 8 (7 / 1 / 0) and than v2's on 7 (7 / 0 / 1). Censoring: +1.259 against v2's +1.254 and B2's +1.275 (3 / 3 / 2 against B2); not-MIWAE +0.657.
- **Conclusion:** under self-masking v3.5 is the least biased and still fills below the truth on every table. Under censoring it is no better than v2; only a model of the mechanism, or knowing the side of the cut, moves the bias much. Report: `docs/reports/e279-signed-bias-v35.md`.
- **Sources:** ticket [145](tickets/imputation-protocol/145-signed-bias-of-v35.md); `scripts/explore/e279_bias.py`.

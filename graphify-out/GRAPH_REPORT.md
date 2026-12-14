# Graph Report - TRIDENT  (2026-12-14)

## Corpus Check
- 911 files · ~2,103,064 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 10012 nodes · 19778 edges · 585 communities (526 shown, 43 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 538 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `90c19ca6`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- transformer.py
- test_opt_search_space.py
- resolve_training_request
- Answer
- test_mirroring.py
- encoder_20nan_h_run.py
- 3. Design and methodology critiques judged sound
- TRIDENT Architecture
- Answer
- generate_splits.py
- SyncError
- Answer
- selection_replication_report.py
- trident
- tabpfn_seed_sets_report.py
- 2026-10-22-results-consolidated.md
- fold_table
- decoding.py
- TRIDENT Backlog: Bugs, Pendencies and Improvements
- score_baselines
- test_training_tracking.py
- strong_utility_h_run.py
- fit_calibration
- imputation_baselines.py
- backfill
- Findings
- backfill_lr_scheduler_tag.py
- Reduced Optuna Search for Imputation: Implementation Plan
- preprocess_table
- test_training_decoding.py
- mlflow_utils.py
- c1_report.py
- test_prune_cache.py
- spread_mechanisms.py
- run_hyperparameter_optimization
- backfill_baseline_imputers.py
- Imputation Decoder Task Implementation Plan
- Resolution
- tuned_baselines.py
- Answer
- 05. Third-party stubs for sklearn and scipy
- complete_configuration
- interval
- Findings
- 02. Request, hyperparameters and command line
- Reduce the imputation search to the knobs that move it, score it on the validation split, and promote its result explicitly
- column_wise_report.py
- 03. Imputation metrics as pure functions
- wide_tabpfn_report.py
- categorical_strata.py
- 06. The decode stage
- 07. Imputation artifacts
- 08. Runner, MLflow identity, batch summary
- 09. Tag backfill
- 10. Optuna for the imputation task
- gap_reliance.py
- Map: Imputation decoder task
- summarize_cross_validation
- conformal_row_gaps.py
- _View
- DatasetSpec
- 10. Record the design: ADR and implementation plan
- model
- backfill_decode_checkpoint_tag.py
- summary.py
- backfill_decode_calibration_tag.py
- h_estimator_report.py
- StoreError
- architecture_report.py
- TRIDENT README
- backfill_encoder_final_norm_tag.py
- Counter
- pretrain_gap_token_report.py
- 01. Search-space profiles
- Findings
- Verdicts
- 02. The search objective on the validation split
- 04. The importance artifact
- 05. The launcher and the six studies
- 06. The comparison and the documentation
- Verdicts
- Verdicts
- MacodeImputer
- test_imputation_artifacts.py
- MissForestImputer
- run_confirmatory_queue.sh
- sync_remote.py
- gap_token_replication_report.py
- sliced_loss_h_report.py
- impprobe_arms.py
- pretrain_probe.py
- mimic_report.py
- test_sync_remote.py
- off_mcar_contrast_h_report.py
- 03. Task-keyed lookup and explicit promotion
- Research: third-party stub strategy for sklearn and scipy
- Keep missForest outside the baseline bar, and put a single-pass LightGBM in it
- EmaTargetPretrainer
- 06. The hyperparameter JSON schema and the three naming layers
- 07. Enforcing the constants convention beyond what the checker catches
- 09. Record the design: ADR 0006 and the implementation plan
- test_decode_sliced_loss.py
- Map: Typing and naming standard for TRIDENT
- Addendum — the Optuna results, 2026-09-15
- 2. Confirmed defects
- Findings
- test_typing_gate.py
- Findings
- Findings
- Verdicts
- Verdicts
- Findings
- Verdicts
- Findings
- Findings
- Findings
- Findings
- Verdicts
- Verdicts
- Findings
- Verdicts
- Verdicts
- Findings
- Verdicts
- Verdicts
- Verdicts
- backfill_decode_gap_token_tag.py
- Fidelity audit of `CONSOLIDATED.md`
- test_backfill_baseline_imputers.py
- §8 — Experiments run 2026-09-17
- TRIDENT Experiment Tracking Context (CONTEXT.md)
- Consolidated report — the imputation work on `feat/imputation-task`
- 4. What the experiments can and cannot support
- Appendix: every reader's summary lines (`results_digest.py`, unedited)
- Add an imputation task with a value decoder, keep classification the default, and tag it in MLflow
- sliced_fresh_read.py
- Entries
- RsyncTransport
- build_fold_result
- DirectoryServer
- batched_heads_report.py
- Transport
- gap_token_report.py
- NDArray
- pretrain_decode_budget_report.py
- test_baseline_cache.py
- selection_report.py
- 2026-10-23-classification-step-zero.md
- ADR 0037: The bigger encoder on pendigits and letter at 40 and 60nan
- _FillView
- Overnight on gorgona8, 2026-09-29/30
- 8. The configuration for ticket 08
- deployable_hybrid.py
- test_embedder.py
- _MetricClock
- 01. Research: how do imputation papers score mixed-type tabular imputation?
- backfill_search_objective_tag.py
- What does pre-training contribute to imputation? (pre-registered 2026-09-29)
- decode_patience_batch_report.py
- test_leadership.py
- Mirror every run into one derived MLflow experiment per task
- sliced_loss_h_run.py
- pretrain_objective_report.py
- start_mlflow.sh script
- Apply the decoder's per-column heads in batched operations by default
- stage4_gbdt.py
- TASKS.md
- main
- The deployable hybrid on `mimic-wide`: safe and still a gain where TabPFN alone is weak? (E178, T57; pre-registered 2026-11-13 08:28 GMT-3)
- mirror_run_tree
- new_tables_k_seeds_h_report.py
- joint_draws.py
- mnar_family.py
- runtime_environment_tags
- h_sentinel_report.py
- TabPFNImputer
- _DisabledMlflow
- test_training_pretraining.py
- run_pretrain_decode_budget_queue.sh
- Next up, in the recommended order
- wide_tabpfn_run.py
- run_decode_patience_batch_queue.sh
- test_backfill_decode_patience_tag.py
- backfill_decoder_heads_tag.py
- test_remasker.py
- run_pretrain_objective_queue.sh
- calibration-as-imputation-output.md
- propensity_weights
- c15_run.py
- tally
- 09-scarce-confirmation.md
- TabularEmbedder
- run_gap_token_queue.sh
- run_column_wise_queue.sh
- Does the candidate configuration hold on all 21 imputation variants? (pre-registered 2026-10-01)
- Rascunho: TRIDENT como imputador — fundamentação, metodologia, resultados e direções
- _per_column
- new_tables_hybrid.py
- run_selection_queue.sh
- run_batched_heads_queue.sh
- large_batch.py
- run_pretrain_gap_token_queue.sh
- Does a bigger encoder help the large tables? (pre-registered 2026-10-06)
- 04. The decoder model
- Apontamentos por slide
- Does ADR 0037's bigger encoder help off MCAR? (E119; pre-registered 2026-11-03)
- deployable_calibration_report.py
- mnar_family_report.py
- remask_ensemble.py
- remasker_offmcar_report.py
- MeanModeImputer
- fold_metrics
- run_gap_token_replication_queue.sh
- confirmation_report.py
- tabpfn_sliced_report.py
- meeting_figures.py
- store_merge.py
- test_backfill_lgbm_baseline.py
- EncodedTable
- run_selection_replication_queue.sh
- generate_mar_family.py
- ADR 0036: A large batch and a longer decode on pendigits and letter at 20 and 40nan
- new_tables_report.py
- retune_report.py
- run_architecture_queue.sh
- as_category_strings
- mar_family_report.py
- 2026-10-19-t28-why-pretraining-adds-little.md
- build_mimic.py
- 02-equivalence.md
- test_end_to_end_flags.py
- deep_baselines.py
- report_common.py
- Was E99's TabNet undertrained? Its tuned configuration with a bigger budget (E106; pre-registered 2026-11-01 11:26 GMT-3)
- architecture_size_report.py
- decode_metric_run.py
- mnar_bias_report.py
- Does ADR 0018's bigger encoder help off MCAR at 20nan? (E121; pre-registered 2026-11-03)
- 51-decode-metric.md
- E163 on fresh seeds (E166, T55; pre-registered 2026-11-09 00:57 GMT-3)
- c15_stage0.py
- checkpoint_report.py
- 3. Hypotheses
- classcond_run.py
- test_generate_mnar.py
- Proposal: multiple imputation with draws joint across a row's gaps (would be E179, T56; drafted 2026-11-13 20:24 GMT-3)
- mfreplay_arms.py
- occlusion_spread.py
- mcar_draws_report.py
- mimic_mortality.py
- _ValidationGapScore
- tabpfn_report.py
- electricity_report.py
- make_mimic_variants.py
- cross_machine.py
- stage4_trident.py
- Stating the imputation results on H, the deployable readout (plan, 2026-12-09 13:27 GMT-3)
- Plan: improve the imputation experiment protocol and baselines (2026-10-17)
- calibration_report.py
- mar_smoke_report.py
- test_backfill_strong_tier.py
- test_report_common.py
- mimic_wide_steps_h_run.py
- parents
- backfill_decode_mask_weighting_tag.py
- backfill_embedding_lookup_tag.py
- Does pre-training help classification under the upstream code's defaults? (E118; pre-registered 2026-11-03)
- TRIDENT on 10,000 rows of `mimic-wide` at the full table's optimizer steps: is the capped arm's loss rows or steps? (E180, T57; pre-registered 2026-11-14 19:39 GMT-3)
- mar_tuned_bar_report.py
- Ticket 0003: Training Loop Performance (Behavior-Preserving)
- TRIDENT against MLP and SAINT under MAR and MNAR at 60nan (E115, descriptive; pre-registered 2026-11-03 00:53 GMT-3)
- An equal, validation-only tuning budget for the baselines (E42; pre-registered 2026-10-16)
- Confirmation on the 15 unused variants (E44; pre-registered 2026-10-16)
- stage4_tally.py
- sliced_loss_run.py
- backfill_pretrain_gap_token_tag.py
- indicator_utility.py
- Does pre-training help classification with ten folds and five seeds? (E87; pre-registered 2026-10-28)
- off_mcar_contrast.py
- readout_key
- barcheck_verdicts.py
- Linear baselines and the missing per-fold baselines, on the decoder's cells (E41; pre-registered 2026-10-16)
- The full MNAR family: spambase, the 20nan rung and biodeg's tilt dial (E46; pre-registered 2026-10-17)
- Design (fixed before launch)
- Stages
- What the imputation studies support, as of 2026-11-05 (consolidated)
- collapse_probes_report.py
- Services
- 2026-10-17-experiment-improvements.md
- test_backfill_decode_encoder_tags.py
- A deployable calibration: fitted on the validation mask, read with H (E47; pre-registered 2026-10-18)
- An MNAR smoke family: value-dependent missingness at the MCAR counts (E45; pre-registered 2026-10-17)
- backfill_decode_huber_delta_tag.py
- run_retune_queue.sh
- steps_rule.py
- backfill_decode_sw_weight_tag.py
- biodeg_h_report.py
- h_sentinel_run.py
- off_mcar_contrast_h_run.py
- A deployable decode checkpoint (E43; pre-registered 2026-10-16)
- Does the re-masking spread still rank errors under MNAR and MAR? (E84; pre-registered 2026-10-27)
- ReMasker as an external deep baseline (E157, T53; pre-registered 2026-11-06)
- ADR 0031 decision 6's hybrid on the MIMIC-IV tables with natural gaps (E173, T55; pre-registered 2026-11-10 16:45 GMT-3)
- decode_curves_report.py
- 05. Data support for evaluation
- 03-stage1.md
- barcheck_tally.py
- 11-h2-external-gate.md
- prauc_classification.py
- TabPFN v2's classifier on E87's ten folds, plain and class-balanced (E92; pre-registered 2026-10-28)
- Deep baselines for classification: does TRIDENT generally beat MLP, SAINT and TabNet? (E99; pre-registered 2026-10-31 21:34 GMT-3)
- Does an EMA target make classification pre-training help? (E112, T13; pre-registered 2026-11-02 10:17 GMT-3)
- uncalibrated_utility_read.py
- backfill_pretrain_objective_tag.py
- mimic_wide_steps_h_report.py
- ReMasker on letter, the paper's rule (E159, T53; pre-registered 2026-11-07 21:43 GMT-3)
- ReMasker off MCAR: the MAR and MNAR families (E160, T53; pre-registered 2026-11-07 21:46 GMT-3)
- ADR 0031 decision 6's hybrid at the thesis seeds, on the 26 MCAR variants (E174, T54; pre-registered 2026-11-10 16:40 GMT-3)
- A MIMIC-IV table past TabPFN's context: does the decoder hold against TabPFN v2 there? (E176, T57; pre-registered 2026-11-12 23:49 GMT-3)
- run_adr36_thesis_queue.sh
- run_blend_weights_queue.sh
- run_calibration_queue.sh
- run_checkpoint_queue.sh
- run_cls_ema_queue.sh
- run_cls_tenfold_queue.sh
- run_confirmation_queue.sh
- run_default_refresh_queue.sh
- run_deployable_calibration_queue.sh
- run_deployable_hybrid_queue.sh
- run_e111_trident_queue.sh
- run_e115_trident_queue.sh
- run_encoder_levers_queue.sh
- run_frozen_encoder_queue.sh
- run_hybrid_confirmation_queue.sh
- run_hybrid_queue.sh
- run_imputer_utility_chain_gorgona8.sh
- run_large_encoder_queue.sh
- run_mar_family_queue.sh
- run_mar_propensity_queue.sh
- run_mar_smoke_queue.sh
- run_mcar_draws_queue.sh
- run_mnar_family_queue.sh
- run_mnar_smoke_queue.sh
- run_notmiwae_fill_queue.sh
- run_null_gaps_queue.sh
- run_occlusion_queue.sh
- run_stage4_helper.sh
- run_stage4_queue.sh
- run_stage4_sweep.sh
- run_stage4_variants.sh
- run_vae_mnar_queue.sh
- make_mimic_complete.py
- make_mimic_numeric.py
- Remove the promoted imputation files that lose to the defaults
- Hand the tracking store to a remote server whole, one writer at a time
- report
- Does ADR 0031's deployable hybrid hold on the twelve tables of the draw? (E201, T79; pre-registered 2026-12-01 21:36 GMT-3)
- Quick wins and methodology review, 2026-10-16
- stats_reanalyse.py
- encoder_off_mcar_h_report.py
- Thesis table with TabPFN v2 in the strong tier (built by script, 2026-10-21, 17:18 GMT-3)
- Does a value target or a normalised embedding target make pre-training useful? (pre-registered 2026-09-30)
- 0030-an-opt-in-per-cell-uncertainty-signal-from-re-masking.md
- A steps-aware training batch on the small tables (E100, T14; pre-registered 2026-10-30 17:31 GMT-3)
- off_mcar_reseed.py
- wide_huber_report.py
- Does the default's standing hold on the six tables left in the draw? (E200, T78; pre-registered 2026-12-01 17:04 GMT-3)
- gas_drift_h_run.py
- _position
- imputer_prauc.py
- ADR 0031: An opt-in offline hybrid output: KC and TabPFN, per column
- c15_queue.sh
- metric_panel_report.py
- run_cls_stage2_queue.sh
- run_cross_machine_e94_queue.sh
- run_cross_machine_queue.sh
- run_deep_baselines_queue.sh
- run_gap_reliance_queue.sh
- run_hybrid_selection_rules_queue.sh
- run_large_batch_queue.sh
- run_remask_queue.sh
- run_spread_40nan_queue.sh
- run_spread_mechanisms_queue.sh
- run_steps_rule_queue.sh
- run_tabpfn_tenfold_queue.sh
- off_mcar_draws.py
- Score baseline imputers on exactly the cells the decoder is scored on
- build.py
- fair_probe_verdicts.py
- Ticket 0005: Batched MLflow Metric Writes (Behavior-Preserving)
- meansonlyskeptic_probe.py
- Does the H estimator of step 0a hold on tables its pool never saw? (E219; pre-registered 2026-12-10 12:54 GMT-3)
- Does the forest lose on a filled table because it cannot tell a filled cell from an observed one? (E189, T66; pre-registered 2026-11-24 02:03 GMT-3)
- 04-channel-probe.md
- The EMA target at 40 and 60nan on fresh seeds (E114; pre-registered 2026-11-02 22:37 GMT-3)
- Does stopping the decode stage on a validation plateau lose anything? (pre-registered 2026-09-30)
- Does the occlusion map hold under MNAR and MAR? (E88; pre-registered 2026-10-28)
- Does a larger batch with a scaled learning rate keep M's scores? (pre-registered 2026-09-30)
- Does showing the gaps as [MASK] to pre-training help too? (pre-registered 2026-10-05)
- logged_hyperparameters
- occlusion_map.py
- off_mcar_utility_run.py
- Does the default's standing hold on the next three tables never run? (E198, T76; pre-registered 2026-12-01 13:00 GMT-3)
- mechanism_split.py
- TRIDENT against its baselines on `impute_score_classcond`, the score measured against the class-conditional fill (E181, T58; pre-registered 2026-11-17 14:35 GMT-3)
- Does the default decoder at H, the deployable readout, beat the bar, tuned or not, on the twelve new OpenML tables, on the K studies' own seeds? (E221; pre-registered 2026-12-10 17:24 GMT-3)
- Does E147's downstream picture of TRIDENT's fill against the strong imputers change under PR AUC? (E203; pre-registered 2026-12-04 20:34 GMT-3)
- credit-g_80nan ranked by the induced validation gaps (pre-registered 2026-09-28)
- Overnight full-profile studies against the baseline bar (pre-registered 2026-09-28)
- The induced validation objective on the other six variants (pre-registered 2026-09-28)
- Does normalised-target pre-training still help once the decoder gets 450 epochs? (pre-registered 2026-09-30)
- run_e155_chain.sh
- run_e156_chain.sh
- run_imputer_utility_chain.sh
- budgetskeptic_ci.py
- dupskeptic_twinsplit.py
- metricskeptic_e35.py
- Where on categorical columns does the default decoder lose, on kr-vs-kp and credit-g? A descriptive read by class, cardinality and determinedness (E209; pre-registered 2026-12-06 12:46 GMT-3)
- TabPFN v2 as an external foundation-model baseline (E55; pre-registered 2026-10-20)
- On the wide development table `gas-drift`, where does the imputation default stand against TabPFN v2? (E210, T67/T68 follow-up; pre-registered 2026-12-06 12:46 GMT-3)
- encoder_off_mcar_h_run.py
- covered_flags
- Let pre-training regress a masked cell onto its value, or onto a normalised embedding
- Does the default decoder at H, the deployable readout, keep E190's standing on `gas-drift` against the bar and E210's against TabPFN v2, on E190's seeds? (E222; pre-registered 2026-12-10 19:38 GMT-3)
- 01. Per-task fold-ranking contract
- At H, is MAR's effect on the fill's standing lower on `kr-vs-kp`'s first gap draw than on its later draws? (E224; pre-registered 2026-12-11 17:46 GMT-3)
- By downstream PR AUC, does the deployable hybrid close the gap to TabPFN's fill that E205 found? (E208; pre-registered 2026-12-06 12:46 GMT-3)
- Today's default on fresh seeds at 20nan (E51; pre-registered 2026-10-19)
- mfreplay_passes.py
- biodeg_h_run.py
- _rule_selftest
- imputer_prauc_mnar.py
- new_tables_h_report.py
- prauc_tabpfn.py
- Is the occlusion map faithful on H, the deployable model? E78's and E88's designs read at H (E228; pre-registered 2026-12-12 10:20 GMT-3)
- Does the Huber loss's absolute-error gain on `gas-drift` hold on `nomao`, the confirmation wide table, at H? (E214; pre-registered 2026-12-10 23:46 GMT-3)
- Can the default decoder's H be predicted from the K and KC of the same run, with the table left out? (E220; pre-registered 2026-12-10 14:24 GMT-3)
- Does E184's sliced Wasserstein loss term lower the output's sliced score at H, the deployable readout? (E223; pre-registered 2026-12-11 15:03 GMT-3)
- Map: Reduced Optuna search for the imputation task
- imputer_utility_levels.py
- run_mimic_chain.sh
- run_sofa_g1_chain.sh
- run_tabpfn_lanes.py
- test_experimentation_log_index.py
- Experimentation log
- v1.build.py
- cvdepskeptic_mixed.py
- mfreplay_report.py
- 16-categorical-deficit.md
- c15_chain.sh
- results_digest.py
- run_macode_lanes.py
- run_remasker_lanes.py
- tables_manifest.sh
- barcheck_e39mf.py
- barcheck_inventory.py
- c15_chain4.sh
- c1_chain.sh
- c1_diag_extract.py
- c1_diag_plot.py
- h2_chain.sh
- h2c_chain.sh
- experiments/__init__.py
- run_architecture_size_queue.sh
- mlflow_backend
- Is H's fill ahead of the four strong imputers by downstream PR AUC, as E203 found for K? E203's comparison on E208's H fills (E230; pre-registered 2026-12-14 01:23 GMT-3)
- macode_report.py
- strong_tier_overview.py
- 02. Research: how do tabular masked-modeling transformers decode a masked cell back to a value?
- On fresh seeds, is MAR's effect on the fill's standing lower on `kr-vs-kp`'s first gap draw than on its later draws? (E196, T74; pre-registered 2026-11-30 22:34 GMT-3)
- _pr_auc
- Reduced Optuna search for imputation: implementation tickets
- An imputer that models the mechanism: does not-MIWAE shrink the MNAR bias? (E72; pre-registered 2026-10-24)
- wide_huber_nomao_chain.sh
- wide_huber_nomao_chain_gorgona8.sh
- Can the hybrid's weights be chosen without the complete table? (E82; pre-registered 2026-10-27)
- Does the deployable `table` hybrid hold at 20nan? (E95; pre-registered 2026-10-29)
- test_backfill_search_objective_tag.py
- 04. Decoder architecture and the stage that trains it
- The deployable hybrid on the MIMIC-IV transplant variants (E163, T55; pre-registered 2026-11-08 21:08 GMT-3)
- 06. How are imputation runs identified in MLflow?
- 07. Prototype: the human-friendly imputed-vs-actual preview
- 08. CLI flag and hyperparameter schema for the imputation task
- 09. How does the training package branch per task without touching classification?
- TRIDENT on 10,000 rows of `mimic-wide`: does the lead over TabPFN v2 need the other rows? (E177, T57; pre-registered 2026-11-13 08:28 GMT-3)
- Does ADR 0018's bigger encoder at 20nan under MCAR hold at H? SMALL against BIG on fresh seeds (E231, T86; pre-registered 2026-12-14 01:23 GMT-3)
- Where does the imputation default stand on a wide table? (E190, T67; pre-registered 2026-11-25 13:35 GMT-3)
- By downstream PR AUC, is TRIDENT's fill ahead of TabPFN's, the strong imputer E203 left out? (E205; pre-registered 2026-12-05 11:58 GMT-3)
- 01. The held set and the ranges
- 02. The search objective is scored on the validation split
- 03. Study protocol: datasets, variants, budget, schedule, seed
- 04. Where a promoted configuration lives and how a run finds it
- 05. The search-space profile flag and its record
- 06. Checking the reduction and proving the tuning helped
- 07. Task: repair the imputation Optuna path and prove it with a two-trial study
- Under MNAR, by downstream PR AUC, is TRIDENT's fill ahead of TabPFN's on fresh seeds? (E207; pre-registered 2026-12-05 17:48 GMT-3)
- c1_run.py
- opt.py
- mimic_wide_steps_h_chain.sh
- imputation-decoder/map.md
- Path
- off_mcar_contrast_h_chain.sh
- Does TRIDENT still lead MLP and SAINT at 40–80nan when classification is scored by PR AUC? (E202; pre-registered 2026-12-04 19:49 GMT-3)
- Does TabPFN v2 still lead TRIDENT's classification when scored by PR AUC, on E202's folds? (E204; pre-registered 2026-12-05 11:58 GMT-3)
- Does the bigger encoder's gain off MCAR on pendigits and letter hold on H, the deployable readout? (E218; pre-registered 2026-12-09 18:43 GMT-3)
- Can fewer or better-fed choices close the deployable hybrid's gap to TabPFN? (E89; pre-registered 2026-10-28)
- Does the deployable hybrid's `table` rule hold on fresh seeds, and where it is not needed? (E90, E91; pre-registered 2026-10-28)
- Does the deployable `table` hybrid hold under MNAR and MAR? (E93; pre-registered 2026-10-29)
- Which score orders imputers as a classifier does, across TRIDENT, the strong baselines and three mechanisms? (E147, a pilot; pre-registered 2026-11-05 as E149)
- Do H's and TabPFN v2's fills hold on a distributional score that sees the rows (E182's sliced Wasserstein)? (E226; pre-registered 2026-12-12 00:38 GMT-3)
- Does H's fill help a downstream forest more than leaving the gaps, and does E186's split by table hold at H? (E227; pre-registered 2026-12-12 09:12 GMT-3)
- Do the large-table defaults hold at H under MCAR? E104's, E116's and E109's trainings read again at the deployable readout (E229; pre-registered 2026-12-12 10:48 GMT-3)
- H against missForest on E44's confirmation set, the half of step 0b's confirmation block that is on this disk (E232, T86; pre-registered 2026-12-14 01:23 GMT-3)
- 83 · E194: does E192's `kr-vs-kp` call repeat on its own gap draw under E193's seeds?
- Does the default's standing on `biodeg` hold against the tuned bar? (E199, T77; pre-registered 2026-12-01 13:00 GMT-3)
- Does the by-table split of E186 and E187 (fill or leave the gaps) hold when scored by PR AUC? (E206; pre-registered 2026-12-05 14:49 GMT-3)
- Do E201's losses of the deployable hybrid to TabPFN on categorical tables repeat on fresh seeds? (E211; pre-registered 2026-12-07 21:56 GMT-3)
- At H, is the 10,000-row decoder's loss on `mimic-wide` still rows, not steps? E180's three arms read at the deployable readout (E225; pre-registered 2026-12-11 23:48 GMT-3)
- gas_drift_h_chain.sh
- gas_drift_h_chain_gorgona8.sh
- h_sentinel_chain.sh
- new_tables_k_seeds_h_chain.sh
- sliced_loss_h_chain.sh
- wide_huber_run.py
- Add missForest, with random forests and with LightGBM, to the baseline imputers
- Ticket 0004: Exact original units in the imputation preview
- Does the default's standing on `biodeg` against the bar, tuned or not, hold on H, the deployable readout? (E217; pre-registered 2026-12-09 18:43 GMT-3)
- ReMasker with the paper's re-mask count (E158, T53; pre-registered 2026-11-07 08:15 GMT-3)
- Does the default's standing hold on tables never run? (E197, T75; pre-registered 2026-11-30 22:37 GMT-3)
- large_tables_h_chain.sh
- Use a bigger encoder for imputation on pendigits_20nan and letter_20nan
- Does a deeper, wider or normed encoder impute better? A screening (pre-registered 2026-10-05)
- Do batched decoder heads change anything but the training draw? (pre-registered 2026-09-30)
- Does the default's standing on a wide table repeat on `nomao`? (E191, T68; pre-registered 2026-11-27 00:25 GMT-3)
- Keep gorgona8's store on its SSD, copied to its hard disk every ten minutes
- The deep baselines at 00 and 20nan, descriptive (E107; pre-registered 2026-11-01 09:22 GMT-3)
- E99 on fresh seeds: TRIDENT against MLP and SAINT at 40–80nan (E111; pre-registered 2026-11-02 00:01 GMT-3)
- Where does the deployable hybrid lose to TabPFN: the validation pick, the rule's objective, or neither? (E213; pre-registered 2026-12-08 17:26 GMT-3)
- Does the Huber loss's absolute-error gain on `gas-drift` hold on H, the deployable readout? (E215; pre-registered 2026-12-09 15:25 GMT-3)
- Does the default decoder at H, the deployable readout, beat the bar, tuned or not, on the twelve new OpenML tables? (E216; pre-registered 2026-12-09 15:39 GMT-3)
- run_occlusion_h_medusa_queue.sh
- directions
- pendigits at batch 1024 with the learning rates x4, and a longer decode (E101, T11; pre-registered 2026-10-30 20:31 GMT-3)
- pendigits' large batch and longer decode on fresh seeds (E102; pre-registered 2026-10-30 23:14 GMT-3)
- The large batch and longer decode on letter and electricity (E103; pre-registered 2026-10-31 00:17 GMT-3)
- The large batch where it helped: pendigits and letter at 20 and 40nan, on fresh seeds (E104; pre-registered 2026-10-31 10:14 GMT-3)
- The large batch on pendigits_60nan, on fresh seeds (E109; pre-registered 2026-11-01 22:16 GMT-3)
- The bigger encoder on pendigits and letter at 40 and 60nan, on today's defaults (E113, T32; pre-registered 2026-11-02 17:22 GMT-3)
- The bigger encoder on pendigits and letter at 40–60nan, on fresh seeds (E116; pre-registered 2026-11-03 01:45 GMT-3)
- 48-bigger-encoder-80nan.md
- The deployable hybrid with missForest where TRIDENT trails it (E162, T54; pre-registered 2026-11-08 11:01 GMT-3)
- The cross-fit side pick on the other 26 variants (E169, T54; pre-registered 2026-11-09 19:17 GMT-3)
- K and S on fresh seeds: does E186's downstream reading repeat? (E187, T64; pre-registered 2026-11-22 17:27 GMT-3)
- Does the default's standing against the bar hold on `biodeg`, the confirmation table, on fresh seeds? (E195, T73; pre-registered 2026-11-30 22:29 GMT-3)
- 03. What is the imputation ground truth, and on which cells is error scored?
- 05. Loss, error metrics and the imputation fold-ranking metric
- 11. Multi-rate evaluation: across runs or within one run?
- 12. Should the [NULL] path be scored as a diagnostic?
- 13-optuna-for-imputation.md
- 14. A regression fixture for the imputation task
- h_overnight_chain.sh
- A cross-fit side pick (E168, T54; pre-registered 2026-11-09 00:57 GMT-3)
- Outcome
- Outcome
- A three-way downstream classification: gaps left missing, the default fills, the fills chosen by `sw_score` (E186, T63; pre-registered 2026-11-22 14:38 GMT-3)
- The cross-fit side pick on the MIMIC-IV transplant variants (E171, T55; pre-registered 2026-11-09 21:18 GMT-3)
- 08. Record the design: ADR 0005 and the implementation plan
- _sanitize
- occlusion_h_chain.sh

## God Nodes (most connected - your core abstractions)
1. `Entries` - 233 edges
2. `main()` - 140 edges
3. `DatasetSpec` - 92 edges
4. `build_folds()` - 86 edges
5. `prepare_dataset()` - 81 edges
6. `resolve_training_request()` - 79 edges
7. `mirror_run_tree()` - 78 edges
8. `complete_configuration()` - 76 edges
9. `mean_mode_baselines()` - 76 edges
10. `Hyperparameters` - 74 edges

## Surprising Connections (you probably didn't know these)
- `compute_cv_summary()` --semantically_similar_to--> `CrossValidationSummary`  [INFERRED] [semantically similar]
  README.md → docs/superpowers/plans/2026-08-03-curated-mlflow-cross-validation.md
- `TRIDENT README` --conceptually_related_to--> `kr-vs-kp Categorical Columns`  [AMBIGUOUS]
  README.md → datasets/categorical_columns/kr-vs-kp.txt
- `hourly()` --calls--> `events()`  [INFERRED]
  datasets/build_mimic.py → tests/unit/test_leadership.py
- `test_the_normalised_objective_cannot_be_met_by_rescaling_the_embeddings()` --calls--> `raw()`  [INFERRED]
  tests/unit/test_training_pretraining.py → datasets/build_wide_tables.py
- `make()` --uses--> `GradientBoostingImputer`  [INFERRED]
  docs/reviews/2026-10-16-quick-wins/scripts/budgetskeptic_hgb2.py → src/training/imputation_baselines.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Curated MLflow Cross-Validation Documentation Trail** — docs_adr_0002_curated_cross_validation_mlflow_runs, docs_superpowers_specs_2026_08_03_curated_mlflow_cross_validation_design, docs_superpowers_plans_2026_08_03_curated_mlflow_cross_validation, docs_tickets_0002_mlflow_logged_model_lifecycle [INFERRED 0.85]
- **Training Refactor Documentation Trail** — docs_tickets_0001_training_refactor, docs_superpowers_specs_2026_08_02_training_refactor_design, docs_superpowers_plans_2026_08_02_training_refactor, docs_adr_0001_training_package_with_compatibility_facade, _superpowers_sdd_2026_08_02_training_refactor_task_3_report [INFERRED 0.85]
- **TRIDENT Model Architecture Pipeline** — readme_tabularembedder, readme_tabulartransformerencoder, readme_tridentpretrainer, readme_tridentclassifier [INFERRED 0.85]

## Communities (585 total, 43 thin omitted)

### Community 0 - "transformer.py"
Cohesion: 0.18
Nodes (8): EncoderLayer, FeedForwardNetwork, initialize_weight(), MultiHeadAttention, Simple feed-forward network with two linear layers and ReLU activation, Multi-head attention layer for transformers, Initializes the weight of a layer using Xavier uniform for weights and zeros…, Transformer encoder layer with self-attention and feed-forward

### Community 1 - "test_opt_search_space.py"
Cohesion: 0.12
Nodes (22): build_parser(), define_search_space(), ArgumentParser, The training parser, so a study launched here accepts every flag main.py…, Define the hyperparameter search space for Optuna. ``profile`` is the search-…, Optuna's search space and failure handling, per task (ADR 0004, decision 13)., A trial that could lower the evaluation mask rate would win by hiding less., Attention splits the model width across heads, so the width must divide evenly.… (+14 more)

### Community 3 - "resolve_training_request"
Cohesion: 0.05
Nodes (82): build_training_parser(), ArgumentParser, Namespace, Path, Post-parse validation for mutually exclusive and dependent flags., resolve_training_request(), validate_parsed_args(), Any (+74 more)

### Community 4 - "Answer"
Cohesion: 0.22
Nodes (8): 02. The checker, the strictness ramp and the gate, Answer, Checker: mypy, Question, Scope: all of `src/` plus the entry points, Strictness: `strict = true` with per-module overrides, The baseline this rests on, The gate: a unit test that shells out to mypy

### Community 5 - "test_mirroring.py"
Cohesion: 0.14
Nodes (34): _artifact_paths(), _bare_run(), _dataset(), _history(), fixture, MlflowClient, Path, Run (+26 more)

### Community 6 - "encoder_20nan_h_run.py"
Cohesion: 0.05
Nodes (81): cell_dir(), checks(), expected(), _guard(), Cell, DataFrame, Namespace, Path (+73 more)

### Community 7 - "3. Design and methodology critiques judged sound"
Cohesion: 0.17
Nodes (12): 3.10 The documentation contract, 3.11 Residual leaks and units, 3.1 The evaluation mask is the training corruption helper, and one ADR sentence rests on it, 3.2 The two scored populations are not a pair, and the induced view is out of distribution, 3.3 The search cannot identify a winner, and the winner it publishes is selection-biased, 3.4 Checkpoint selection is a different objective from the one that ranks the fold, 3.5 What `impute_score` normalises, and what the record keeps of it, 3.6 Pre-training is not measurably contributing, and nothing in the record could say so (+4 more)

### Community 8 - "TRIDENT Architecture"
Cohesion: 0.08
Nodes (26): Building folds — `build_folds` (`src/training/data.py:69`), Contents, Data engineering pipeline, End-to-end training orchestration, Hyperparameter → code wiring reference, Implementation, Implementation, Implementation (+18 more)

### Community 9 - "Answer"
Cohesion: 0.25
Nodes (8): 01. The Python floor moves to 3.11, Acceptance for the bump, Answer, Question, What 3.11 buys, concretely, What was verified, and what was not, Why not further, Why the floor mattered more than it looks

### Community 10 - "generate_splits.py"
Cohesion: 0.07
Nodes (37): DataFrame, Path, The two wide tables, added on a reviewer's request for a table over 100 columns…, raw(), variants(), main(), DataFrame, Fresh MCAR draws of a variant, from its complete table, with the shipped… (+29 more)

### Community 11 - "SyncError"
Cohesion: 0.10
Nodes (46): adopt(), copy_store(), default_master(), find_rsync(), journal_mode(), main(), open_store(), Connection (+38 more)

### Community 12 - "Answer"
Cohesion: 0.25
Nodes (8): 03. Five StrEnums, and where constants live, Answer, Decision: homes split keys from values, Decision: `StrEnum`, with the tuples derived, Domain-modeling note: no CONTEXT.md changes, Implementation cautions for the execution tickets, Question, What the diagnosis actually was

### Community 13 - "selection_replication_report.py"
Cohesion: 0.27
Nodes (14): _best_baseline(), folds(), integrity(), interval(), _path(), DataFrame, ndarray, Pre-registered analysis of the checkpoint replication on E32's seeds… (+6 more)

### Community 15 - "tabpfn_seed_sets_report.py"
Cohesion: 0.33
Nodes (11): cells(), main(), _merge(), mnar(), per_seed(), DataFrame, ndarray, Path (+3 more)

### Community 17 - "2026-10-22-results-consolidated.md"
Cohesion: 0.02
Nodes (105): In five lines, Printout, Reading the per-column tables, T29 · Why the boosters win on electricity, Design (fixed before the first fit), Outcome (2026-11-04, 23:22 GMT-3; 69 of 69 pairs, gorgona8 10 done 23:09 GMT-3, medusa1 59 done before 23:15 GMT-3), Rule, fixed now, TabPFN v2 under informative missingness: native and explicit-mask arms beside A1 (E137, T44; pre-registered 2026-11-04) (+97 more)

### Community 18 - "fold_table"
Cohesion: 0.08
Nodes (40): _bar(), _contrast(), _ledger(), DataFrame, Path, E54, T29's test: is the boosters' lead on electricity carried by ``date`` as a…, _score(), split() (+32 more)

### Community 19 - "decoding.py"
Cohesion: 0.03
Nodes (113): Optimizer, train(), train(), DecodedCells, What the decoder would fill every cell of a batch with. ``categorical_ids`` are…, blocked_position(), fold_dataset(), has_indicator() (+105 more)

### Community 20 - "TRIDENT Backlog: Bugs, Pendencies and Improvements"
Cohesion: 0.07
Nodes (27): B1. The learning-rate schedule completes a full cosine cycle — protected, B2. `--cv_folds 1` crashes, B3. Optuna proposes head counts that crash, and scores them as 0.0, B4. Optuna with MLflow enabled scored every trial 0.0, Bugs, C1. Scaler and encoders are fit before splitting — protected, C2. `"nan"` is a real category next to `[NULL]` — protected, C3. `LABELS` is logged but never used (+19 more)

### Community 21 - "score_baselines"
Cohesion: 0.07
Nodes (57): GradientBoostingImputer, KnnImputer, The stronger baseline: each hidden cell filled from its nearest training rows.…, A learned baseline: one gradient-boosting model per column, in a single pass.…, Each baseline imputer's error on the scored cells, keyed…, score_baselines(), _cells(), _dependent_frame() (+49 more)

### Community 22 - "test_training_tracking.py"
Cohesion: 0.10
Nodes (56): _experiment_id(), get_or_create_experiment(), get_or_create_mirror_experiment(), mirror_experiment_name(), Return the experiment_id for the given dataset, creating it if absent.…, The id of the experiment of this name, created if absent., The mirror experiment for a task, e.g. ``TRIDENT/mirror/imputation``., Return the experiment_id of the task's mirror experiment, creating it if… (+48 more)

### Community 23 - "strong_utility_h_run.py"
Cohesion: 0.05
Nodes (73): Fitter, _aside(), celled(), cells(), finished(), mechanism(), _parents(), Path (+65 more)

### Community 24 - "fit_calibration"
Cohesion: 0.17
Nodes (21): apply_calibration(), Calibration, fit_calibration(), DataFrame, Calibrating the decoder's guesses on the validation split's own gaps. A…, Per column: the shrinking factor of a numerical one, the confidence threshold…, The same cells with calibrated guesses; a column the calibration never saw is…, _threshold() (+13 more)

### Community 25 - "imputation_baselines.py"
Cohesion: 0.04
Nodes (92): FoldScorerFactory, Every current baseline's metrics on each fold's populations, as the run scored…, recompute_folds(), _score_with(), _fitter(), _factory(), main(), E41's offline pass: every baseline, the linear arms included, on one variant's… (+84 more)

### Community 26 - "backfill"
Cohesion: 0.12
Nodes (23): backfill(), BackfillReport, iter_all_runs(), main(), MlflowClient, Run, Stamp a tag onto MLflow runs recorded before that tag existed. A tag that only…, Every run in every experiment, including deleted ones, as (experiment name,… (+15 more)

### Community 27 - "Findings"
Cohesion: 0.13
Nodes (14): 07 - The Optuna search for imputation, Checked and cleared, F-07-10 - The study's running-best file uses classification's promoted filename and holds only the sampled subset, F-07-1 - The search objective cannot resolve the configurations it is ranking; two of the four promoted files were decided by a tie-break, not by the objective, F-07-2 - The objective is measured on exactly the cells that chose the checkpoint, so `optuna/best_objective_value` is a minimum-of-minima, not a validation score, F-07-3 - There is no way to run the defaults arm of ADR 0005's own comparison protocol once a configuration has been promoted, F-07-4 - An imputation run with no promoted file of its own silently loads classification's tuned configuration, F-07-5 - fANOVA silently drops `HEAD_DIM` from the importance ranking, so the check on the reduction cannot see the model width (+6 more)

### Community 28 - "backfill_lr_scheduler_tag.py"
Cohesion: 0.16
Nodes (17): backfill(), BackfillReport, iter_all_runs(), main(), MlflowClient, Run, Backfill the ``lr_scheduler`` tag on MLflow runs recorded before ADR 0003.…, Every run in every experiment, including deleted ones, as (experiment name,… (+9 more)

### Community 29 - "Reduced Optuna Search for Imputation: Implementation Plan"
Cohesion: 0.22
Nodes (9): File structure, Global Constraints, Reduced Optuna Search for Imputation: Implementation Plan, Task 1: Search-space profiles, Task 2: The search objective on the validation split, Task 3: Task-keyed lookup and explicit promotion, Task 4: The importance artifact, Task 5: The launcher and the six studies (+1 more)

### Community 30 - "preprocess_table"
Cohesion: 0.06
Nodes (49): EpochMasker, ndarray, The frame with these cells hidden, as ``draw`` hides the cells it draws.…, An epoch's fresh mask over a frame encoded once, without going back through…, Unified model for the classification task: 1) Generates tabular embeddings…, data : pd.DataFrame or EncodedTable Input rows (possibly masked/null, but in…, TridentModel, evaluation_mask() (+41 more)

### Community 31 - "test_training_decoding.py"
Cohesion: 0.06
Nodes (81): _complete_frame(), _dataset(), _encoder_state(), _fold(), _hyperparameters(), DataFrame, parametrize, The decode stage: training a decoder and scoring what it reconstructs. (+73 more)

### Community 32 - "mlflow_utils.py"
Cohesion: 0.06
Nodes (53): _Entry, RunTag, backfill(), main(), MlflowClient, Stamp the ``host`` tag on runs recorded before it, from their ``gpu_name`` (ADR…, describe(), main() (+45 more)

### Community 33 - "c1_report.py"
Cohesion: 0.11
Nodes (33): anchor(), arms_against_s(), budget(), channel(), confirm(), cosine(), cosines(), fix() (+25 more)

### Community 34 - "test_prune_cache.py"
Cohesion: 0.19
Nodes (12): main(), prune(), PruneReport, Path, Keep a result cache under a size limit, dropping the entries used longest ago.…, _entry(), Path, Keeping a result cache under its size limit by dropping what was used longest… (+4 more)

### Community 35 - "spread_mechanisms.py"
Cohesion: 0.16
Nodes (18): _ledger_path(), _per_seed(), ndarray, Path, E105: does the re-masking spread still rank errors under MNAR and MAR at 40nan?…, Largest tables first, each cell to the least-loaded queue, as E84 dealt them., tally(), todo() (+10 more)

### Community 36 - "run_hyperparameter_optimization"
Cohesion: 0.10
Nodes (56): Namespace, Run hyperparameter optimization with Optuna Annotated ahead of the rest of this…, run_hyperparameter_optimization(), _optuna_args(), MlflowClient, Namespace, Path, Run (+48 more)

### Community 37 - "backfill_baseline_imputers.py"
Cohesion: 0.04
Nodes (86): Pattern, apply_plan(), _arguments(), _baseline_populations(), best_statistics(), _BudgetSpent, candidate_runs(), _children() (+78 more)

### Community 38 - "Imputation Decoder Task Implementation Plan"
Cohesion: 0.14
Nodes (14): File structure, Global Constraints, Imputation Decoder Task Implementation Plan, Task 10: Optuna, Task 11: Regression fixture, documentation, complete verification, Task 1: Per-task ranking contract, classification byte-identical, Task 2: Request, hyperparameters and command line, Task 3: Imputation metrics as pure functions (+6 more)

### Community 39 - "Resolution"
Cohesion: 0.14
Nodes (14): 08. Configure the checker and make it green, Acceptance, Acceptance, Left for ticket 09, Notes, Question, Resolution, The bump: verified, not assumed (+6 more)

### Community 41 - "tuned_baselines.py"
Cohesion: 0.06
Nodes (52): _Constant, A column with nothing to learn from: every fill is the same value., Typed configuration and training workflow modules for TRIDENT., fit_lightgbm_imputers(), LightGbmImputer, bool_, _ColumnModel, DataFrame (+44 more)

### Community 42 - "Answer"
Cohesion: 0.29
Nodes (7): 04. The task-branch union and exhaustiveness, Answer, Question, Related, and deliberately not bundled, The fix, Why the `Protocol` is out of scope, Why this one error earns its own ticket

### Community 43 - "05. Third-party stubs for sklearn and scipy"
Cohesion: 0.29
Nodes (7): 05. Third-party stubs for sklearn and scipy, Notes, Question, Resolution, The three candidate answers, Three things ticket 08 must not rediscover the hard way, What to find out

### Community 44 - "complete_configuration"
Cohesion: 0.07
Nodes (37): main(), One cell of the calibration confirmation at 40% missing and above (imputation-…, check(), E201's check over the 12 confirmation variants (one configuration from…, main(), One cell of the deployable-checkpoint study (imputation-protocol/03, E43). uv…, main(), One cell of the confirmation on the 15 unused variants (imputation-protocol/04,… (+29 more)

### Community 45 - "interval"
Cohesion: 0.06
Nodes (65): interval(), curve(), _gate(), _holm_lines(), levels(), Per-file lines of a − b over the seeds and files, returning the pooled per-…, E140 (ticket 10): S − B at a tenth and a half of the labels, validation scarce,…, E141 (ticket 11): S25V − B25V on the 21 confirmatory variants, five seeds;… (+57 more)

### Community 46 - "Findings"
Cohesion: 0.13
Nodes (14): 08 - Experimental design of the launchers, Checked and cleared, F-08-10 - `experiment_imputation.ps1` takes its backups and writes the config outside the `try`, so a mid-setup failure leaves a clobbered file with no restore, F-08-1 - The committed `experiment_imputation.ps1` is a byte-for-byte copy of `experiment.ps1` and runs classification, not imputation, F-08-2 - `imputation_studies.ps1` hardcodes `--search_space reduced`, so the experiment cannot test the decision it exists to test, F-08-3 - The studies never cross-validate: hyperparameters are chosen on one fixed validation split whose rows then make up 8.5-13% of every CV test fold they are evaluated on, F-08-4 - The twelve comparison runs cannot support a generalisation claim: one seed, one missingness draw, unpaired t-intervals over five correlated folds, six of them read at once, F-08-5 - The search optimises the masked proxy; the comparison is judged on the induced population, and the study's winner is not the best trial on it (+6 more)

### Community 48 - "02. Request, hyperparameters and command line"
Cohesion: 0.25
Nodes (7): 02. Request, hyperparameters and command line, Acceptance criteria, Comments, Constraints, Files, Goal, Seams under test

### Community 49 - "Reduce the imputation search to the knobs that move it, score it on the validation split, and promote its result explicitly"
Cohesion: 0.25
Nodes (8): Consequences, Considered options, Context, Decision, How to compare, Outcome (2026-09-12), Reduce the imputation search to the knobs that move it, score it on the validation split, and promote its result explicitly, Status

### Community 50 - "column_wise_report.py"
Cohesion: 0.27
Nodes (14): _best_baseline(), folds(), _folds(), integrity(), interval(), _path(), DataFrame, ndarray (+6 more)

### Community 51 - "03. Imputation metrics as pure functions"
Cohesion: 0.29
Nodes (6): 03. Imputation metrics as pure functions, Acceptance criteria, Comments, Constraints, Goal, Seams under test

### Community 52 - "wide_tabpfn_report.py"
Cohesion: 0.07
Nodes (59): Hosts, Recompute, bind(), checks(), found(), gate(), here(), DataFrame (+51 more)

### Community 53 - "categorical_strata.py"
Cohesion: 0.10
Nodes (50): _at(), calibration(), _cells(), check(), class_rows(), determined(), _entropy(), _error() (+42 more)

### Community 54 - "06. The decode stage"
Cohesion: 0.29
Nodes (6): 06. The decode stage, Acceptance criteria, Comments, Constraints, Goal, Seams under test

### Community 55 - "07. Imputation artifacts"
Cohesion: 0.29
Nodes (6): 07. Imputation artifacts, Acceptance criteria, Comments, Constraints, Goal, Seams under test

### Community 56 - "08. Runner, MLflow identity, batch summary"
Cohesion: 0.29
Nodes (6): 08. Runner, MLflow identity, batch summary, Acceptance criteria, Comments, Constraints, Goal, Seams under test

### Community 57 - "09. Tag backfill"
Cohesion: 0.29
Nodes (6): 09. Tag backfill, Acceptance criteria, Comments, Constraints, Goal, Seams under test

### Community 58 - "10. Optuna for the imputation task"
Cohesion: 0.29
Nodes (6): 10. Optuna for the imputation task, Acceptance criteria, Comments, Constraints, Goal, Seams under test

### Community 59 - "gap_reliance.py"
Cohesion: 0.23
Nodes (12): _above(), _fills(), Any, DataFrame, device, ndarray, Path, E81: does a decoder that can tell a real gap from its own masks read the gap… (+4 more)

### Community 60 - "Map: Imputation decoder task"
Cohesion: 0.33
Nodes (6): Decisions so far, Destination, Map: Imputation decoder task, Not yet specified, Notes, Out of scope

### Community 61 - "summarize_cross_validation"
Cohesion: 0.08
Nodes (60): Build the per-fold timing events from the two measured stage durations., Aggregate completed CV folds into comparable final and loss statistics.…, stage_timing_metrics(), summarize_cross_validation(), FoldResult, LoggedMetric, Return the ranking contract for a task name, rejecting unknown names., task_spec() (+52 more)

### Community 62 - "conformal_row_gaps.py"
Cohesion: 0.08
Nodes (40): Ledger, cells(), main(), DataFrame, ndarray, E154 (docs/tickets/mimic/08-conformal-natural-gaps.md): ADR 0030 decision 8's…, A fold's masked numerical cells with error and b, the row's natural gaps plus…, The bin (0 the fewest gaps) with the largest under-coverage of 0.90. (+32 more)

### Community 63 - "_View"
Cohesion: 0.17
Nodes (15): _attention(), _change(), _deletion(), _occlusion(), Any, DataFrame, device, ndarray (+7 more)

### Community 64 - "DatasetSpec"
Cohesion: 0.03
Nodes (169): main(), make(), Scoring-only: induced impute_score of the hgb recipe at a few booster settings,…, Read-only: induced impute_score of KNN baselines at k in {5,10,20,50} on each…, Read-only: model vs knn5/knn10 on twin / no-twin induced cells, from current-…, Loaded, RuntimeError, main() (+161 more)

### Community 65 - "10. Record the design: ADR and implementation plan"
Cohesion: 0.40
Nodes (4): 10. Record the design: ADR and implementation plan, Answer, Comments, Question

### Community 66 - "model"
Cohesion: 0.10
Nodes (33): cells(), contrast(), _decode_minimum(), integrity(), line(), Run, Pre-registered analysis of E50, the decode stage's levers against washing out…, G must reproduce the development runs of today's default on the same seeds (K… (+25 more)

### Community 67 - "backfill_decode_checkpoint_tag.py"
Cohesion: 0.14
Nodes (21): backfill(), BackfillReport, main(), _mirrors_by_source(), MlflowClient, Run, Every active mirror run, by the run it mirrors., Stamp the ``decode_checkpoint`` tag on imputation runs recorded before it… (+13 more)

### Community 68 - "summary.py"
Cohesion: 0.04
Nodes (75): ArtifactWriter, _partition(), Any, DataFrame, Path, StandardScaler, Filesystem artifacts emitted by a training runtime., Write prepared-dataset lineage for a parent training run. (+67 more)

### Community 69 - "backfill_decode_calibration_tag.py"
Cohesion: 0.14
Nodes (21): backfill(), BackfillReport, main(), _mirrors_by_source(), MlflowClient, Run, Every active mirror run, by the run it mirrors., Stamp the ``decode_calibration`` tag on imputation runs recorded before it… (+13 more)

### Community 70 - "h_estimator_report.py"
Cohesion: 0.11
Nodes (44): Result, band(), call(), column(), coverage(), design(), fit(), held_out() (+36 more)

### Community 71 - "StoreError"
Cohesion: 0.13
Nodes (46): compiled_init(), checked_backup(), deposed_tick(), follower_tick(), guard_roots(), init(), leader_tick(), live_store() (+38 more)

### Community 72 - "architecture_report.py"
Cohesion: 0.25
Nodes (13): _best_baseline(), folds(), integrity(), interval(), _path(), DataFrame, ndarray, Pre-registered analysis of the architecture screening (imputation-… (+5 more)

### Community 73 - "TRIDENT README"
Cohesion: 0.02
Nodes (93): TRIDENT Agent Guide (AGENTS.md), PyArrow <24 Pin Constraint, src/training Package, Background & full reference, Experimentation log, gorgona8: the store lives on the SSD, graphify, MLflow run analysis (+85 more)

### Community 74 - "backfill_encoder_final_norm_tag.py"
Cohesion: 0.15
Nodes (20): backfill(), BackfillReport, main(), _mirrors_by_source(), _pretraining_runs(), MlflowClient, Run, Every active mirror run, by the run it mirrors. (+12 more)

### Community 75 - "Counter"
Cohesion: 0.22
Nodes (10): Counter, folds(), interval(), _path(), DataFrame, ndarray, Pre-registered analysis of the confirmatory study on 21 variants (imputation-…, How many variants each primary comparison calls each way. (+2 more)

### Community 76 - "pretrain_gap_token_report.py"
Cohesion: 0.28
Nodes (13): _best_baseline(), folds(), integrity(), interval(), _path(), DataFrame, ndarray, Pre-registered analysis of the pre-training gap-token study (imputation-token-… (+5 more)

### Community 78 - "01. Search-space profiles"
Cohesion: 0.29
Nodes (6): 01. Search-space profiles, Acceptance criteria, Comments, Constraints, Goal, Seams under test

### Community 79 - "Findings"
Cohesion: 0.13
Nodes (14): 09 - Test adequacy for the imputation task, Checked and cleared, F-09-10 - Tests that restate the implementation and could go, F-09-1 - The `[NULL]`-path diagnostic scores a different set of cells than it claims, and the only test that guards it asserts a permutation-invariant count, F-09-2 - No test pins `realised_rate`, and the metric it would have pinned shows `EVAL_MASK_RATE` is nearly inert above 40% missingness, F-09-3 - Nothing asserts the decoder ever beats the naive baseline, so a decoder whose outputs are unrelated to the truth passes every test including the fixture, F-09-4 - The fixture's own justification for choosing `credit-g_20nan` is false, and the dataset it wrongly excluded is the one that would have caught a shipped crash, F-09-5 - The fixture pins six pooled averages and no structural invariant, so the cheapest and most decisive checks are absent (+6 more)

### Community 80 - "Verdicts"
Cohesion: 0.14
Nodes (13): 07 - Optuna search for imputation: verdicts, F-07-10 - The study's running-best file carries classification's promoted filename and holds only the sampled subset, F-07-1 - The validation objective is too coarse to separate the configurations it ranks, and two of the four promoted files were decided by trial order rather than by the objective, F-07-2 - The checkpoint is selected on exactly the cells the objective is then scored on, so `optuna/best_objective_value` is a best-of-`EPOCHS_DECODE` minimum, not a plain validation score, F-07-3 - Once a configuration is promoted there is no way to run the defaults arm of ADR 0005 decision 6's own comparison, F-07-4 - An imputation run with no promoted file of its own loads classification's tuned configuration wholesale, F-07-5 - fANOVA silently drops `HEAD_DIM`, so the importance ranking cannot see the model width, F-07-6 - The predefined validation rows the search selects on are scored again as test rows in the 5-fold comparison (+5 more)

### Community 81 - "02. The search objective on the validation split"
Cohesion: 0.29
Nodes (6): 02. The search objective on the validation split, Acceptance criteria, Comments, Constraints, Goal, Seams under test

### Community 82 - "04. The importance artifact"
Cohesion: 0.29
Nodes (6): 04. The importance artifact, Acceptance criteria, Comments, Constraints, Goal, Seams under test

### Community 83 - "05. The launcher and the six studies"
Cohesion: 0.33
Nodes (6): 05. The launcher and the six studies, Acceptance criteria, Comments, Constraints, Goal, What the script runs

### Community 84 - "06. The comparison and the documentation"
Cohesion: 0.29
Nodes (6): 06. The comparison and the documentation, Acceptance criteria, Comments, Constraints, Goal, What runs

### Community 85 - "Verdicts"
Cohesion: 0.14
Nodes (13): 08 - Experimental design of the launchers: verdicts, F-08-10 - Backups and the config write sit outside the `try`, so a mid-setup failure leaves a clobbered file with no restore, F-08-1 - The committed `experiment_imputation.ps1` is byte-identical to `experiment.ps1`; only an uncommitted edit makes it an imputation launcher, F-08-2 - `imputation_studies.ps1` hardcodes `--search_space reduced`, so the twelve comparison runs cannot test reduced-vs-full, F-08-3 - Optuna studies never cross-validate; the config is chosen on one fixed validation split whose rows then form 8.5-13% of every CV test fold, F-08-4 - Two overlapping unpaired single-arm t-intervals over five correlated folds, one seed, one missingness draw, six pairs read at once, F-08-5 - The search ranks on the masked proxy while the comparison headlines the induced population; the search winner is not the best trial on the headline, F-08-6 - The sweep writes `<dataset>.json`, which `--task imputation` reads only as a fallback, so on nan variants its config is silently shadowed while `[setup]` claims it was applied (+5 more)

### Community 86 - "Verdicts"
Cohesion: 0.14
Nodes (13): 09 - Test adequacy for the imputation task: verdicts, F-09-10 - Tests that restate the implementation and could go, F-09-1 - The `[NULL]`-path diagnostic builds its cell selection in frame order and it is read in embedder order, and the only guard asserts a count, F-09-2 - No test pins `realised_rate`, and the number it would pin shows `EVAL_MASK_RATE` is nearly inert at high missingness, F-09-3 - Nothing asserts the decoder ever beats the naive baseline, so a decoder wired to the wrong truth passes the whole suite, F-09-4 - The fixture's stated reason for choosing `credit-g_20nan` is false, and the variant it wrongly excluded is the one whose induced path crashes, F-09-5 - The fixture pins six pooled averages and no structural invariant, F-09-6 - `test_imputation_summary_carries_the_decode_stage_timing` fabricates a metric key no producer writes (+5 more)

### Community 88 - "MacodeImputer"
Cohesion: 0.08
Nodes (34): QuantileTransformer, main(), DataFrame, FoldScorer, E48's offline pass: MaCoDE on one variant's folds (imputation-protocol/07). uv…, _scorer(), fit_macode_imputers(), MacodeImputer (+26 more)

### Community 89 - "test_imputation_artifacts.py"
Cohesion: 0.12
Nodes (27): _identity_scaler(), DataFrame, StandardScaler, The files an imputation run leaves behind (ADR 0004, decision 8)., A row can have a dozen cells filled in, and one table that wide reads as noise.…, Fitted so a scaled value and its original unit are the same number. Keeps a…, Two rows' worth of scored cells, one of each kind and each population., Ticket 0004: `1.144e-09` reads as a real measurement when it means zero.… (+19 more)

### Community 90 - "MissForestImputer"
Cohesion: 0.08
Nodes (42): MissForestImputer, bool_, _ColumnModel, DataFrame, float64, intp, NDArray, The column's training mean, or its commonest category's index (ties to the… (+34 more)

### Community 92 - "sync_remote.py"
Cohesion: 0.07
Nodes (57): artifact_prefix(), _backup(), branch_tips(), _branches(), code_files(), _columns_holding(), copy_replica(), delete_pushed_files() (+49 more)

### Community 93 - "gap_token_replication_report.py"
Cohesion: 0.29
Nodes (11): _best_baseline(), folds(), interval(), _path(), DataFrame, ndarray, Pre-registered analysis of the gap-token replication on fresh seeds…, _read() (+3 more)

### Community 94 - "sliced_loss_h_report.py"
Cohesion: 0.09
Nodes (44): at_k(), cells(), checks(), finished_parent(), gate(), killed(), leader(), level() (+36 more)

### Community 95 - "impprobe_arms.py"
Cohesion: 0.06
Nodes (25): _ClipEnd, _Clipped, CondExpImputer, main(), make_factory(), MiceImputer, MiceSeqClipImputer, MiceSeqImputer (+17 more)

### Community 96 - "pretrain_probe.py"
Cohesion: 0.08
Nodes (55): Float, Population, _cells(), _frame_values(), DataFrame, ndarray, The scored-cell table the decode stage builds, without the model's guesses.…, _fold() (+47 more)

### Community 97 - "mimic_report.py"
Cohesion: 0.09
Nodes (31): by_row_gaps(), folds(), line(), main(), DataFrame, Floats, Path, T50's scored studies, read from their state directories (docs/tickets/mimic/03,… (+23 more)

### Community 98 - "test_sync_remote.py"
Cohesion: 0.17
Nodes (50): pull(), push(), Rewrite every artifact root under ``source_prefix`` to ``target_prefix``, in…, Send code, outputs and the store; the server's store becomes this checkout's., Fetch outputs and the store; this checkout's store becomes the server's. With…, SyncState, translate_store(), Workspace (+42 more)

### Community 99 - "off_mcar_contrast_h_report.py"
Cohesion: 0.10
Nodes (37): BaseException, finished(), The cell's run directories that reached the cross-validation summary; a run…, todo(), bind(), cell(), csv(), downstream() (+29 more)

### Community 100 - "03. Task-keyed lookup and explicit promotion"
Cohesion: 0.29
Nodes (6): 03. Task-keyed lookup and explicit promotion, Acceptance criteria, Comments, Constraints, Goal, Seams under test

### Community 101 - "Research: third-party stub strategy for sklearn and scipy"
Cohesion: 0.08
Nodes (24): 10. Out of scope, but found, 11. What could not be verified, 12. Sources, 1. Answer, 2.1 typeshed — no, for either library, 2.2 scipy — `scipy-stubs` is official and current, 2.3 sklearn — nothing credible exists, 2. Does a maintained stub package exist? (+16 more)

### Community 102 - "Keep missForest outside the baseline bar, and put a single-pass LightGBM in it"
Cohesion: 0.29
Nodes (7): Consequences, Considered options, Context, Decision, Keep missForest outside the baseline bar, and put a single-pass LightGBM in it, Outcome, Status

### Community 103 - "EmaTargetPretrainer"
Cohesion: 0.08
Nodes (18): dtype, EmaTargetPretrainer, Module, no_grad, Tensor, The normalised objective with an EMA teacher as the target (T13; data2vec,…, Stack per-column tensors feature-major, keeping the shape when there are none., sqrt(width) times the sliced 1-Wasserstein distance between the rows holding a… (+10 more)

### Community 104 - "06. The hyperparameter JSON schema and the three naming layers"
Cohesion: 0.25
Nodes (7): 06. The hyperparameter JSON schema and the three naming layers, Answer, For the execution ticket, Notes, Question, Scope, already fixed, What to decide

### Community 105 - "07. Enforcing the constants convention beyond what the checker catches"
Cohesion: 0.22
Nodes (8): 07. Enforcing the constants convention beyond what the checker catches, A prior worth stating, Answer, Metric keys: same treatment where it is free, no new machinery, Notes, Question, The measurement this answer depends on, What to decide

### Community 106 - "09. Record the design: ADR 0006 and the implementation plan"
Cohesion: 0.33
Nodes (5): 09. Record the design: ADR 0006 and the implementation plan, Acceptance, Notes, Question, The work

### Community 107 - "test_decode_sliced_loss.py"
Cohesion: 0.11
Nodes (37): slice, The rows ``sw_score`` compares, one vector each: the numbers as they are…, _sliced_rows(), _batch(), _fixed_fills(), _frame(), _pair(), _parts() (+29 more)

### Community 108 - "Map: Typing and naming standard for TRIDENT"
Cohesion: 0.33
Nodes (6): Decisions so far, Destination, Map: Typing and naming standard for TRIDENT, Not yet specified, Notes, Out of scope

### Community 109 - "Addendum — the Optuna results, 2026-09-15"
Cohesion: 0.20
Nodes (8): 1. What ran, 2. The search objective, measured properly, 3. The decisive evidence: tuning does not beat defaults, 4. Finding-by-finding ledger, 5. Carried forward and new, 6. What is still unmeasured, 7. Verification record, Addendum — the Optuna results, 2026-09-15

### Community 110 - "2. Confirmed defects"
Cohesion: 0.20
Nodes (10): 2. Confirmed defects, D-1 — `_select` hands the decoder a frame-ordered mask where a token-ordered one is required (**high**), D-2 — `experiment_imputation.ps1` at HEAD is byte-identical to `experiment.ps1` and runs classification (**medium**), D-3 — Two shipped variants crash inside the shipped configuration space before scoring an induced cell (**medium**), D-4 — Pre-training's re-rolled validation mask drives real `plateau` learning-rate decisions (**medium**), D-5 — The flat per-dataset metrics file is task-blind and last-writer-wins (**medium**), D-6 — `--score_null_path` writes every induced cell twice and mislabels it in the preview (**low**), D-7 — Extra evaluation rates collide silently on a rounded percent key (**low**) (+2 more)

### Community 111 - "Findings"
Cohesion: 0.14
Nodes (13): 11 - The documentation contract: CONTEXT.md, ARCHITECTURE.md and README against the code, Checked and cleared, F-11-1 - CONTEXT's "Search objective" promises an untouched test split; every trial scores it, logs it, and parks it one column from the objective, F-11-2 - ARCHITECTURE states a false universal about categorical vocabularies and the wrong head width; the code is right and the ADR is right, F-11-3 - The "Hyperparameter → code wiring reference" was updated for the schedule and not for the task, and three of its surviving rows are now wrong for imputation, F-11-4 - `--lr_scheduler cosine` is prescribed in two documents, enforced in none, and the only pinned decode artifact is frozen under the schedule the documents warn against, F-11-5 - CONTEXT defines the `full` search-space profile as sampling everything; it holds the evaluation rate and the schedule, by design, F-11-6 - The stage-timing contract is false for the imputation task: the window is training plus the entire scoring pass, and it moves with flags that change no training (+5 more)

### Community 114 - "Findings"
Cohesion: 0.15
Nodes (12): 04 - Ground truth and the evaluation protocol, Checked and cleared, F-04-1 - `--score_null_path` scores the wrong cells on any table whose CSV interleaves categorical and numerical columns, F-04-2 - the self-masked population's sampling design changes character across the ladder, and the ADR asserts it is comparable anyway, F-04-3 - a growing share of the headline induced population has no observed cell to condition on, bounding `impute_score` toward 1.0, F-04-4 - the row-alignment guard passes on the one sibling incompatibility present in the shipped corpus, F-04-5 - the README's `EVAL_MASK_RATE` explanation is wrong in direction and points at a metric with a different denominator, F-04-6 - the validation and test evaluation masks are the same draw, not two independent ones (+4 more)

### Community 115 - "Findings"
Cohesion: 0.15
Nodes (12): 06 - Artifacts, metric keys and MLflow identity, Checked and cleared, F-06-1 - The shared per-dataset metrics file is task-blind, and imputation runs have already destroyed five classification baselines in the working tree, F-06-2 - The denominator of the headline `impute_score` is never recorded anywhere, and the per-column artifact reports raw error with no baseline beside it, F-06-3 - `--score_null_path` writes every induced cell into the ledger twice, and the preview prints the column twice in one block with a wrong cell count, F-06-4 - The repo's own MLflow filtering rule was edited by this branch and still omits `tags.task`, on the only two metric families both tasks share, F-06-5 - An imputation fold logs no step-less test loss, so the decoder's own objective is never scored on held-out data, F-06-6 - The imputation fold metric key set is data-dependent, and a fold that disagrees aborts the whole CV run after every fold has trained (+4 more)

### Community 116 - "Verdicts"
Cohesion: 0.15
Nodes (12): 11 - The documentation contract: CONTEXT.md, ARCHITECTURE.md and README against the code: verdicts, F-11-1 - CONTEXT's "Search objective" promises the test split "stays untouched"; every trial scores it and logs it, F-11-2 - ARCHITECTURE asserts every categorical vocabulary holds `"nan"` and the head is `Linear(d, V_col − 3)`; on `_00nan` variants it is `V_col − 2`, F-11-3 - The hyperparameter wiring table gained an `lr_scheduler` row, no decode rows, and three surviving rows are now task-inaccurate, F-11-4 - `--lr_scheduler cosine` is prescribed in two documents, defaulted in none, and the imputation fixture is pinned under `cosine_legacy`, F-11-5 - CONTEXT defines `full` as sampling every hyperparameter the task uses; it permanently holds three, F-11-6 - The stage-timing contract: the imputation window wraps the entire scoring pass and moves with flags that change no training, F-11-7 - "On the test fold only" in two documents, while a trial scores a validation population and `--score_null_path` adds a fourth (+4 more)

### Community 117 - "Verdicts"
Cohesion: 0.17
Nodes (11): 06 - Imputation artifacts, metric keys and MLflow identity: verdicts, F-06-1 - The root `metrics/<dataset>_metrics.csv` is keyed by dataset alone, so an imputation run overwrites a classification run's fold table with a different column set, F-06-2 - The naive denominator of `impute_score` is never persisted, and the per-column artifact reports raw error with no baseline beside it, F-06-3 - With `--score_null_path` the same cell is in the ledger under two populations, and the preview prints it twice in one block with a row-count header, F-06-4 - `CLAUDE.md`'s comparison rule was edited on this branch and still omits `tags.task`, on the only metric families both tasks share, F-06-5 - No step-less `test/loss` on an imputation fold, so the decoder's objective is allegedly never scored on held-out data, F-06-6 - The imputation fold metric key set is data-dependent, so a disagreeing fold aborts the CV run after every fold has trained, F-06-7 - Extra evaluation rates are keyed by a rounded integer percent, so nearby rates collide silently and a sub-0.5% rate becomes `rate_0` (+3 more)

### Community 118 - "Findings"
Cohesion: 0.18
Nodes (10): 03 - Imputation metrics and the composite score, Checked and cleared, F-03-1 - The masked `impute_score` is not comparable across the missingness ladder: the exam's realised mask rate is non-monotone, 0.209 → 0.155 → 0.250, F-03-2 - "1.0 is baseline parity" is false for the composite: a model that has collapsed to mode imputation on every categorical column scores 0.75, F-03-3 - The Optuna search objective is scored on the exact cells that selected the checkpoint, F-03-4 - The baseline normalisation is a per-fold scalar rescale, not a per-column normalisation: it removes no column heterogeneity and adds sampling noise to the CI, F-03-5 - `_ratio`'s zero guard protects the pooled error, not the constant column ADR 0004 says it protects, and inverts the ranking when it does fire, F-03-6 - The per-column artifact carries errors without their baselines, so the one artifact meant to localise a bad fold cannot (+2 more)

### Community 119 - "Verdicts"
Cohesion: 0.18
Nodes (10): 04 - Ground truth and the evaluation protocol: verdicts, F-04-1 - `--score_null_path` marks the selection tensor in CSV column order while the model's mask is in categorical-then-numerical order, so the diagnostic scores transposed cells, F-04-2 - the self-masked population's realised rate is non-monotone and floor-dominated across the ladder, contradicting the ADR's comparability claim, F-04-3 - a growing share of the induced population sits in rows with no observed cell, bounding those cells' contribution at baseline parity, F-04-4 - `_assert_row_aligned` checks only value equality through an object-dtype comparison, and certifies the corpus's one sibling incompatibility, F-04-5 - the README's `EVAL_MASK_RATE` paragraph omits the per-row floor and quotes a figure against a different denominator than the metric it names, F-04-6 - validation and test evaluation masks are drawn from one stream reseeded identically, so the two questions are not independent, F-04-7 - `rmse_num_z` / `mae_num_z` are in units of a sigma fit over all rows including the test fold, re-estimated at each rung (+2 more)

### Community 120 - "Findings"
Cohesion: 0.18
Nodes (10): 10 - Configuration plumbing and classification bit-identity, Checked and cleared, F-10-1 - The flat metrics aggregate is not task-keyed, so the two tasks overwrite each other's record for the same dataset variant, F-10-2 - The JSON/override loader's epoch fallbacks moved from 40 to 300/150, changing classification training length for any partial configuration, F-10-3 - The imputation launcher configures the decode stage through classification's keys, edits classification's config file, and tells the operator to compare a metric imputation never emits, F-10-4 - `config_source` over-claims: an imputation run reports a file that supplied none of its decode parameters, and silently inherits that file's schedule, F-10-5 - `EVAL_MASK_RATES_EXTRA` is in no run record and is silently dropped by promotion, contradicting the documented "a promoted file is complete", F-10-6 - The agent-facing MLflow comparison rule was updated for the schedule but not for the task (+2 more)

### Community 121 - "Findings"
Cohesion: 0.18
Nodes (10): 12 - Reproducibility and provenance of an imputation run end to end, Checked and cleared, F-12-1 - The `_XXnan` missingness draw, which *is* the induced benchmark, is recorded nowhere and no check in the pipeline can detect its substitution, F-12-2 - Training corruption is drawn from one global numpy stream whose position at fold *k* is a function of every earlier fold's draws, so ADR 0005 decision 6's "the configuration is the only difference" is false from fold 2 and no single fold is reproducible on its own, F-12-3 - `config_source` is a mutable path into an untracked directory; the commit the run records does not contain the file, and re-running that commit silently trains the defaults instead, F-12-4 - The branch-new environment record names torch and CUDA only, omitting exactly the libraries whose behaviour the imputation path depends on, F-12-5 - A run's on-disk artifact tree and its MLflow run are joined only by a timestamp drawn twice, and both successful imputation parents in the store are off by one second, Findings (+2 more)

### Community 122 - "Findings"
Cohesion: 0.20
Nodes (9): 01 - The decode stage, Checked and cleared, F-01-1 - The masked population's realised mask rate is neither the configured rate nor comparable across the missingness ladder, and the code's stated explanation of the gap has the sign backwards, F-01-2 - The masked and induced populations are drawn from systematically different rows and shown different context, yet are reported side by side as the same measurement at different difficulties, F-01-3 - The validation and test masks are drawn from one RNG stream, so the checkpoint is selected under the same masked-column configurations the test score is measured under, F-01-4 - The checkpoint criterion and the fold-ranking metric weight the two column kinds differently, so the epoch chosen is not the epoch that best serves the reported score, F-01-5 - The extra-rate diagnostic ladder collapses at the low end and silently overwrites itself when two rates round to the same percent, Findings (+1 more)

### Community 123 - "Findings"
Cohesion: 0.20
Nodes (9): 02 - The decoder model and its heads, Checked and cleared, F-02-1 - Checkpoint selection runs on a λ-weighted composite, so `LAMBDA_NUM` decides which epoch is kept as well as how the gradient is mixed, F-02-2 - The per-kind loss terms are computed and detached specifically for reporting, and both callers throw them away, F-02-3 - Per-cell pooling inside the categorical term: a column that cannot be got wrong still takes its share of the denominator, F-02-4 - A categorical column with no real categories builds a zero-width head and kills `predict` after the whole stage has run, F-02-5 - Nothing in the suite asserts that decode gradients reach the embedder and the transformer, Findings (+1 more)

### Community 124 - "Verdicts"
Cohesion: 0.20
Nodes (9): 03 - Imputation metrics and the composite score: verdicts, F-03-1 - The masked exam is a different exam at each rung of the ladder, so the ADR's cross-ladder comparability claim is unsupported, F-03-2 - "1.0 is baseline parity" allegedly false for the composite, F-03-3 - The Optuna trial score is read off the same cells that selected the checkpoint, F-03-4 - The baseline normalisation is a per-fold scalar rescale that allegedly injects noise into the promotion CI, F-03-5 - `_ratio`'s zero guard allegedly inverts the ranking and guards the wrong thing, F-03-6 - The per-column artifact carries errors without their baselines, Verdicts (+1 more)

### Community 125 - "Verdicts"
Cohesion: 0.20
Nodes (9): 10 - Configuration plumbing and classification bit-identity: verdicts, F-10-1 - The flat `metrics/<dataset>_metrics.csv` carries no task key, so the two tasks silently overwrite each other's record for one dataset variant, F-10-2 - `from_mapping`'s epoch fallbacks moved 40/40 → 300/150, changing classification training length for partial configs, F-10-3 - `experiment_imputation.ps1` drives the decode stage through classification's keys, writes the shared classification file, and closes with an f1_macro query, F-10-4 - An imputation run falling back to the shared file logs a `config_source` naming a file that supplied none of its decode parameters, and silently takes its `LR_SCHEDULER`, F-10-5 - `EVAL_MASK_RATES_EXTRA` is in no run record and is deleted by `--promote_best`, against README's "a promoted file is complete", F-10-6 - `CLAUDE.md`'s comparison rule gained `tags.lr_scheduler` but not `tags.task`, Verdicts (+1 more)

### Community 126 - "Findings"
Cohesion: 0.20
Nodes (9): 13 - What the shared pre-training stage contributes to imputation, Checked and cleared, F-13-1 - 300 epochs of pre-training end 4.2x worse than a 20-vector constant lookup on pre-training's own objective; the 98.5% loss drop is the encoder's output norm shrinking, not learning, F-13-2 - A paired ablation cannot detect any benefit from 298 of the 300 pre-training epochs: the arms sit inside fold-to-fold noise with the sign flipping between seeds, and nothing in the branch has ever run this comparison, F-13-3 - Nothing in the branch logs, tests or asserts any scale-free property of the pretrained representation, so "pre-training worked" is unfalsifiable from a run's record, F-13-4 - The reduced profile spends two thirds of every trial's epoch budget on a held stage whose contribution is unmeasured, and its one cross-stage knob makes the two stages' corruption inseparable, F-13-5 - Pre-training's re-rolled validation mask drives real `plateau` learning-rate decisions: measured 11 halvings to 1.66e-07 on spambase, from a signal with a 9% noise floor, Findings (+1 more)

### Community 127 - "Verdicts"
Cohesion: 0.22
Nodes (8): 01 - The decode stage: verdicts, F-01-1 - The realised eval-mask rate is neither the configured rate nor comparable across the ladder, and `decoding.py:152-153` names a mechanism that is already netted out, F-01-2 - The masked and induced populations are drawn from systematically different rows and shown different context, yet reported as a pair, F-01-3 - Validation and test masks come from one RNG stream, so the checkpoint is selected under the configurations the test score is measured under, F-01-4 - The checkpoint criterion and the fold-ranking metric weight the two column kinds differently, F-01-5 - The `rate_*` family collides when two configured rates round to the same percent and overwrites silently; the low end of the ladder is degenerate, Verdicts, What this critique missed

### Community 128 - "Verdicts"
Cohesion: 0.22
Nodes (8): 02 - The decoder model and its heads: verdicts, F-02-1 - The checkpoint is chosen by minimising the same λ-weighted composite the decoder trains on, so `LAMBDA_NUM` also decides which epoch survives, and that criterion is only loosely aligned with the `impute_score` that ranks the fold, F-02-2 - The per-kind loss terms are built and detached for reporting and every caller discards them, so no run can decompose the decode loss curve, F-02-3 - The categorical term pools per cell across columns, so a column that cannot be got wrong contributes zero loss while still inflating the denominator, F-02-4 - An all-missing categorical column builds `nn.Linear(d, 0)` and crashes `predict` after the whole decode stage has run; `local_of` maps excluded ids to `-1` with no `ignore_index` guard, F-02-5 - No test asserts that decode-stage gradients reach the embedder and transformer, so the ADR's "the encoder is fine-tuned, not frozen" is unguarded, Verdicts, What this critique missed

### Community 129 - "Findings"
Cohesion: 0.22
Nodes (8): 05 - The embedder, [MASK] and [NULL] semantics, Checked and cleared, F-05-1 - `_select` hands the decoder a frame-ordered mask where a token-ordered one is required, so the `[NULL]`-path diagnostic scores cells that were never hidden, F-05-2 - `encode` has a third representation of a missing cell - literal `NaN` and the `'nan'` category - and pre-training feeds exactly that to its clean targets, F-05-3 - the induced population is scored on a row shape the decoder never trained on: every gap becomes `[MASK]` and no `[NULL]` survives, F-05-4 - `rmse_num_z`'s unit is fit on the whole table, evaluation rows included, Findings, Open questions

### Community 130 - "Verdicts"
Cohesion: 0.22
Nodes (8): 12 - Reproducibility and provenance of an imputation run end to end: verdicts, F-12-1 - The induced-missing benchmark rests on an unrecorded, ungoverned missingness draw that nothing can detect the substitution of, F-12-2 - One global numpy stream means folds >= 2 enter at an offset set by earlier folds, so decision 6's "the configuration is the only difference" is not what it sounds like, F-12-3 - `config_source` is a mutable path into an untracked directory, and the fallback is silent, F-12-4 - The environment record omits the scikit-learn version, F-12-5 - The results directory and the MLflow run are joined only by a timestamp drawn twice, and both finished parents are off by a second, Verdicts, What this critique missed

### Community 131 - "Verdicts"
Cohesion: 0.22
Nodes (8): 13 - What the shared pre-training stage contributes to imputation: verdicts, F-13-1 - Pre-training's own loss falls 97-99% while the encoder ends worse than a constant-per-column lookup, and carries no per-cell information about the hidden value, F-13-2 - The "shared and protected" `EPOCHS_PRE = 300` has no measurement behind it anywhere in the branch, and the critic's first ablation cannot detect a benefit, F-13-3 - The stage logs three scalars and nothing scale-free, and no unit test ever executes it, F-13-4 - The reduced profile holds two thirds of each trial's epoch budget on a stage the search cannot touch, and no sampled dimension moves pre-training alone, F-13-5 - Pre-training's re-rolled validation mask drives real `plateau` learning-rate decisions, Verdicts, What this critique missed

### Community 132 - "Verdicts"
Cohesion: 0.25
Nodes (7): 05 - The embedder, [MASK] and [NULL] semantics: verdicts, F-05-1 - `_score_induced_missing` overrides `masked_positions` with a DataFrame-ordered `isna()` matrix, while every reader of that field indexes it categorical-then-numerical, so the `[NULL]` diagnostic scores the wrong cells, F-05-2 - `encode` on a frame that never went through `preprocess_table` represents a missing cell as raw `NaN` (numerical) or the `'nan'` category, and pre-training's clean targets are built that way, F-05-3 - the induced population is scored on rows where every gap has become `[MASK]` and no `[NULL]` survives, a missingness pattern the decoder essentially never trained on, F-05-4 - the `StandardScaler` that defines `rmse_num_z`'s unit is fitted on the whole table, including the rows the metric scores, Verdicts, What this critique missed

### Community 133 - "backfill_decode_gap_token_tag.py"
Cohesion: 0.16
Nodes (17): backfill(), BackfillReport, main(), MlflowClient, Run, Stamp the ``decode_gap_token`` tag on imputation runs recorded before it…, Active parent and trial runs in the experiment families, never in the mirrors., _training_runs() (+9 more)

### Community 134 - "Fidelity audit of `CONSOLIDATED.md`"
Cohesion: 0.29
Nodes (6): Fidelity audit of `CONSOLIDATED.md`, Judged faithful, recorded rather than changed, Per-source confirmation, What this audit did not check, What was checked, and how, What was found and changed

### Community 135 - "test_backfill_baseline_imputers.py"
Cohesion: 0.11
Nodes (21): client(), _folds(), _gap_rows(), fixture, MlflowClient, Backfilling the baseline imputers of ADR 0007 onto runs recorded before the…, A run recorded before ``baseline/best`` existed gets it from its own logged…, Two folds as ``raw_fold_metrics.csv`` holds them for a run of 2026-09-24: the… (+13 more)

### Community 136 - "§8 — Experiments run 2026-09-17"
Cohesion: 0.13
Nodes (15): 8.10 The one separation in twelve, replicated: it does not hold, 8.11 The committed `credit-g_20nan` promoted file loses to the defaults; `credit-g_40nan` leans the same way, 8.12 The sign of tuned-versus-defaults follows the winner's rank, 8.13 Verification record for §8, 8.14 The control: what the best trial is worth once it is scored the way the comparison is, 8.1 The typing refactor preserved imputation behaviour exactly, 8.2 The noise floor N-1 asked for, 8.3 Mis-selection on the study's own split — and, in §8.14, how little of it survives five-fold (+7 more)

### Community 137 - "TRIDENT Experiment Tracking Context (CONTEXT.md)"
Cohesion: 0.08
Nodes (40): Task 3 Report: Runtime Adapters and Regression Baseline, train.main(args, return_metrics=False) Compatibility Facade, vehicle_00nan Regression Fixture, TRIDENT Experiment Tracking Context (CONTEXT.md), Component-Ablation Benchmark, CV Summary, Dataset Provenance, Diagnostic Fold Run (+32 more)

### Community 138 - "Consolidated report — the imputation work on `feat/imputation-task`"
Cohesion: 0.29
Nodes (7): 1. Verdict, 5. Checked and cleared, 6. Coverage map, Consolidated report — the imputation work on `feat/imputation-task`, Refuted, and severity-none, Source files the branch touched that **no dimension opened**, Suspected and disproved — do not spend time here

### Community 139 - "4. What the experiments can and cannot support"
Cohesion: 0.33
Nodes (6): 4. What the experiments can and cannot support, Cross-ladder reads (`_20nan` → `_80nan`), `experiment_imputation.ps1` — do not run it as it stands, `imputation_studies.ps1 -Compare` — the twelve comparison runs (none has been run), `imputation_studies.ps1` — the study branch (five studies run, one in flight, one not started), Two crashes to expect

### Community 140 - "Appendix: every reader's summary lines (`results_digest.py`, unedited)"
Cohesion: 0.05
Nodes (44): Appendix: every reader's summary lines (`results_digest.py`, unedited), E118: classification, the paper's pre-training gain under the upstream defaults (classification-step-zero/15), E119: ADR 0037's encoder under MAR and MNAR (imputation-protocol/49), E120: classification, TRIDENT against MLP under MNAR on fresh seeds (classification-step-zero/16), E121: ADR 0018's encoder under MAR and MNAR at 20nan (imputation-protocol/50), E136: classification, S/T/B at a tenth and a quarter of the labels (c1-split/08), E137: TabPFN v2 under informative missingness (c15-mnar-prediction/08), E138: the quarter-label channel on fresh seeds, validation scarce (c1-split/09) (+36 more)

### Community 141 - "Add an imputation task with a value decoder, keep classification the default, and tag it in MLflow"
Cohesion: 0.04
Nodes (42): Add an imputation task with a value decoder, keep classification the default, and tag it in MLflow, Consequences, Considered options, Context, Decision, How to compare, Status, Consequences (+34 more)

### Community 142 - "sliced_fresh_read.py"
Cohesion: 0.11
Nodes (34): _call(), jobs(), manipulation(), _own_forest(), predictions(), DataFrame, float64, NDArray (+26 more)

### Community 143 - "Entries"
Cohesion: 0.01
Nodes (233): E01 · `[MASK]` vs `[NULL]` token path for induced cells (2026-09-10; re-checked 2026-09-11), E02 · Reduced Optuna search: six studies under cosine (2026-09-11), E03 · Promoted configuration vs defaults, cosine, seed 42 (2026-09-11 – 2026-09-12), E04 · Does the pre-training loss drop mean learning? (critique probe, 2026-09-11), E05 · Pre-training epochs 300 vs 2 (critique ablation, 2026-09-11), E06 · Decode checkpoint criterion vs ranking metric (critique probe, 2026-09-11), E07 · Plateau halvings driven by pre-training's re-rolled validation mask (critique read, 2026-09-11), E08 · Resolution and fidelity of the masked search objective (critique reads, 2026-09-11) (+225 more)

### Community 144 - "RsyncTransport"
Cohesion: 0.37
Nodes (3): CompletedProcess, rsync and ssh; through WSL on Windows, where their keys and known_hosts live., RsyncTransport

### Community 145 - "build_fold_result"
Cohesion: 0.11
Nodes (23): build_fold_result(), labelled_rows(), macro_average_precision(), ndarray, PR AUC: one-vs-rest average precision of each class present in ``labels``,…, Build the legacy per-fold classification metric set; with ``probabilities``…, E136: the sorted positions of the training rows whose labels fine-tuning sees.…, compute_cv_summary() (+15 more)

### Community 146 - "DirectoryServer"
Cohesion: 0.19
Nodes (5): _copy(), _copy_tree(), DirectoryServer, _make_writable_and_retry(), The server as a directory on this machine: copies stand in for rsync and the…

### Community 147 - "batched_heads_report.py"
Cohesion: 0.27
Nodes (7): folds(), interval(), _path(), DataFrame, ndarray, Pre-registered analysis of the batched-heads check (imputation-pretraining/06),…, report()

### Community 148 - "Transport"
Cohesion: 0.22
Nodes (3): Protocol, How files and commands reach the server. Paths are relative to each side's root., Transport

### Community 149 - "gap_token_report.py"
Cohesion: 0.29
Nodes (10): _best_baseline(), folds(), interval(), _path(), DataFrame, ndarray, Pre-registered analysis of the gaps-as-mask training study (imputation-token-…, report() (+2 more)

### Community 150 - "NDArray"
Cohesion: 0.12
Nodes (15): _Labels, _NumericalFill, _pairwise_covariance(), _Predicts, bool_, DataFrame, float64, LogisticRegression (+7 more)

### Community 151 - "pretrain_decode_budget_report.py"
Cohesion: 0.25
Nodes (8): folds(), interval(), _path(), DataFrame, ndarray, Pre-registered analysis of the decode-budget study, read from the store read-…, report(), source_of()

### Community 152 - "test_baseline_cache.py"
Cohesion: 0.20
Nodes (23): _cells(), _direct(), _edited(), _frame(), _hits(), DataFrame, parametrize, Path (+15 more)

### Community 153 - "selection_report.py"
Cohesion: 0.27
Nodes (14): _best_baseline(), folds(), integrity(), interval(), _path(), DataFrame, ndarray, Pre-registered analysis of the checkpoint and calibration study (imputation-… (+6 more)

### Community 154 - "2026-10-23-classification-step-zero.md"
Cohesion: 0.05
Nodes (33): ADR 0029: Classification search ranked on validation macro-F1, Consequences, Context, Decision, Open for the user, ADR 0032: TabPFN v2 as a separate strong tier for classification, Consequences, Context (+25 more)

### Community 155 - "ADR 0037: The bigger encoder on pendigits and letter at 40 and 60nan"
Cohesion: 0.33
Nodes (6): ADR 0037: The bigger encoder on pendigits and letter at 40 and 60nan, Consequences, Context, Decision, Verification (2026-11-03 10:43 GMT-3), Verification of decision 3 (2026-11-03 20:46 GMT-3)

### Community 156 - "_FillView"
Cohesion: 0.13
Nodes (12): _FillView, _mlp(), _Model, _normal_log(), bool_, DataFrame, NDArray, no_grad (+4 more)

### Community 157 - "Overnight on gorgona8, 2026-09-29/30"
Cohesion: 0.18
Nodes (11): 1. Pre-training ablation (E24), 2. What changed in the code, 3. Pre-training objectives (E25), 4. Normalised pre-training with a long decode stage (E26), 5. Where the CPU time goes, 6. Decisions for you, 7. State, Afternoon follow-up (2026-09-30) (+3 more)

### Community 158 - "8. The configuration for ticket 08"
Cohesion: 0.40
Nodes (5): 8.1 `pyproject.toml`, 8.2 Where the stubs live, 8.3 Resolver impact — verified against copies of the real `pyproject.toml` + `uv.lock`, 8.4 Honest cost to ticket 08, 8. The configuration for ticket 08

### Community 159 - "deployable_hybrid.py"
Cohesion: 0.04
Nodes (91): apply(), choose(), DataFrame, ndarray, Path, Cross-fit the weights fold by fold and write the scores, the weights and the…, Descriptive: the share of TabPFN's weight per variant and kind, and how often a…, The model's weight per column, from the other folds' cells (columns model,… (+83 more)

### Community 160 - "test_embedder.py"
Cohesion: 0.31
Nodes (8): _embedder(), _mixed_frame(), DataFrame, Behaviour of the shared TabularEmbedder, used by both tasks., ``None`` and ``NaN`` are the same absence, so they share one vocabulary entry.…, T06. ``EMBEDDING_LOOKUP batched`` reads the categorical tables in one gather.…, test_a_missing_category_is_one_category_however_it_was_written(), test_the_batched_lookup_gives_the_per_column_values_and_gradients_to_rounding()

### Community 161 - "_MetricClock"
Cohesion: 0.40
Nodes (3): _MetricClock, Hand out metric timestamps that only ever increase within this process. A flush…, Claim ``count`` consecutive milliseconds; return the first.

### Community 162 - "01. Research: how do imputation papers score mixed-type tabular imputation?"
Cohesion: 0.40
Nodes (4): 01. Research: how do imputation papers score mixed-type tabular imputation?, Answer, Comments, Question

### Community 163 - "backfill_search_objective_tag.py"
Cohesion: 0.20
Nodes (13): backfill(), BackfillReport, default_objective(), main(), _optuna_runs(), MlflowClient, Run, Stamp the ``search_objective`` tag on Optuna runs recorded before ADR 0008.… (+5 more)

### Community 164 - "What does pre-training contribute to imputation? (pre-registered 2026-09-29)"
Cohesion: 0.22
Nodes (9): Amendment 2026-09-29 (21:24 GMT-3): the remaining cells run on another machine, Amendment 2026-09-29 (23:08 GMT-3): the last eight cells write to the SSD store, Arms (fixed before launch), Known limits, stated in advance, Measures, Outcome (2026-09-30, 01:10 GMT-3), Question, What does pre-training contribute to imputation? (pre-registered 2026-09-29) (+1 more)

### Community 165 - "decode_patience_batch_report.py"
Cohesion: 0.27
Nodes (7): folds(), interval(), _path(), DataFrame, ndarray, Pre-registered analysis of the early-stopping (04) and larger-batch (05)…, report()

### Community 166 - "test_leadership.py"
Cohesion: 0.17
Nodes (29): load_role(), client_for(), events(), FakeServices, follow(), LocalPeer, pair(), Any (+21 more)

### Community 167 - "Mirror every run into one derived MLflow experiment per task"
Cohesion: 0.25
Nodes (8): Consequences, Considered options, Context, Decision, How to compare, Mirror every run into one derived MLflow experiment per task, Outcome (2026-09-17), Status

### Community 168 - "sliced_loss_h_run.py"
Cohesion: 0.11
Nodes (33): fabricate(), Path, Both arms' cells, the recorded K and L runs and E174's H configurations, with…, arguments(), block_of(), cell_dir(), check_configuration(), control_run() (+25 more)

### Community 169 - "pretrain_objective_report.py"
Cohesion: 0.22
Nodes (11): folds(), interval(), _path(), DataFrame, ndarray, queue(), Pre-registered analysis of the pre-training objective study, read from the…, The pre-registered order of each of the two concurrent queues. (+3 more)

### Community 171 - "Apply the decoder's per-column heads in batched operations by default"
Cohesion: 0.29
Nodes (5): Apply the decoder's per-column heads in batched operations by default, Consequences, Context, Decision, Status

### Community 173 - "stage4_gbdt.py"
Cohesion: 0.09
Nodes (40): HistGradientBoostingClassifier, _balanced(), _codes(), _impute(), _interval(), _learn(), _out(), Any (+32 more)

### Community 175 - "main"
Cohesion: 0.06
Nodes (53): main(), One cell of the architecture screening (imputation-architecture/01, task T03).…, configuration(), main(), One cell of the batched-heads check (imputation-pretraining/06). uv run…, main(), One cell of the column-wise scoring study (imputation-token-shape/01, task T02…, T06 feasibility: a short real run, eager against ``torch.compile``, timed… (+45 more)

### Community 176 - "The deployable hybrid on `mimic-wide`: safe and still a gain where TabPFN alone is weak? (E178, T57; pre-registered 2026-11-13 08:28 GMT-3)"
Cohesion: 0.29
Nodes (7): Amendment (2026-11-13 11:33 GMT-3): medusa1's GPU 0 fell off the bus, the rest runs on GPU 1, Amendment (2026-11-13 19:09 GMT-3): GPU 1 was not usable either; the study is paused, nothing read, Amendment (2026-11-13 20:17 GMT-3): the rest runs on gorgona8, on the user's call; a departure from ADR 0035, Design, Measures and rule (fixed now), Outcome (2026-11-14 14:32 GMT-3; read once 2026-11-14 14:30 GMT-3, on gorgona8 at 48b6cbe, all 9 runs and their cells in), The deployable hybrid on `mimic-wide`: safe and still a gain where TabPFN alone is weak? (E178, T57; pre-registered 2026-11-13 08:28 GMT-3)

### Community 177 - "mirror_run_tree"
Cohesion: 0.07
Nodes (49): backfill(), BackfillReport, main(), _mirrors_by_source(), MlflowClient, Run, Every active mirror run, by the run it mirrors., Stamp the ``decode_freeze_epochs`` and ``decode_encoder_lr_scale`` tags on… (+41 more)

### Community 178 - "new_tables_k_seeds_h_report.py"
Cohesion: 0.12
Nodes (32): NamedTuple, bind(), block(), checks(), every_unit(), found(), frames_of(), gate() (+24 more)

### Community 179 - "joint_draws.py"
Cohesion: 0.05
Nodes (59): MiceImputer, between(), cells(), check(), correlation(), joint_residual_draws(), measures(), model_draws() (+51 more)

### Community 180 - "mnar_family.py"
Cohesion: 0.11
Nodes (32): dial(), hide(), labels(), main(), mcar(), noise(), outcome(), probit() (+24 more)

### Community 181 - "runtime_environment_tags"
Cohesion: 0.36
Nodes (6): device, Hardware and library descriptors recorded as MLflow tags., Describe where a run trains so its timings are comparable across machines.…, runtime_environment_tags(), test_cpu_environment_tags_keep_every_key(), test_cuda_environment_tags_record_the_gpu()

### Community 182 - "h_sentinel_report.py"
Cohesion: 0.12
Nodes (32): cells(), checks(), committed_ticket(), expected_units(), fold_table(), _freeze_selftest(), frozen(), gate() (+24 more)

### Community 183 - "TabPFNImputer"
Cohesion: 0.11
Nodes (26): Factory, _Column, Any, bool_, DataFrame, float64, int64, NDArray (+18 more)

### Community 184 - "_DisabledMlflow"
Cohesion: 0.18
Nodes (4): _DisabledMlflow, info, Drop-in no-op used when an Optuna invocation disables tracking., _Run

### Community 185 - "test_training_pretraining.py"
Cohesion: 0.16
Nodes (21): BufferedFoldTracker, Collect one fold's MLflow events until its diagnostic role is known., _fold(), _hyperparameters(), _learnable_dataset(), _mapping(), The pre-training stage and the objectives it can regress a masked cell onto…, A run asking for the normalised objective must not silently train the raw one. (+13 more)

### Community 187 - "Next up, in the recommended order"
Cohesion: 0.12
Nodes (16): Backlog, Done (2026-09-30), Later baselines and classification (plan 2026-10-17), Model selection, Next up, in the recommended order, Process, Specific follow-ups, Speed (+8 more)

### Community 188 - "wide_tabpfn_run.py"
Cohesion: 0.14
Nodes (31): ModuleType, cells_runner(), _commit(), _fabricated_root(), fold_path(), _Killed, lane_pairs(), main() (+23 more)

### Community 190 - "test_backfill_decode_patience_tag.py"
Cohesion: 0.36
Nodes (9): client(), fixture, MlflowClient, Stamping the decode patience on imputation runs recorded before it existed., Every imputation run before the flag trained every decode epoch. A parent and…, _seed_runs(), test_a_dry_run_writes_nothing_and_a_second_apply_finds_nothing(), test_every_imputation_run_gets_patience_zero_and_nothing_else_is_touched() (+1 more)

### Community 191 - "backfill_decoder_heads_tag.py"
Cohesion: 0.16
Nodes (17): backfill(), BackfillReport, main(), MlflowClient, Run, Stamp the ``decoder_heads`` tag on imputation runs recorded before it existed.…, Active parent and trial runs in the experiment families, never in the mirrors., _training_runs() (+9 more)

### Community 192 - "test_remasker.py"
Cohesion: 0.10
Nodes (25): ModuleList, _blocks(), _learning_rate(), _Model, _positions(), bool_, DataFrame, device (+17 more)

### Community 194 - "calibration-as-imputation-output.md"
Cohesion: 0.08
Nodes (24): Evidence, Proposal: the calibration as the imputation output at 40% missing and above, Sources, The idea, What adopting it takes, Design (fixed before launch), Does the calibration help at 40% missing and above? (pre-registered 2026-10-16), Known limits, stated in advance (+16 more)

### Community 195 - "propensity_weights"
Cohesion: 0.14
Nodes (22): _blocks(), propensity_weights(), DataFrame, ndarray, Where a training fold's own gaps fall, so the decode stage's masks can follow…, Each column's features for the other columns' models, in frame order., (rows, columns) weights in ``frame``'s column order; 1 where a column has no…, draw_dynamic_mask() (+14 more)

### Community 196 - "c15_run.py"
Cohesion: 0.11
Nodes (28): h2(), noninferiority(), Ticket 05's per-variant call on per-seed fold differences (A1 − A2 macro-F1,…, Ticket 05's rule: per-variant calls over P's fresh draws, then the pooled D_c,…, cell_dir(), done(), machine(), Path (+20 more)

### Community 197 - "tally"
Cohesion: 0.09
Nodes (40): contrast(), _defaults_kept(), main(), _masked_selection_bar(), missforest(), Cells, DataFrame, ndarray (+32 more)

### Community 198 - "09-scarce-confirmation.md"
Cohesion: 0.07
Nodes (23): ADR 0038: Label-scarce fine-tuning as a documented regime for classification, Consequences, Context, Decision, What this does not decide, Design (fixed before the first cell), Does pre-training open a channel when labels are scarce? S, T and B on a tenth and a quarter of the training labels (E136; pre-registered 2026-11-04), Outcome (2026-11-04, 23:24 GMT-3; medusa1 120 cells done 23:15 GMT-3, gorgona8 24 done 23:20 GMT-3, 0 failed) (+15 more)

### Community 199 - "TabularEmbedder"
Cohesion: 0.08
Nodes (41): Class that encapsulates the creation of embeddings for tabular data: -…, C15's A2: the feature columns with each filled cell back to NaN, the gap…, TabularEmbedder, NormalizedEmbeddingPretrainer, Reconstructs actual cell values from the encoder's output at each column. One…, Given a masked DataFrame, asks the Transformer to reconstruct, only at [MASK]…, What the sliced term needs, fixed for the run and never saved: ``sw_score``'s…, Parameters ---------- embedder : TabularEmbedder Responsible for generating… (+33 more)

### Community 202 - "Does the candidate configuration hold on all 21 imputation variants? (pre-registered 2026-10-01)"
Cohesion: 0.25
Nodes (7): Arms (fixed before launch), Does the candidate configuration hold on all 21 imputation variants? (pre-registered 2026-10-01), Known limits, stated in advance, Measures, Outcome (2026-10-01, 13:20 GMT-3), Running notes, Why

### Community 203 - "Rascunho: TRIDENT como imputador — fundamentação, metodologia, resultados e direções"
Cohesion: 0.07
Nodes (28): 0. Abertura `[entra]`, 10. Trabalho futuro e decisões `[entra]`, com opções neutras, 1.1 Motivação, 1.2 RQs e cobertura, 1.3 Posicionamento: os parentes e o que cada um faz `[entra]`, 1. A tese `[entra]`, 2.1 O que o fork mudou em relação ao TRIDENT do artigo `[entra]`, 2.2 Dados e variantes (+20 more)

### Community 204 - "_per_column"
Cohesion: 0.40
Nodes (5): _per_column(), bool_, DataFrame, NDArray, Series

### Community 205 - "new_tables_hybrid.py"
Cohesion: 0.12
Nodes (29): E211 (docs/tickets/imputation-protocol/98-categorical-hybrid.md): do E201's…, The study's rule on the 12 confirmation variants (the agent's, written before…, reading(), selftest(), summary(), calls(), cells(), _count() (+21 more)

### Community 208 - "large_batch.py"
Cohesion: 0.08
Nodes (28): cell_dir(), folds(), DataFrame, Path, E101: pendigits at batch 1024 with the learning rates x4, and a longer decode…, E117: the bigger encoder at 80nan, where ADR 0037's proposal stops, split by…, E119: ADR 0037's encoder off MCAR, on new MAR and MNAR variants, split by seed…, E121: ADR 0018's encoder off MCAR at 20nan, as E119 at 40-60nan, split by seed… (+20 more)

### Community 210 - "Does a bigger encoder help the large tables? (pre-registered 2026-10-06)"
Cohesion: 0.25
Nodes (8): Design (fixed before launch), Does a bigger encoder help the large tables? (pre-registered 2026-10-06), Known limits, stated in advance, Measures, Outcome, complete (2026-10-07, 07:30 GMT-3), Outcome, primary (2026-10-06, 21:30 GMT-3), Running notes, Why

### Community 211 - "04. The decoder model"
Cohesion: 0.29
Nodes (6): 04. The decoder model, Acceptance criteria, Comments, Constraints, Goal, Seams under test

### Community 212 - "Apontamentos por slide"
Cohesion: 0.07
Nodes (27): Apontamentos por slide, Conferências feitas depois do juiz, Lint dos slides da reunião com pesquisadores (2026-11-15), Recomendações gerais, Slide 1, Slide 10, Slide 11, Slide 12 (+19 more)

### Community 213 - "Does ADR 0037's bigger encoder help off MCAR? (E119; pre-registered 2026-11-03)"
Cohesion: 0.33
Nodes (6): Amendment 2026-11-03 18:56 GMT-3 (the user's decision), Data (generated before the first cell; the data directory is gitignored, the scripts are the record), Design (fixed before the first cell), Does ADR 0037's bigger encoder help off MCAR? (E119; pre-registered 2026-11-03), Measures and rule, fixed now (`large_batch.py --study e119 --tally`), Outcome (2026-11-03 19:54 GMT-3): holds under MAR and under MNAR

### Community 214 - "deployable_calibration_report.py"
Cohesion: 0.23
Nodes (12): cells(), contrast(), integrity(), line(), DataFrame, ndarray, Run, Pre-registered analysis of the deployable calibration study (imputation-… (+4 more)

### Community 215 - "mnar_family_report.py"
Cohesion: 0.17
Nodes (26): cells(), contrasts(), design(), dial(), gaps(), integrity(), line(), mcar() (+18 more)

### Community 216 - "remask_ensemble.py"
Cohesion: 0.13
Nodes (26): conformal(), development_primary(), _dispersion(), _interval(), _intervals(), _ledger(), _numerical(), DataFrame (+18 more)

### Community 217 - "remasker_offmcar_report.py"
Cohesion: 0.13
Nodes (25): gaps(), main(), mar_cells(), mar_pairs(), mnar_cells(), mnar_pairs(), Cells, DataFrame (+17 more)

### Community 218 - "MeanModeImputer"
Cohesion: 0.08
Nodes (22): CondExpImputer, main(), make_factory(), MiceImputer, _NumericFill, _pairwise_cov(), DataFrame, ndarray (+14 more)

### Community 219 - "fold_metrics"
Cohesion: 0.10
Nodes (38): compare(), Path, Classification step zero, Stage 0: reproduce an old sweep run's fold macro-F1…, The sweep's run of ``variant``: its id and its artifact directory., run(), sweep_run(), _cell(), _contrast() (+30 more)

### Community 221 - "confirmation_report.py"
Cohesion: 0.12
Nodes (28): cells(), check_run(), checks(), contrast(), DataFrame, Run, E232's one read (docs/tickets/imputation-protocol/117-confirmation-h-…, Every parent of the tag finished, one mirror each, tags and parameters as the… (+20 more)

### Community 222 - "tabpfn_sliced_report.py"
Cohesion: 0.14
Nodes (30): _ledger(), DataFrame, Path, assemble(), cells_file(), checks(), e182_call(), folds_of() (+22 more)

### Community 223 - "meeting_figures.py"
Cohesion: 0.20
Nodes (25): contrast(), find_section(), main(), occlusion_synthetic(), parse_bias(), parse_cls(), parse_confirmation(), parse_frozen() (+17 more)

### Community 224 - "store_merge.py"
Cohesion: 0.24
Nodes (24): Say, _change_experiment(), _change_run(), columns(), connect(), _ids(), _insert(), _insert_experiment() (+16 more)

### Community 225 - "test_backfill_lgbm_baseline.py"
Cohesion: 0.13
Nodes (24): client(), _logged(), _plan(), fixture, MlflowClient, Backfilling ADR 0017 onto runs recorded before it: ``lgbm`` joins the bar,…, ADR 0016 logged missForest from forests that predicted on several threads,…, Runs recorded on the Windows PC carry KNN and hgb numbers this machine… (+16 more)

### Community 226 - "EncodedTable"
Cohesion: 0.08
Nodes (22): EncodedTable, Tensor, Per device, the (``[NULL]``, ``[MASK]``) ids of every categorical column, as…, The same table with every real gap shown as its column's ``[MASK]``. ADR 0004…, C1's arm T: the same table with every pre-training hole shown as its column's…, Convert a whole DataFrame into the tensors ``forward`` consumes. Doing this…, A whole DataFrame converted to tensors once, then sliced per batch. The per-…, For each row, generates the resulting embedding: 1) Transforms each categorical… (+14 more)

### Community 228 - "generate_mar_family.py"
Cohesion: 0.13
Nodes (23): _categorical(), More draws of the MAR family on one table (E193): ``generate_mar_family.py``'s…, family(), main(), DataFrame, ndarray, Path, The MAR family: E63's mechanism on more tables and rates, with a slope dial… (+15 more)

### Community 229 - "ADR 0036: A large batch and a longer decode on pendigits and letter at 20 and 40nan"
Cohesion: 0.33
Nodes (6): ADR 0036: A large batch and a longer decode on pendigits and letter at 20 and 40nan, Consequences, Considered options, Context, Decision, Verification (2026-10-31 18:23 GMT-3)

### Community 230 - "new_tables_report.py"
Cohesion: 0.13
Nodes (28): main(), E199's one read (docs/tickets/imputation-protocol/88-biodeg-tuned-bar.md):…, Ticket 84's counts over the four levels, on the outcome against both bars., selftest(), study(), summary(), main(), against() (+20 more)

### Community 231 - "retune_report.py"
Cohesion: 0.17
Nodes (21): _best_baseline(), _cells(), folds(), integrity(), interval(), _minutes(), _path(), _promoted() (+13 more)

### Community 233 - "as_category_strings"
Cohesion: 0.06
Nodes (59): values(), column_contrasts(), _draws(), h22(), h2b(), h2b_fold(), Any, DataFrame (+51 more)

### Community 234 - "mar_family_report.py"
Cohesion: 0.18
Nodes (20): cells(), effect(), gaps(), _merge(), name(), DataFrame, ndarray, Path (+12 more)

### Community 235 - "2026-10-19-t28-why-pretraining-adds-little.md"
Cohesion: 0.10
Nodes (17): D1: the decode curves, pre-trained against not, from the store (E49; pre-registered 2026-10-19), Data, fixed now, Measures, fixed now, Outcome (2026-10-19, 19:39 GMT-3), Question, Reading, fixed now, Design (fixed before the first cell), Launch (+9 more)

### Community 236 - "build_mimic.py"
Cohesion: 0.21
Nodes (20): cardio(), compare_with_cardio(), describe(), hourly(), main(), DataFrame, ndarray, Path (+12 more)

### Community 237 - "02-equivalence.md"
Cohesion: 0.10
Nodes (17): ADR 0035: A study may split its cells between the servers by seed, Consequences, Context, Decision, Design (fixed now), Do gorgona8 and medusa1 give the same fold scores for the same cell? (E86; pre-registered 2026-10-28), Launch and tally, Measures and rule (`cross_machine.py --tally`) (+9 more)

### Community 238 - "test_end_to_end_flags.py"
Cohesion: 0.08
Nodes (34): _format_duration(), main(), Namespace, Return a human-readable duration string., Command-line entry point for TRIDENT., Run training sequentially on every discovered dataset., run_all(), parse_args() (+26 more)

### Community 239 - "deep_baselines.py"
Cohesion: 0.17
Nodes (21): _atomic(), _dataset(), deal(), _fit(), _folds(), probe(), Any, DataFrame (+13 more)

### Community 240 - "report_common.py"
Cohesion: 0.13
Nodes (27): cells(), contrast(), earlier(), _line(), Run, Pre-registered analysis of E51, today's imputation default on fresh seeds at…, ``readout`` (K, H, M or KC) minus ``opponent`` (an opponent of…, The K − ``opponent`` call on each earlier seed set that ran today's default. (+19 more)

### Community 241 - "Was E99's TabNet undertrained? Its tuned configuration with a bigger budget (E106; pre-registered 2026-11-01 11:26 GMT-3)"
Cohesion: 0.33
Nodes (6): Design (fixed before the first cell), Measures and rule, fixed now (`deep_baselines.py --study e106 --tally`), Outcome, TabNet-B − TabNet (E99), same folds (descriptive, scripted, 2026-11-01 14:39 GMT-3), The tally, unedited (`deep_baselines.py --study e106 --tally`, 2026-11-01 14:39 GMT-3), Was E99's TabNet undertrained? Its tuned configuration with a bigger budget (E106; pre-registered 2026-11-01 11:26 GMT-3)

### Community 242 - "architecture_size_report.py"
Cohesion: 0.23
Nodes (17): _best_baseline(), folds(), integrity(), interval(), _minutes(), _pairs(), _path(), DataFrame (+9 more)

### Community 243 - "decode_metric_run.py"
Cohesion: 0.31
Nodes (7): cell_dir(), done(), Path, E145's cells: the decode checkpoint chosen by ``impute_score`` (A) or by the…, todo(), train(), E147's GPU tier (pre-registered and run as E149): E145's two arms on MAR and…

### Community 244 - "mnar_bias_report.py"
Cohesion: 0.18
Nodes (17): _load(), main(), _per_seed(), DataFrame, ndarray, Path, E45's and E46's measure 5: the signed bias per column under MNAR against MCAR…, _load() (+9 more)

### Community 245 - "Does ADR 0018's bigger encoder help off MCAR at 20nan? (E121; pre-registered 2026-11-03)"
Cohesion: 0.33
Nodes (6): Amendment 2026-11-03 22:03 GMT-3 (the user's decision, "sim"), Data (generated before the first cell; the data directory is gitignored, the scripts are the record), Design (fixed before the first cell), Does ADR 0018's bigger encoder help off MCAR at 20nan? (E121; pre-registered 2026-11-03), Measures and rule, fixed now (`large_batch.py --study e121 --tally`), Outcome (2026-11-03 22:47 GMT-3): holds under MAR and under MNAR

### Community 246 - "51-decode-metric.md"
Cohesion: 0.20
Nodes (8): Amendment (2026-11-05, 19:29 GMT-3), Choosing the decode checkpoint by a distributional score (E145; pre-registered 2026-11-05), Design and rule (fixed before the first cell), Outcome (2026-11-05, 20:22 GMT-3; 72 of 72 cells on medusa1, 0 failed, the last queue done 20:12 GMT-3), The tag's backfill (2026-11-05, applied 18:53 to 19:54 GMT-3, verified 20:03 GMT-3), Design and rule (fixed before the first fit), Outcome (2026-11-05, 21:12 GMT-3; 36 of 36 (variant, seed) files, run on medusa1's CPUs at 21:11 GMT-3), Which fills serve a downstream classifier: the checkpoint by `impute_score` or by `dist_score`? (E146, a pilot; pre-registered 2026-11-05)

### Community 247 - "E163 on fresh seeds (E166, T55; pre-registered 2026-11-09 00:57 GMT-3)"
Cohesion: 0.06
Nodes (28): Design, Measures and rule (fixed now), Outcome (2026-11-08 22:05 GMT-3), The missForest-side hybrid on every variant with T39's cell tables (E164, T54; pre-registered 2026-11-08 21:14 GMT-3), A deployable rule that picks the hybrid's other side, TabPFN or missForest (E165, T54; pre-registered 2026-11-08 21:14 GMT-3), Design, Measures and rule (fixed now), Outcome (2026-11-08 22:05 GMT-3) (+20 more)

### Community 248 - "c15_stage0.py"
Cohesion: 0.21
Nodes (14): drivers(), g2_cell(), g2_oof_cell(), gbdt(), interval(), load(), DataFrame, ndarray (+6 more)

### Community 249 - "checkpoint_report.py"
Cohesion: 0.22
Nodes (16): bar(), _cells(), folds(), interval(), _path(), DataFrame, ndarray, Pre-registered analysis of the deployable-checkpoint study (imputation-… (+8 more)

### Community 250 - "3. Hypotheses"
Cohesion: 0.12
Nodes (17): 1. The evidence, 2. What pre-training optimises now, 3. Hypotheses, 4. What the literature offers, 5. Recommended order, H1 · The objective collapses onto the column-constant part of its target, H2 · The target is in the wrong space, so what the encoder learns does not transfer, H3 · The decode stage repeats the pretext and washes the encoder out (+9 more)

### Community 251 - "classcond_run.py"
Cohesion: 0.09
Nodes (34): _best(), cell_dir(), cells(), folds(), on_class_scale(), DataFrame, ndarray, Path (+26 more)

### Community 252 - "test_generate_mnar.py"
Cohesion: 0.17
Nodes (13): main(), DataFrame, Value-dependent (MNAR) variants of the complete tables, at the MCAR siblings'…, The frame with round(n * pct) cells of every feature column hidden, larger…, ``<base>_probit_<pp>nan`` at the default slope; any other slope is spelt into…, tilted(), variant_name(), _complete() (+5 more)

### Community 253 - "Proposal: multiple imputation with draws joint across a row's gaps (would be E179, T56; drafted 2026-11-13 20:24 GMT-3)"
Cohesion: 0.13
Nodes (13): Design proposed, Proposal: multiple imputation with draws joint across a row's gaps (would be E179, T56; drafted 2026-11-13 20:24 GMT-3), Risks said now, The user's calls, Why, Design (fixed now), Measures and rule (fixed now), Multiple imputation from H's fills: do Rubin's intervals cover? (E175, T56; pre-registered 2026-11-12 23:13 GMT-3) (+5 more)

### Community 254 - "mfreplay_arms.py"
Cohesion: 0.08
Nodes (14): main(), make_factory(), MissForestSeqImputer, _missing_of(), DataFrame, ndarray, Probe: replay vs sequential test-time fill for the fork's real missForest…, A frame to be filled sequentially during the fit. (+6 more)

### Community 255 - "occlusion_spread.py"
Cohesion: 0.23
Nodes (13): _files(), E79's cells: the ten tables at 60nan, each at the seed set whose earlier runs K…, _use_sixty(), check(), fold_values(), _ledger(), _mean(), DataFrame (+5 more)

### Community 256 - "mcar_draws_report.py"
Cohesion: 0.19
Nodes (17): cells(), contrast(), draw_name(), gate(), _merge(), pattern(), DataFrame, ndarray (+9 more)

### Community 257 - "mimic_mortality.py"
Cohesion: 0.20
Nodes (14): inputs(), DataFrame, ndarray, E150: fills and gap patterns judged by a mortality classifier…, The four tables a fold's classifier reads: numerical columns standardised,…, The ticket's classifier, fitted on the training rows and scored on the test…, run(), score() (+6 more)

### Community 258 - "_ValidationGapScore"
Cohesion: 0.10
Nodes (22): Tensor, The validation rows' induced ``impute_score`` of the model's current weights,…, What ``dist_score`` needs beside the cells, fixed for the fold: each numerical…, What ``sw_score`` needs, fixed for the fold (imputation-protocol/72): the rows…, ``impute_score_classcond``: the same errors over the class-conditional fill's,…, _ValidationGapScore, distribution_scores(), naive_distances() (+14 more)

### Community 259 - "tabpfn_report.py"
Cohesion: 0.23
Nodes (15): contrast(), _has_kc(), main(), Cells, DataFrame, ndarray, Path, Run (+7 more)

### Community 260 - "electricity_report.py"
Cohesion: 0.27
Nodes (12): common_cells, _cells(), columns_table(), main(), _per_column(), profile(), DataFrame, Series (+4 more)

### Community 261 - "make_mimic_variants.py"
Cohesion: 0.18
Nodes (11): cut(), main(), nearest_incomplete(), DataFrame, ndarray, Path, Cut E149's variants: real gap patterns transplanted onto complete rows…, The positions of the complete rows, and for each the position of its nearest… (+3 more)

### Community 262 - "cross_machine.py"
Cohesion: 0.19
Nodes (14): cell_dir(), _diff(), folds(), DataFrame, ndarray, Path, E86: do gorgona8 and medusa1 give the same fold scores for the same cell?…, E94's cells: seven imputation and five classification variants on small tables,… (+6 more)

### Community 263 - "stage4_trident.py"
Cohesion: 0.26
Nodes (14): E115 (descriptive): per mechanism, TRIDENT − baseline pooled over its variants,…, tally_e115(), best_config(), claim(), eval_dir(), evaluate(), Path, E98: step zero Stage 4, the TRIDENT arm tuned on validation (classification-… (+6 more)

### Community 264 - "Stating the imputation results on H, the deployable readout (plan, 2026-12-09 13:27 GMT-3)"
Cohesion: 0.07
Nodes (29): Costs in one place, Decisions asked of the user, E214 decided (2026-12-10), E214 read; E196 at H decided (2026-12-11), E223 read (2026-12-11), E224 read (2026-12-12), E225 read (2026-12-12), E226 read (2026-12-12) (+21 more)

### Community 265 - "Plan: improve the imputation experiment protocol and baselines (2026-10-17)"
Cohesion: 0.09
Nodes (23): 0. What this plan rests on, 1. Where E40 changes or overlaps the review, 2. Workstreams, 2a · Reporting: one shared helper and the thesis table (T21), 2b · New baselines: condexp, inductive SoftImpute, ICE (T22), 2c · Fairness: a baseline tuning budget and a deployable checkpoint (T23), 2d · Metrics: the per-kind panel and the per-type bar (T24), 2e · Confirmation on the 15 unused variants (T25) (+15 more)

### Community 266 - "calibration_report.py"
Cohesion: 0.29
Nodes (11): _best_baseline(), _cells(), folds(), interval(), _path(), DataFrame, ndarray, Pre-registered analysis of the calibration at 40% missing and above… (+3 more)

### Community 267 - "mar_smoke_report.py"
Cohesion: 0.26
Nodes (13): cells(), gaps(), _merge(), DataFrame, ndarray, Path, Run, queue() (+5 more)

### Community 268 - "test_backfill_strong_tier.py"
Cohesion: 0.23
Nodes (13): client(), _logged(), _plan(), fixture, Backfilling ADR 0021 onto runs recorded before it: the linear arms and the…, A run of two folds as ADR 0017 left it: model 0.9 and 0.7, mean/mode at parity,…, condexp 0.5 and 0.6 (mean 0.55) beats missForest (0.75): it is the strong…, _recomputed() (+5 more)

### Community 269 - "test_report_common.py"
Cohesion: 0.21
Nodes (10): _frame(), DataFrame, The shared report reading (T21): which column is K, what the bar is, and the…, E34/E35 kept the loss's epoch, so their headline is H and K sits in…, ADR 0027 makes the calibrated output the headline at 40% missing and above.…, _run(), test_k_is_the_induced_checkpoint_family_on_a_loss_run_and_the_headline_on_an_induced_one(), test_on_a_calibrated_run_k_is_the_uncalibrated_family_and_kc_the_headline() (+2 more)

### Community 270 - "mimic_wide_steps_h_run.py"
Cohesion: 0.13
Nodes (28): config_of(), arguments(), cell_dir(), check_configuration(), deal(), expected(), finished(), flags() (+20 more)

### Community 271 - "parents"
Cohesion: 0.10
Nodes (29): todo(), todo(), todo(), todo(), cells(), gap(), integrity(), DataFrame (+21 more)

### Community 272 - "backfill_decode_mask_weighting_tag.py"
Cohesion: 0.14
Nodes (22): backfill(), BackfillReport, main(), _mirrors_by_source(), MlflowClient, Run, Every active mirror run, by the run it mirrors., Stamp the ``decode_mask_weighting`` tag on imputation runs recorded before it… (+14 more)

### Community 273 - "backfill_embedding_lookup_tag.py"
Cohesion: 0.14
Nodes (22): backfill(), BackfillReport, main(), _mirrors_by_source(), MlflowClient, Run, Every active mirror run, by the run it mirrors., Stamp the ``embedding_lookup`` tag on imputation runs recorded before it (T06).… (+14 more)

### Community 274 - "Does pre-training help classification under the upstream code's defaults? (E118; pre-registered 2026-11-03)"
Cohesion: 0.40
Nodes (5): Design (fixed before the first cell), Does pre-training help classification under the upstream code's defaults? (E118; pre-registered 2026-11-03), Measures and rule, fixed now (`cls_tenfold.py --study e118 --tally`), Outcome, The tally, unedited (`cls_tenfold.py --study e118 --tally`, medusa1, 2026-11-03 14:26 GMT-3)

### Community 275 - "TRIDENT on 10,000 rows of `mimic-wide` at the full table's optimizer steps: is the capped arm's loss rows or steps? (E180, T57; pre-registered 2026-11-14 19:39 GMT-3)"
Cohesion: 0.25
Nodes (8): Amendment (2026-11-15 21:20 GMT-3): the leader left the network, four cells failed, the queues wait for it; nothing read, Amendment (2026-11-18 11:27 GMT-3): the resume script died with gorgona8's reboots; restarted, still 11 of 27, nothing read, Amendment (2026-11-18 18:47 GMT-3): medusa1 fell again after three cells; 14 of 27, queues ended, nothing relaunched, Amendment (2026-11-18 19:38 GMT-3): gorgona8 leads, on the user's call; the third amendment's cause corrected; 13 cells relaunched, Design, Measures and rule (fixed now), Outcome (2026-11-19 14:43 GMT-3): refuted, the loss is rows, TRIDENT on 10,000 rows of `mimic-wide` at the full table's optimizer steps: is the capped arm's loss rows or steps? (E180, T57; pre-registered 2026-11-14 19:39 GMT-3)

### Community 276 - "mar_tuned_bar_report.py"
Cohesion: 0.22
Nodes (12): cells(), gaps(), _merge(), pairs(), DataFrame, ndarray, Path, Run (+4 more)

### Community 277 - "Ticket 0003: Training Loop Performance (Behavior-Preserving)"
Cohesion: 0.22
Nodes (8): Exactness standard and result, Fixes included, Found and deliberately NOT fixed, Measured speedup, Problem, Status, Ticket 0003: Training Loop Performance (Behavior-Preserving), What changed

### Community 278 - "TRIDENT against MLP and SAINT under MAR and MNAR at 60nan (E115, descriptive; pre-registered 2026-11-03 00:53 GMT-3)"
Cohesion: 0.17
Nodes (10): Design (fixed before the first cell), Measures (`deep_baselines.py --study e115 --tally`, on medusa1), Outcome, The tally, unedited (`deep_baselines.py --study e115 --tally`, 2026-11-03 01:19 GMT-3), TRIDENT against MLP and SAINT under MAR and MNAR at 60nan (E115, descriptive; pre-registered 2026-11-03 00:53 GMT-3), Design (fixed before the first cell), Measures and rule, fixed now (`deep_baselines.py --study e120 --tally`), Outcome (+2 more)

### Community 279 - "An equal, validation-only tuning budget for the baselines (E42; pre-registered 2026-10-16)"
Cohesion: 0.17
Nodes (12): An equal, validation-only tuning budget for the baselines (E42; pre-registered 2026-10-16), Cells, Design (fixed before the first score), Grids, Known limits, stated in advance, Measures, Note 2026-10-16, about 23:15 GMT-3: the output contract E44 reads, Note 2026-10-16, about 23:45 GMT-3: the driver, and two passes instead of one (+4 more)

### Community 280 - "Confirmation on the 15 unused variants (E44; pre-registered 2026-10-16)"
Cohesion: 0.15
Nodes (13): Amendment (2026-11-30 15:21 GMT-3): `biodeg` is a confirmation table, whole (the user's decision), Cells, splits and runs, Configuration, Confirmation on the 15 unused variants (E44; pre-registered 2026-10-16), Design (fixed before launch), Known limits, stated in advance, Launch (2026-10-17, 01:51 GMT-3), Measures (+5 more)

### Community 281 - "stage4_tally.py"
Cohesion: 0.30
Nodes (11): E99's rule: per level and baseline, TRIDENT − baseline test macro-F1 over 270…, tally(), _f1(), fork(), gbdt(), main(), DataFrame, ndarray (+3 more)

### Community 282 - "sliced_loss_run.py"
Cohesion: 0.11
Nodes (24): E187: the default run (K) and the run whose checkpoint is chosen by…, E185: E184's sliced Wasserstein decode-loss term (``--decode_sw_weight 0.8``)…, E184's rule with its worse allowance scaled from 2 of 18 to 1 of 8 (ticket 74)., _rule(), flags(), gate(), _logged_sliced(), pairing() (+16 more)

### Community 283 - "backfill_pretrain_gap_token_tag.py"
Cohesion: 0.15
Nodes (20): backfill(), BackfillReport, main(), _mirrors_by_source(), _pretraining_runs(), MlflowClient, Run, Every active mirror run, by the run it mirrors. (+12 more)

### Community 284 - "indicator_utility.py"
Cohesion: 0.14
Nodes (26): check(), _fill(), _gap(), _levels(), _pairs(), _pooled(), DataFrame, float64 (+18 more)

### Community 285 - "Does pre-training help classification with ten folds and five seeds? (E87; pre-registered 2026-10-28)"
Cohesion: 0.50
Nodes (4): Design (fixed before the first cell), Does pre-training help classification with ten folds and five seeds? (E87; pre-registered 2026-10-28), Measures and rule, fixed now (`cls_tenfold.py --tally`), Outcome

### Community 286 - "off_mcar_contrast.py"
Cohesion: 0.13
Nodes (24): _call(), _d(), _fabricated(), _ledgers(), _of(), prior(), DataFrame, Series (+16 more)

### Community 287 - "readout_key"
Cohesion: 0.19
Nodes (12): loss_belongs_to(), E180's reading of one variant from its three calls (mimic/17): the capped arm…, arms(), contrasts(), E180's reading per variant at ``readout`` (None: H); prints mimic/17's lines.…, E180's arm names of a variant by role: F full, C capped, S capped at the full…, selftest(), The column holding the model's ``readout`` (K, H, M or KC) of ``metric`` on… (+4 more)

### Community 288 - "barcheck_verdicts.py"
Cohesion: 0.20
Nodes (5): pick(), Read-only: paired verdicts of the model vs the baseline bar and missForest,…, model/base: {seed: {fold: value}} -> mean diff, CI, per-seed means, verdict., ts(), verdict()

### Community 289 - "Linear baselines and the missing per-fold baselines, on the decoder's cells (E41; pre-registered 2026-10-16)"
Cohesion: 0.18
Nodes (11): Amendment 2026-10-16, about 23:10 GMT-3 (before any arm's score was read), Design (fixed before the first score), Integrity, before anything is read, Known limits, stated in advance, Linear baselines and the missing per-fold baselines, on the decoder's cells (E41; pre-registered 2026-10-16), Measures, Outcome (2026-10-17, 01:30 GMT-3), Running it (+3 more)

### Community 290 - "The full MNAR family: spambase, the 20nan rung and biodeg's tilt dial (E46; pre-registered 2026-10-17)"
Cohesion: 0.18
Nodes (11): Arms (runner `scripts/experiments/mnar_family_run.py`, tag `experiment=mnar-family-2026-10-17` plus `arm`), Cells, seeds and runs, Data (`datasets/generate_mnar.py`, seed 1060, as in E45), Design (fixed before launch), Launch, Measures, Outcome (2026-10-17, 18:15 GMT-3), Reading, fixed now (+3 more)

### Community 291 - "Design (fixed before launch)"
Cohesion: 0.18
Nodes (11): Arms, Checks before launch, Design (fixed before launch), Known limits, stated in advance, Measures, Out of scope, Outcome (2026-10-16, 07:15 GMT-3), Re-tuning the promoted imputation files under today's defaults (pre-registered 2026-10-15) (+3 more)

### Community 293 - "Stages"
Cohesion: 0.20
Nodes (10): Classification step zero: a plan for the user to approve (T27; 2026-10-23), Decisions (what "approve" means), Later, not step zero, Stage 0 · A determinism spot check (review #16, trap 1), Stage 1 · The CPU bar on the sweep's folds (review #14, #15), Stage 2 · The no-pre-training arm (review #16), Stage 3 · Validation-ranked classification search (ADR 0029, proposed), Stage 4 · Step zero proper (H1c) (+2 more)

### Community 294 - "What the imputation studies support, as of 2026-11-05 (consolidated)"
Cohesion: 0.20
Nodes (10): 1. Against the baselines, 2. Robustness, 3. TRIDENT and TabPFN, closer, 3b. Since 2026-10-23: E67–E85, 3c. 2026-11-03: E118–E121, 3d. 2026-11-05: classification at scarce labels and under informative missingness (E136–E144), 4. Limits the thesis states, 5. Open (+2 more)

### Community 295 - "collapse_probes_report.py"
Cohesion: 0.40
Nodes (9): _collapse_call(), main(), _probe(), DataFrame, ndarray, Path, Pre-registered analysis of E53, T28's D2: collapse and linear probes on the…, _read() (+1 more)

### Community 296 - "Services"
Cohesion: 0.30
Nodes (3): The MLflow server and the tunnel, both bound to 127.0.0.1:<port>; never both on…, Stop the whole process group: uv, mlflow and its uvicorn workers (ADR 0009)., Services

### Community 297 - "2026-10-17-experiment-improvements.md"
Cohesion: 0.04
Nodes (46): Consequences, Context, Decision, Read every imputation comparison one way: verdict tallies per opponent, the test named, Status, Consequences, Considered options, Context (+38 more)

### Community 298 - "test_backfill_decode_encoder_tags.py"
Cohesion: 0.30
Nodes (11): client(), fixture, MlflowClient, Stamping the decode stage's encoder levers on imputation runs recorded before…, Every imputation run before E50 trained every parameter from the start. A…, The fast path: a stamped run that already has a mirror gets the two tags on…, _seed_runs(), test_a_dry_run_writes_nothing_and_a_second_apply_finds_nothing() (+3 more)

### Community 299 - "A deployable calibration: fitted on the validation mask, read with H (E47; pre-registered 2026-10-18)"
Cohesion: 0.22
Nodes (9): A deployable calibration: fitted on the validation mask, read with H (E47; pre-registered 2026-10-18), Cells, Design (fixed before launch), Known limits (note added 2026-10-18, about 23:20 GMT-3, before any score was read), Launch, Measures, Outcome (2026-10-19, 01:39 GMT-3), Reading, fixed now (+1 more)

### Community 300 - "An MNAR smoke family: value-dependent missingness at the MCAR counts (E45; pre-registered 2026-10-17)"
Cohesion: 0.22
Nodes (9): An MNAR smoke family: value-dependent missingness at the MCAR counts (E45; pre-registered 2026-10-17), Arms (runner `scripts/experiments/mnar_smoke_run.py`, tag `experiment=mnar-smoke-2026-10-17` plus `arm`), Cells, seeds and runs, Data (`datasets/generate_mnar.py`, seed 1060), Design (fixed before launch), Launch, Measures, Outcome (2026-10-17, 12:24 GMT-3) (+1 more)

### Community 301 - "backfill_decode_huber_delta_tag.py"
Cohesion: 0.14
Nodes (22): backfill(), BackfillReport, main(), _mirrors_by_source(), MlflowClient, Run, Every active mirror run, by the run it mirrors., Stamp the ``decode_huber_delta`` tag on imputation runs recorded before it… (+14 more)

### Community 302 - "run_retune_queue.sh"
Cohesion: 0.28
Nodes (7): best_of(), MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, pick(), run_retune_queue.sh script, TZ

### Community 303 - "steps_rule.py"
Cohesion: 0.36
Nodes (8): cell_dir(), folds(), DataFrame, Path, E100: does a steps-aware training batch help the small tables? (imputation-…, tally(), todo(), train()

### Community 304 - "backfill_decode_sw_weight_tag.py"
Cohesion: 0.14
Nodes (22): backfill(), BackfillReport, main(), _mirrors_by_source(), MlflowClient, Run, Every active mirror run, by the run it mirrors., Stamp the ``decode_sw_weight`` tag on imputation runs recorded before it… (+14 more)

### Community 305 - "biodeg_h_report.py"
Cohesion: 0.13
Nodes (24): block(), cells(), checks(), contrast(), fabricate(), gate(), main(), masked_bar() (+16 more)

### Community 306 - "h_sentinel_run.py"
Cohesion: 0.15
Nodes (23): fabricate(), Recorded K runs and H runs with made-up numbers; tables with no numerical…, check_configuration(), level_of(), Path, E219 (docs/tickets/imputation-protocol/106-h-sentinels.md; plan…, The recorded K run of the cell (E190, E197, E198 or E200): its one run…, ``mine`` is the recorded configuration of the cell but for the readout; the… (+15 more)

### Community 307 - "off_mcar_contrast_h_run.py"
Cohesion: 0.13
Nodes (24): bind(), check_configuration(), deal(), e196_deal(), flags(), Path, E224 (docs/tickets/imputation-protocol/111-off-mcar-contrast-h.md; plan…, Point E192's runner (state, arm, tag) and E219's runner (state, tag, units,… (+16 more)

### Community 308 - "A deployable decode checkpoint (E43; pre-registered 2026-10-16)"
Cohesion: 0.25
Nodes (8): A deployable decode checkpoint (E43; pre-registered 2026-10-16), Checks before launch, on credit-g_60nan at seed 404 (an E40 cell), with `--no-mlflow`, Design (fixed before launch), Known limits, stated in advance, Measures, Outcome (2026-10-17, 02:00 GMT-3), The code (landed with this ticket), Why

### Community 309 - "Does the re-masking spread still rank errors under MNAR and MAR? (E84; pre-registered 2026-10-27)"
Cohesion: 0.25
Nodes (8): Amendment (2026-10-27, 20:44 GMT-3, before any reading): cut to end before a store migration, Design (fixed before the first cell), Does the re-masking spread still rank errors under MNAR and MAR? (E84; pre-registered 2026-10-27), Limits fixed now, Measures and rule, fixed now (`spread_mechanisms.py --tally`), Outcome (2026-10-27, 22:34 GMT-3): partial, not complete, Outcome on the full scope (2026-10-28, 01:42 GMT-3): supported, Second amendment (2026-10-28, 00:30 GMT-3): the full scope is restored, on torch 2.11.0

### Community 310 - "ReMasker as an external deep baseline (E157, T53; pre-registered 2026-11-06)"
Cohesion: 0.25
Nodes (8): Design (fixed before the first scored cell), Measures (E48's, through `scripts/experiments/remasker_report.py`), Outcome (2026-11-07 06:12 GMT-3): K better than ReMasker on 9 of 9; ReMasker better than the strong tier's best on 1 of 9, so an external deep baseline only. At 60–80% missing the arm barely trained, so only the 40nan readings describe ReMasker, Pre-launch timing smoke (2026-11-06, timing only, no score computed), Reading, fixed now, ReMasker as an external deep baseline (E157, T53; pre-registered 2026-11-06), What it leads to, Why 60–80nan do not describe ReMasker (found at the read; the reading above is not changed by it)

### Community 311 - "ADR 0031 decision 6's hybrid on the MIMIC-IV tables with natural gaps (E173, T55; pre-registered 2026-11-10 16:45 GMT-3)"
Cohesion: 0.25
Nodes (8): ADR 0031 decision 6's hybrid on the MIMIC-IV tables with natural gaps (E173, T55; pre-registered 2026-11-10 16:45 GMT-3), Amendment, 2026-11-11 23:25 GMT-3: first runs lost to the leader's outage (nothing read), Amendment, 2026-11-12 16:03 GMT-3: seed set 4545/5656/6767 moves to medusa1 (nothing read, no E173 run exists), Amendment, 2026-11-12 16:46 GMT-3: the lost runs' result directories moved aside on gorgona8 (nothing read), Amendment, 2026-11-12 21:08 GMT-3: medusa1 rebooted at 17:38, one `e173b` cell taken again (nothing read), Design, Measures and rule (fixed now), Outcome (read once 2026-11-12 21:22 GMT-3: supported; written 2026-11-12 21:23 GMT-3)

### Community 312 - "decode_curves_report.py"
Cohesion: 0.43
Nodes (6): Curve, _curves(), main(), D1 of T28 (E49): the decode curves, pre-trained against not, read from the…, (study, arm, variant, seed) -> the decode validation loss per epoch., _reference()

### Community 313 - "05. Data support for evaluation"
Cohesion: 0.29
Nodes (6): 05. Data support for evaluation, Acceptance criteria, Comments, Constraints, Goal, Seams under test

### Community 314 - "03-stage1.md"
Cohesion: 0.03
Nodes (55): C15: `[NULL]` tokens against imputation + indicator under informative missingness (plan, 2026-11-03), Constraints, Decisions, Fork changes, in the order the stages need them, Stages, The claim, Arms (the code), C1: does the `[NULL]`/`[MASK]` split earn its place? (plan, 2026-11-04) (+47 more)

### Community 315 - "barcheck_tally.py"
Cohesion: 0.38
Nodes (5): lvl(), Tally verdicts by missing level and by table from barcheck_out.txt (stdlib…, recs: list of (variant, pop, outcome)., show(), tbl()

### Community 316 - "11-h2-external-gate.md"
Cohesion: 0.04
Nodes (50): A deviation, named, Design (fixed now), Disclosure (what is known before the first cell), H2 behind an external gate: A1 against A2 on fresh seeds, on P's fresh draws and on MIMIC-IV's natural tables (E155, T51; pre-registered 2026-11-06), Launch note (2026-11-06 18:21 GMT-3, before any cell ended), Outcome (2026-11-06 21:48 GMT-3): inconclusive on both primaries; the secondary reads *gains*, Rule, fixed now, Data (written 2026-11-06, before this ticket's commit; the scripts are the record) (+42 more)

### Community 317 - "prauc_classification.py"
Cohesion: 0.15
Nodes (23): baseline_file(), _calls(), check(), config(), load(), minority_ap(), pr_auc(), Any (+15 more)

### Community 318 - "TabPFN v2's classifier on E87's ten folds, plain and class-balanced (E92; pre-registered 2026-10-28)"
Cohesion: 0.33
Nodes (6): Amendments, Design (fixed before the first fit), Limits fixed now, Measures and rule, fixed now (`tabpfn_classification.py --study e92 --tally`), Outcome, TabPFN v2's classifier on E87's ten folds, plain and class-balanced (E92; pre-registered 2026-10-28)

### Community 319 - "Deep baselines for classification: does TRIDENT generally beat MLP, SAINT and TabNet? (E99; pre-registered 2026-10-31 21:34 GMT-3)"
Cohesion: 0.29
Nodes (7): Before the ticket (disclosed), Cost probe (medusa1, 2026-10-30 17:15–17:49 GMT-3; seconds only, no score read), Deep baselines for classification: does TRIDENT generally beat MLP, SAINT and TabNet? (E99; pre-registered 2026-10-31 21:34 GMT-3), Design (fixed before the first cell), Measures and rule, fixed now (`deep_baselines.py --tally`), Outcome, The tally, unedited (`deep_baselines.py --tally`, 2026-11-01 05:57 GMT-3)

### Community 320 - "Does an EMA target make classification pre-training help? (E112, T13; pre-registered 2026-11-02 10:17 GMT-3)"
Cohesion: 0.29
Nodes (7): Amendment (2026-11-02 11:28 GMT-3): a NaN bug, fixed, and a relaunch, Design (fixed before the first cell), Does an EMA target make classification pre-training help? (E112, T13; pre-registered 2026-11-02 10:17 GMT-3), Measures and rule, fixed now (`cls_ema.py --tally`), Outcome, Second amendment (2026-11-02 14:31 GMT-3, before any reading): seed 202 moves to medusa1, The tally, unedited (`cls_ema.py --tally`, 2026-11-02 22:34 GMT-3)

### Community 321 - "uncalibrated_utility_read.py"
Cohesion: 0.18
Nodes (23): cause(), _cells(), _fill(), gate(), jobs(), _ledgers(), mechanism(), _out() (+15 more)

### Community 322 - "backfill_pretrain_objective_tag.py"
Cohesion: 0.16
Nodes (17): backfill(), BackfillReport, main(), _pretraining_runs(), MlflowClient, Run, Stamp the ``pretrain_objective`` tag on runs recorded before ADR 0011. Every…, Active runs that pre-trained, in the experiment families, never in the mirrors. (+9 more)

### Community 323 - "mimic_wide_steps_h_report.py"
Cohesion: 0.15
Nodes (22): check_cells(), checks(), committed_ticket(), counts(), finished_parent(), frame_of(), keys(), leads() (+14 more)

### Community 324 - "ReMasker on letter, the paper's rule (E159, T53; pre-registered 2026-11-07 21:43 GMT-3)"
Cohesion: 0.33
Nodes (6): Design (E158's in all else), Measures and reading (fixed now), Outcome (2026-11-08 02:38 GMT-3), Printout, letter only (unedited), Printout, the 12 numerical variants (E158's CSVs and these; unedited), ReMasker on letter, the paper's rule (E159, T53; pre-registered 2026-11-07 21:43 GMT-3)

### Community 325 - "ReMasker off MCAR: the MAR and MNAR families (E160, T53; pre-registered 2026-11-07 21:46 GMT-3)"
Cohesion: 0.29
Nodes (7): Amendment (2026-11-08 10:50 GMT-3), Design, Limits, stated now, Measures and rule (fixed now; H is the headline those studies read, K beside), Outcome (2026-11-08 02:38 GMT-3), Printout (unedited), ReMasker off MCAR: the MAR and MNAR families (E160, T53; pre-registered 2026-11-07 21:46 GMT-3)

### Community 326 - "ADR 0031 decision 6's hybrid at the thesis seeds, on the 26 MCAR variants (E174, T54; pre-registered 2026-11-10 16:40 GMT-3)"
Cohesion: 0.29
Nodes (7): ADR 0031 decision 6's hybrid at the thesis seeds, on the 26 MCAR variants (E174, T54; pre-registered 2026-11-10 16:40 GMT-3), Amendment, 2026-11-11 02:11 GMT-3: paused while the leader is down (nothing read), Amendment, 2026-11-11 23:25 GMT-3: relaunched at 14:06, leader down again (nothing read), Amendment, 2026-11-12 16:46 GMT-3: `pendigits_20nan` rerun, its offline cells taken twice (nothing read), Design, Measures and rule (fixed now), Outcome (read once 2026-11-12 18:05 GMT-3: supported; written 2026-11-12 18:09 GMT-3)

### Community 327 - "A MIMIC-IV table past TabPFN's context: does the decoder hold against TabPFN v2 there? (E176, T57; pre-registered 2026-11-12 23:49 GMT-3)"
Cohesion: 0.40
Nodes (5): A MIMIC-IV table past TabPFN's context: does the decoder hold against TabPFN v2 there? (E176, T57; pre-registered 2026-11-12 23:49 GMT-3), Design, Measures and rule (fixed now), Outcome (2026-11-13 07:23 GMT-3): supported, The table (built 2026-11-12 23:30 GMT-3, commit 8566da7)

### Community 328 - "run_adr36_thesis_queue.sh"
Cohesion: 0.29
Nodes (6): MKL_NUM_THREADS, MLFLOW_TRACKING_URI, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_adr36_thesis_queue.sh script, TZ

### Community 329 - "run_blend_weights_queue.sh"
Cohesion: 0.29
Nodes (6): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_blend_weights_queue.sh script, TABPFN_MODEL_CACHE_DIR, TZ

### Community 330 - "run_calibration_queue.sh"
Cohesion: 0.29
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_calibration_queue.sh script, TZ

### Community 331 - "run_checkpoint_queue.sh"
Cohesion: 0.29
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_checkpoint_queue.sh script, TZ

### Community 332 - "run_cls_ema_queue.sh"
Cohesion: 0.29
Nodes (6): MKL_NUM_THREADS, MLFLOW_TRACKING_URI, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_cls_ema_queue.sh script, TZ

### Community 333 - "run_cls_tenfold_queue.sh"
Cohesion: 0.29
Nodes (6): MKL_NUM_THREADS, MLFLOW_TRACKING_URI, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_cls_tenfold_queue.sh script, TZ

### Community 334 - "run_confirmation_queue.sh"
Cohesion: 0.29
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_confirmation_queue.sh script, TZ

### Community 335 - "run_default_refresh_queue.sh"
Cohesion: 0.29
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_default_refresh_queue.sh script, TZ

### Community 336 - "run_deployable_calibration_queue.sh"
Cohesion: 0.29
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_deployable_calibration_queue.sh script, TZ

### Community 337 - "run_deployable_hybrid_queue.sh"
Cohesion: 0.29
Nodes (6): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_deployable_hybrid_queue.sh script, TABPFN_MODEL_CACHE_DIR, TZ

### Community 338 - "run_e111_trident_queue.sh"
Cohesion: 0.29
Nodes (6): MKL_NUM_THREADS, MLFLOW_TRACKING_URI, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_e111_trident_queue.sh script, TZ

### Community 339 - "run_e115_trident_queue.sh"
Cohesion: 0.29
Nodes (6): MKL_NUM_THREADS, MLFLOW_TRACKING_URI, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_e115_trident_queue.sh script, TZ

### Community 340 - "run_encoder_levers_queue.sh"
Cohesion: 0.29
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_encoder_levers_queue.sh script, TZ

### Community 341 - "run_frozen_encoder_queue.sh"
Cohesion: 0.29
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_frozen_encoder_queue.sh script, TZ

### Community 342 - "run_hybrid_confirmation_queue.sh"
Cohesion: 0.29
Nodes (6): MKL_NUM_THREADS, MLFLOW_TRACKING_URI, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_hybrid_confirmation_queue.sh script, TZ

### Community 343 - "run_hybrid_queue.sh"
Cohesion: 0.29
Nodes (6): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_hybrid_queue.sh script, TABPFN_MODEL_CACHE_DIR, TZ

### Community 344 - "run_imputer_utility_chain_gorgona8.sh"
Cohesion: 0.33
Nodes (6): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, say(), run_imputer_utility_chain_gorgona8.sh script, TZ

### Community 345 - "run_large_encoder_queue.sh"
Cohesion: 0.29
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_large_encoder_queue.sh script, TZ

### Community 346 - "run_mar_family_queue.sh"
Cohesion: 0.29
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_mar_family_queue.sh script, TZ

### Community 347 - "run_mar_propensity_queue.sh"
Cohesion: 0.29
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_mar_propensity_queue.sh script, TZ

### Community 348 - "run_mar_smoke_queue.sh"
Cohesion: 0.29
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_mar_smoke_queue.sh script, TZ

### Community 349 - "run_mcar_draws_queue.sh"
Cohesion: 0.29
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_mcar_draws_queue.sh script, TZ

### Community 350 - "run_mnar_family_queue.sh"
Cohesion: 0.29
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_mnar_family_queue.sh script, TZ

### Community 351 - "run_mnar_smoke_queue.sh"
Cohesion: 0.29
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_mnar_smoke_queue.sh script, TZ

### Community 352 - "run_notmiwae_fill_queue.sh"
Cohesion: 0.29
Nodes (6): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_notmiwae_fill_queue.sh script, STATE, TZ

### Community 353 - "run_null_gaps_queue.sh"
Cohesion: 0.29
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_null_gaps_queue.sh script, TZ

### Community 354 - "run_occlusion_queue.sh"
Cohesion: 0.29
Nodes (6): MKL_NUM_THREADS, MLFLOW_TRACKING_URI, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_occlusion_queue.sh script, TZ

### Community 355 - "run_stage4_helper.sh"
Cohesion: 0.29
Nodes (6): MKL_NUM_THREADS, MLFLOW_TRACKING_URI, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_stage4_helper.sh script, TZ

### Community 356 - "run_stage4_queue.sh"
Cohesion: 0.29
Nodes (6): MKL_NUM_THREADS, MLFLOW_TRACKING_URI, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_stage4_queue.sh script, TZ

### Community 357 - "run_stage4_sweep.sh"
Cohesion: 0.29
Nodes (6): MKL_NUM_THREADS, MLFLOW_TRACKING_URI, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_stage4_sweep.sh script, TZ

### Community 358 - "run_stage4_variants.sh"
Cohesion: 0.29
Nodes (6): MKL_NUM_THREADS, MLFLOW_TRACKING_URI, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_stage4_variants.sh script, TZ

### Community 359 - "run_vae_mnar_queue.sh"
Cohesion: 0.29
Nodes (6): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_vae_mnar_queue.sh script, STATE, TZ

### Community 360 - "make_mimic_complete.py"
Cohesion: 0.40
Nodes (5): complete(), main(), DataFrame, Path, A complete numerical table cut from a natural MIMIC-IV table, to inject known…

### Community 361 - "make_mimic_numeric.py"
Cohesion: 0.40
Nodes (5): main(), numeric(), DataFrame, Path, A natural MIMIC-IV table with its categorical columns made numerical, since…

### Community 362 - "Remove the promoted imputation files that lose to the defaults"
Cohesion: 0.33
Nodes (6): Consequences, Context, Decision, Remove the promoted imputation files that lose to the defaults, Status, Verification

### Community 363 - "Hand the tracking store to a remote server whole, one writer at a time"
Cohesion: 0.25
Nodes (8): Consequences, Context, Decision, Hand the tracking store to a remote server whole, one writer at a time, How to use, Outcome (2026-09-29, rehearsal), Outcome (2026-10-16, decision 8), Status

### Community 364 - "report"
Cohesion: 0.16
Nodes (23): The read's downstream part on the 18 cells' rows; returns the primary's call., report(), _call(), _did(), _fill(), _gain(), _pair_line(), primary() (+15 more)

### Community 365 - "Does ADR 0031's deployable hybrid hold on the twelve tables of the draw? (E201, T79; pre-registered 2026-12-01 21:36 GMT-3)"
Cohesion: 0.09
Nodes (22): Before the first cell (by script), Beside, the untuned bar as the runs score it, no call, Corrections and additions after the Outcome (2026-12-02 06:02 GMT-3; the call and every number of the read stand), Design and rule (fixed before the first cell), Deviations from the pre-registration, in one place, Does ADR 0031's deployable hybrid hold on the twelve tables of the draw? (E201, T79; pre-registered 2026-12-01 21:36 GMT-3), Machines (fixed before the first cell), Note (2026-12-01 21:40 GMT-3): launch (+14 more)

### Community 366 - "Quick wins and methodology review, 2026-10-16"
Cohesion: 0.33
Nodes (5): Caveats, Digests, Quick wins and methodology review, 2026-10-16, Scripts, Workflow results

### Community 368 - "encoder_off_mcar_h_report.py"
Cohesion: 0.18
Nodes (21): absolute(), checks(), gate(), main(), Cell, DataFrame, Path, Values (+13 more)

### Community 369 - "Thesis table with TabPFN v2 in the strong tier (built by script, 2026-10-21, 17:18 GMT-3)"
Cohesion: 0.22
Nodes (9): Confirmation set (E44, seeds 707/808/909): summary, Development set at 40nan and above, seeds 404/505/606, Development set, seeds 101/202/303, induced impute_score, K readout, Development set, seeds 101/202/303 (primary), Development set, seeds 404/505/606, induced impute_score, K readout, Development set, seeds 42/7/13, Development set, seeds 42/7/13, induced impute_score, K readout, The statement, in five lines (+1 more)

### Community 370 - "Does a value target or a normalised embedding target make pre-training useful? (pre-registered 2026-09-30)"
Cohesion: 0.22
Nodes (9): Arms (fixed before launch), Checked before launch, Does a value target or a normalised embedding target make pre-training useful? (pre-registered 2026-09-30), Known limits, stated in advance, Measures, Operational note, 2026-09-30 01:40 GMT-3: CPU thread limit, Outcome (2026-09-30, 04:28 GMT-3), Question (+1 more)

### Community 371 - "0030-an-opt-in-per-cell-uncertainty-signal-from-re-masking.md"
Cohesion: 0.04
Nodes (48): ADR 0030: An opt-in per-cell uncertainty signal from re-masking passes, Consequences, Considered options, Context, Decision, Design (fixed before the reading), Does the spread grow when a cell's top sources are missing? (E80; pre-registered 2026-10-27), Measure and rule, fixed now (`occlusion_spread.py`) (+40 more)

### Community 372 - "A steps-aware training batch on the small tables (E100, T14; pre-registered 2026-10-30 17:31 GMT-3)"
Cohesion: 0.33
Nodes (5): A steps-aware training batch on the small tables (E100, T14; pre-registered 2026-10-30 17:31 GMT-3), Design (fixed before the first cell), Measures and rule, fixed now (`steps_rule.py --tally`), Outcome, The tally, unedited (`steps_rule.py --tally`, 2026-10-30 18:41 GMT-3)

### Community 373 - "off_mcar_reseed.py"
Cohesion: 0.15
Nodes (20): across(), _d(), _fabricated(), _ledgers(), _load(), _plain(), prior(), DataFrame (+12 more)

### Community 374 - "wide_huber_report.py"
Cohesion: 0.16
Nodes (21): block(), call(), checks(), contrast(), gate(), main(), DataFrame, float64 (+13 more)

### Community 375 - "Does the default's standing hold on the six tables left in the draw? (E200, T78; pre-registered 2026-12-01 17:04 GMT-3)"
Cohesion: 0.10
Nodes (21): Addition (2026-12-01 20:47 GMT-3): the twelve tables listed, beside, no call, Addition (2026-12-01 21:40 GMT-3): the twin split for `splice`, beside, no call, Amendment (2026-12-01 17:15 GMT-3): more of the work moves to medusa1, on the user's instruction, Before the first cell (by script), Beside, no call, Design and rule (fixed before the first cell; E197's, scaled to 24 variants), Deviations and disclosures, in one place, Does the default's standing hold on the six tables left in the draw? (E200, T78; pre-registered 2026-12-01 17:04 GMT-3) (+13 more)

### Community 376 - "gas_drift_h_run.py"
Cohesion: 0.14
Nodes (19): e210_queues(), on_disk(), Path, E222 (docs/tickets/imputation-protocol/109-gas-drift-standing-h.md; plan…, E210's medusa1 deal from its ``progress.log``: each queue's seed-13 cells in…, The store's host tag of every finished non-mirror arm-K parent of E190 and…, The cell's recorded K run: E210's medusa1 run for seed 13, E190's run for 42…, Whether the cell's recorded K run is on this machine's disk (gorgona8: all;… (+11 more)

### Community 377 - "_position"
Cohesion: 0.20
Nodes (10): _position(), bool_, _ColumnModel, DataFrame, float64, NDArray, Numerical columns, then one one-hot block per categorical column; NaN where…, Numerical columns, then categorical ones as vocabulary indices; NaN where… (+2 more)

### Community 378 - "imputer_prauc.py"
Cohesion: 0.20
Nodes (19): check(), check_tabpfn(), _e205_files(), e205_units(), _files(), load(), load_tabpfn(), mechanism() (+11 more)

### Community 379 - "ADR 0031: An opt-in offline hybrid output: KC and TabPFN, per column"
Cohesion: 0.40
Nodes (5): ADR 0031: An opt-in offline hybrid output: KC and TabPFN, per column, Consequences, Considered options, Context, Decision

### Community 380 - "c15_queue.sh"
Cohesion: 0.33
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, c15_queue.sh script, TZ

### Community 381 - "metric_panel_report.py"
Cohesion: 0.40
Nodes (5): main(), DataFrame, Reading of the secondary metric panel (T24; D16): where the per-kind readings…, Model minus the weak tier's best on each subset of cells, with the subsets'…, split()

### Community 382 - "run_cls_stage2_queue.sh"
Cohesion: 0.33
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_cls_stage2_queue.sh script, TZ

### Community 383 - "run_cross_machine_e94_queue.sh"
Cohesion: 0.33
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_cross_machine_e94_queue.sh script, TZ

### Community 384 - "run_cross_machine_queue.sh"
Cohesion: 0.33
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_cross_machine_queue.sh script, TZ

### Community 385 - "run_deep_baselines_queue.sh"
Cohesion: 0.33
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_deep_baselines_queue.sh script, TZ

### Community 386 - "run_gap_reliance_queue.sh"
Cohesion: 0.33
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_gap_reliance_queue.sh script, TZ

### Community 387 - "run_hybrid_selection_rules_queue.sh"
Cohesion: 0.33
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_hybrid_selection_rules_queue.sh script, TZ

### Community 388 - "run_large_batch_queue.sh"
Cohesion: 0.33
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_large_batch_queue.sh script, TZ

### Community 389 - "run_remask_queue.sh"
Cohesion: 0.33
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_remask_queue.sh script, TZ

### Community 390 - "run_spread_40nan_queue.sh"
Cohesion: 0.33
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_spread_40nan_queue.sh script, TZ

### Community 391 - "run_spread_mechanisms_queue.sh"
Cohesion: 0.33
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_spread_mechanisms_queue.sh script, TZ

### Community 392 - "run_steps_rule_queue.sh"
Cohesion: 0.33
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_steps_rule_queue.sh script, TZ

### Community 393 - "run_tabpfn_tenfold_queue.sh"
Cohesion: 0.33
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_tabpfn_tenfold_queue.sh script, TZ

### Community 394 - "off_mcar_draws.py"
Cohesion: 0.19
Nodes (19): _did(), _gain(), _ledgers(), primary(), DataFrame, Series, E193 (docs/tickets/imputation-protocol/82): does E192's call on ``kr-vs-kp``…, When the run's last fold ledger was written: a cell computed earlier did not… (+11 more)

### Community 395 - "Score baseline imputers on exactly the cells the decoder is scored on"
Cohesion: 0.25
Nodes (8): Consequences, Considered options, Context, Decision, How to compare, Outcome (2026-09-24/25 and 27: 22 five-fold runs with the change, seed 42, cosine), Score baseline imputers on exactly the cells the decoder is scored on, Status

### Community 396 - "build.py"
Cohesion: 0.50
Nodes (4): main(), Path, Build docs/reports/2026-11-15-reuniao-pesquisadores.html (page) and…, render()

### Community 398 - "Ticket 0005: Batched MLflow Metric Writes (Behavior-Preserving)"
Cohesion: 0.29
Nodes (7): Exactness standard and result, Measured speedup, Problem, Status, Tests, Ticket 0005: Batched MLflow Metric Writes (Behavior-Preserving), What changed

### Community 400 - "Does the H estimator of step 0a hold on tables its pool never saw? (E219; pre-registered 2026-12-10 12:54 GMT-3)"
Cohesion: 0.11
Nodes (19): Checks (no score), Correction (2026-12-10 14:39 GMT-3), Correction (2026-12-10 14:40 GMT-3), stamps typed by hand, Departures from the plan, Design and rule (fixed before the first cell), Does the H estimator of step 0a hold on tables its pool never saw? (E219; pre-registered 2026-12-10 12:54 GMT-3), Freeze amendment (2026-12-10 14:25 GMT-3), Gate (no score, before the read) (+11 more)

### Community 401 - "Does the forest lose on a filled table because it cannot tell a filled cell from an observed one? (E189, T66; pre-registered 2026-11-24 02:03 GMT-3)"
Cohesion: 0.09
Nodes (18): Design and rule (fixed before the first cell), Disclosures, Does the forest lose on a filled table because it cannot tell a filled cell from an observed one? (E189, T66; pre-registered 2026-11-24 02:03 GMT-3), Outcome (2026-11-24 02:38 GMT-3): no read on the core as pooled; on `kr-vs-kp` flags account for the loss; on `credit-g` the design cannot test it, What was seen before the first cell, Why, Design and rule (fixed before the first cell), Does the fill's downstream standing against the gaps left missing change off MCAR? (E192, T69; pre-registered 2026-11-29 12:28 GMT-3) (+10 more)

### Community 402 - "04-channel-probe.md"
Cohesion: 0.10
Nodes (17): Addendum (2026-11-04 18:52 GMT-3): the loss curves, read before the fix ticket (the user's request), C1's channel probe: a frozen pre-trained encoder against a frozen random one (E132; pre-registered 2026-11-04), Design (fixed before the first cell), Outcome (2026-11-04 18:34 GMT-3): content present, but small; full fine-tuning adds ten times more than pre-training leaves, Rule, fixed now, C1's fine-tuning fix: a gentler fine-tuning against S, and the probe with a converging head (E133; pre-registered 2026-11-04), Design (fixed before the first cell), Outcome (2026-11-04 19:31 GMT-3): neither arm helps; the fine-tuning side is closed (+9 more)

### Community 403 - "The EMA target at 40 and 60nan on fresh seeds (E114; pre-registered 2026-11-02 22:37 GMT-3)"
Cohesion: 0.40
Nodes (5): Design (fixed before the first cell), Measures and rule, fixed now (`cls_ema.py --study e114 --tally`, on medusa1), Outcome, The EMA target at 40 and 60nan on fresh seeds (E114; pre-registered 2026-11-02 22:37 GMT-3), The tally, unedited (`cls_ema.py --study e114 --tally`, 2026-11-03 02:14 GMT-3)

### Community 404 - "Does stopping the decode stage on a validation plateau lose anything? (pre-registered 2026-09-30)"
Cohesion: 0.25
Nodes (8): Arms (fixed before launch), Does stopping the decode stage on a validation plateau lose anything? (pre-registered 2026-09-30), Known limits, stated in advance, Measures, Operational note, 2026-09-30 14:05 GMT-3: a crash at finalisation, fixed, Outcome (2026-09-30, 16:00 GMT-3), Question, Why

### Community 405 - "Does the occlusion map hold under MNAR and MAR? (E88; pre-registered 2026-10-28)"
Cohesion: 0.50
Nodes (4): Design (fixed before the first cell), Does the occlusion map hold under MNAR and MAR? (E88; pre-registered 2026-10-28), Measures and rule, fixed now (`occlusion_map.py --study e88 --tally`), Outcome

### Community 406 - "Does a larger batch with a scaled learning rate keep M's scores? (pre-registered 2026-09-30)"
Cohesion: 0.25
Nodes (7): Arms (fixed before launch), Does a larger batch with a scaled learning rate keep M's scores? (pre-registered 2026-09-30), Known limits, stated in advance, Measures, Outcome (2026-09-30, 15:27 GMT-3), Question, Why

### Community 407 - "Does showing the gaps as [MASK] to pre-training help too? (pre-registered 2026-10-05)"
Cohesion: 0.29
Nodes (7): Design (fixed before launch), Does showing the gaps as [MASK] to pre-training help too? (pre-registered 2026-10-05), Known limits, stated in advance, Measures, Outcome (2026-10-05, 06:20 GMT-3), Running notes, Why

### Community 408 - "logged_hyperparameters"
Cohesion: 0.15
Nodes (15): ADR 0036's thesis cells: today's default on the four variants it changed, at…, train(), E132's diagnostic: S and B on the four MNAR files, seed 42, MLflow ON (leader),…, configuration(), The variant's promoted file resolved today with the arm's encoder; the recipe…, cell_dir(), check(), finished() (+7 more)

### Community 409 - "occlusion_map.py"
Cohesion: 0.18
Nodes (17): _auroc(), _block_of(), _call(), check_h(), _faithfulness(), Series, E78: which columns does the decoder fill each column from? An occlusion map,…, One fold's D: the mean over targets of (top-k error - random-k error) / base… (+9 more)

### Community 410 - "off_mcar_utility_run.py"
Cohesion: 0.18
Nodes (15): check(), first_draw(), gate(), E193: E192's run (the imputation task's default, arm ``K``) on three new gap…, The MAR variant of the pair: the variant itself, or a control's sibling of the…, E192's MAR variant at the same level., sibling(), check() (+7 more)

### Community 411 - "Does the default's standing hold on the next three tables never run? (E198, T76; pre-registered 2026-12-01 13:00 GMT-3)"
Cohesion: 0.12
Nodes (16): Addition (2026-12-01 16:10 GMT-3): the twin split for `segment` and `cmc`, beside, no call, Before the first cell (by script), Beside, no call, Design and rule (fixed before the first cell; E197's, unchanged), Does the default's standing hold on the next three tables never run? (E198, T76; pre-registered 2026-12-01 13:00 GMT-3), Machines (fixed before the first cell), Note (2026-12-01 13:36 GMT-3): launch, and medusa1's second queue, Note (2026-12-01 14:49 GMT-3): the 36 runs are done; no fallback was needed (+8 more)

### Community 412 - "mechanism_split.py"
Cohesion: 0.15
Nodes (14): call(), differences(), g2(), g2_calls(), ndarray, E156 (docs/tickets/c15-mnar-prediction/12-mechanism-split.md): A1 against A2 on…, A1 − A2 per (seed, fold), seeds in order: macro-F1 and test log loss., Gains / loses / holds within ±0.01 / no verdict, on the Nadeau–Bengio corrected… (+6 more)

### Community 413 - "TRIDENT against its baselines on `impute_score_classcond`, the score measured against the class-conditional fill (E181, T58; pre-registered 2026-11-17 14:35 GMT-3)"
Cohesion: 0.33
Nodes (5): Amendments, Design, Measures and rule (fixed now), Outcome, TRIDENT against its baselines on `impute_score_classcond`, the score measured against the class-conditional fill (E181, T58; pre-registered 2026-11-17 14:35 GMT-3)

### Community 414 - "Does the default decoder at H, the deployable readout, beat the bar, tuned or not, on the twelve new OpenML tables, on the K studies' own seeds? (E221; pre-registered 2026-12-10 17:24 GMT-3)"
Cohesion: 0.13
Nodes (15): Amendment (2026-12-10 18:19 GMT-3): eight queues, four cells a card (no score), Checks (no score), Cost, Departures from the plan, Design and rule (fixed before the first cell), Does the default decoder at H, the deployable readout, beat the bar, tuned or not, on the twelve new OpenML tables, on the K studies' own seeds? (E221; pre-registered 2026-12-10 17:24 GMT-3), Gate (no score, never blocks), Hypothesis and expectation (the lead's guess, written before the first cell) (+7 more)

### Community 415 - "Does E147's downstream picture of TRIDENT's fill against the strong imputers change under PR AUC? (E203; pre-registered 2026-12-04 20:34 GMT-3)"
Cohesion: 0.13
Nodes (15): Corrections after the Outcome, Design (fixed before the first unit), Deviations, in one place, Does E147's downstream picture of TRIDENT's fill against the strong imputers change under PR AUC? (E203; pre-registered 2026-12-04 20:34 GMT-3), Fallback, Measures and rule, fixed now (`imputer_prauc.py --tally`), Notes, Outcome (+7 more)

### Community 416 - "credit-g_80nan ranked by the induced validation gaps (pre-registered 2026-09-28)"
Cohesion: 0.29
Nodes (7): credit-g_80nan ranked by the induced validation gaps (pre-registered 2026-09-28), Design (fixed before launch), Known limits, stated in advance, Measures, Outcome (2026-09-28, study 22:11 to 22:31, retrain to 22:33), Question, Why

### Community 417 - "Overnight full-profile studies against the baseline bar (pre-registered 2026-09-28)"
Cohesion: 0.29
Nodes (7): Design (fixed before launch), Known limits, stated in advance, Measures, Outcome (2026-09-28; the queue completed at 20:10), Overnight full-profile studies against the baseline bar (pre-registered 2026-09-28), Question, Why

### Community 418 - "The induced validation objective on the other six variants (pre-registered 2026-09-28)"
Cohesion: 0.22
Nodes (7): Design (fixed before launch), Known limits, stated in advance, Measures (per variant, as in 02), Outcome (2026-09-29; stopped before the last variant), Question, The induced validation objective on the other six variants (pre-registered 2026-09-28), Why

### Community 419 - "Does normalised-target pre-training still help once the decoder gets 450 epochs? (pre-registered 2026-09-30)"
Cohesion: 0.29
Nodes (7): Arms (fixed before launch), Does normalised-target pre-training still help once the decoder gets 450 epochs? (pre-registered 2026-09-30), Known limits, stated in advance, Measures, Outcome (2026-09-30, 05:00 GMT-3), Question, Why

### Community 420 - "run_e155_chain.sh"
Cohesion: 0.80
Nodes (4): cells(), queue(), say(), run_e155_chain.sh script

### Community 421 - "run_e156_chain.sh"
Cohesion: 0.80
Nodes (4): cells(), queue(), say(), run_e156_chain.sh script

### Community 422 - "run_imputer_utility_chain.sh"
Cohesion: 0.60
Nodes (4): progress(), say(), run_imputer_utility_chain.sh script, TZ

### Community 425 - "metricskeptic_e35.py"
Cohesion: 0.83
Nodes (3): call(), parts(), run()

### Community 427 - "Where on categorical columns does the default decoder lose, on kr-vs-kp and credit-g? A descriptive read by class, cardinality and determinedness (E209; pre-registered 2026-12-06 12:46 GMT-3)"
Cohesion: 0.13
Nodes (15): Checks before the read (`--check`, no score), Correction (2026-12-06 18:09 GMT-3), Cost and its basis, Decision (2026-12-07 21:24 GMT-3), Design (fixed before the first unit), Fallback, Integrity (each unit records it; `--check` reads it, no score), Machines, lanes and threads (+7 more)

### Community 428 - "TabPFN v2 as an external foundation-model baseline (E55; pre-registered 2026-10-20)"
Cohesion: 0.29
Nodes (7): Design (fixed before the first scored cell), Launch, Measures, Outcome (2026-10-21, 03:51 GMT-3), Reading, fixed now (E48's), TabPFN v2 as an external foundation-model baseline (E55; pre-registered 2026-10-20), The code (landed with this ticket)

### Community 429 - "On the wide development table `gas-drift`, where does the imputation default stand against TabPFN v2? (E210, T67/T68 follow-up; pre-registered 2026-12-06 12:46 GMT-3)"
Cohesion: 0.13
Nodes (15): Checks before the read (`wide_tabpfn_report.py --check`, no score printed), Cost and its basis, Decision (2026-12-07 21:24 GMT-3), Design (fixed before the first cell), Fallback, Machines and lanes, Measures and rule, fixed now (`wide_tabpfn_report.py`), Note (2026-12-06 13:34 GMT-3): launch readings (+7 more)

### Community 430 - "encoder_off_mcar_h_run.py"
Cohesion: 0.20
Nodes (14): block(), cell_dir(), configuration(), finished(), Namespace, Path, E218 (ticket imputation-protocol/105, plan 2026-12-09-h-replication step 1b):…, The MCAR sibling's resolved configuration (``<base>_<level>nan``: ADR 0036's… (+6 more)

### Community 431 - "covered_flags"
Cohesion: 0.19
Nodes (15): chosen(), covered_flags(), flags(), Hit, Any, One sentinel under one target: what the read prints from. It holds no score., 0a's ``Source`` for each finished parent of a tag (and arm), one per variant…, 0a's procedure, fitted once per target on its sha-checked pool's training side,… (+7 more)

### Community 433 - "Let pre-training regress a masked cell onto its value, or onto a normalised embedding"
Cohesion: 0.33
Nodes (6): Consequences, Considered options, Context, Decision, Let pre-training regress a masked cell onto its value, or onto a normalised embedding, Status

### Community 434 - "Does the default decoder at H, the deployable readout, keep E190's standing on `gas-drift` against the bar and E210's against TabPFN v2, on E190's seeds? (E222; pre-registered 2026-12-10 19:38 GMT-3)"
Cohesion: 0.14
Nodes (14): Checks (no score), Cost, Departures from the plan, Design and rule (fixed before the first cell), Does the default decoder at H, the deployable readout, keep E190's standing on `gas-drift` against the bar and E210's against TabPFN v2, on E190's seeds? (E222; pre-registered 2026-12-10 19:38 GMT-3), Gate (no score, never blocks), Hypothesis and expectation (the lead's guess, written before the first cell), Machines, queues and schedule (2026-12-10, GMT-3) (+6 more)

### Community 435 - "01. Per-task fold-ranking contract"
Cohesion: 0.33
Nodes (5): 01. Per-task fold-ranking contract, Acceptance criteria, Comments, Goal, Seams under test

### Community 436 - "At H, is MAR's effect on the fill's standing lower on `kr-vs-kp`'s first gap draw than on its later draws? (E224; pre-registered 2026-12-11 17:46 GMT-3)"
Cohesion: 0.14
Nodes (14): At H, is MAR's effect on the fill's standing lower on `kr-vs-kp`'s first gap draw than on its later draws? (E224; pre-registered 2026-12-11 17:46 GMT-3), Checks (no score), Cost, Departures from the plan, Design and rule (fixed before the first cell), Gate (no score), Hypothesis and expectation (the lead's guess, written before the first cell), Lost cells (+6 more)

### Community 437 - "By downstream PR AUC, does the deployable hybrid close the gap to TabPFN's fill that E205 found? (E208; pre-registered 2026-12-06 12:46 GMT-3)"
Cohesion: 0.14
Nodes (14): By downstream PR AUC, does the deployable hybrid close the gap to TabPFN's fill that E205 found? (E208; pre-registered 2026-12-06 12:46 GMT-3), Checks before the read (no score), Cost and its basis (an estimate, to be replaced by the smoke), Decision (2026-12-07 21:24 GMT-3), Design (fixed before the first cell), Fallback, Measures and rule, fixed now (`hybrid_utility_prauc.py --tally`), Note (2026-12-06 13:34 GMT-3): smoke (+6 more)

### Community 438 - "Today's default on fresh seeds at 20nan (E51; pre-registered 2026-10-19)"
Cohesion: 0.33
Nodes (6): Design (fixed before the first cell), Launch, Measures, Outcome (2026-10-20, 08:13 GMT-3), Reading, fixed now, Today's default on fresh seeds at 20nan (E51; pre-registered 2026-10-19)

### Community 439 - "mfreplay_passes.py"
Cohesion: 0.23
Nodes (6): _count(), main(), make_factory(), PassCounting, Add-on to mfreplay_arms.py: stock test-pass counts per fold, and arm C.…, The stock impute's loop, verbatim, from a given starting fill.

### Community 440 - "biodeg_h_run.py"
Cohesion: 0.24
Nodes (12): cell_dir(), check_configuration(), e195_run(), finished(), Path, E217 (docs/tickets/imputation-protocol/104-biodeg-h.md; plan…, The cell's run directories that reached the cross-validation summary; a run…, E195's one run directory of the cell. (+4 more)

### Community 441 - "_rule_selftest"
Cohesion: 0.19
Nodes (13): clustered(), clustered_power(), line_call(), lower(), The largest hit count an exact 90% band on n independent runs reaches with…, Clopper-Pearson one-sided 95% lower bound of a coverage., The new tables' rule, one share per table: p̄, SE = sd / sqrt(m); refuted when…, P(the clustered rule refutes) when every run is covered independently with… (+5 more)

### Community 442 - "imputer_prauc_mnar.py"
Cohesion: 0.23
Nodes (12): check(), _files(), lanes(), load(), DataFrame, Path, E207 (imputation-protocol/94): E205's MNAR arm on fresh seeds. By downstream PR…, Both arms of a (variant, seed) pair in one lane; spambase, the dearest, first… (+4 more)

### Community 443 - "new_tables_h_report.py"
Cohesion: 0.19
Nodes (12): checks(), frames_of(), masked_bar(), DataFrame, float64, NDArray, E216's one read (docs/tickets/imputation-protocol/103-new-tables-h.md): the…, The variant's three runs, by seed; each checked to be H before anything reads… (+4 more)

### Community 444 - "prauc_tabpfn.py"
Cohesion: 0.26
Nodes (12): check(), load(), Any, DataFrame, Path, E204 (classification-step-zero/18): does TabPFN v2's classification lead over…, One row per (variant, seed, fold, arm); asserts that TabPFN's test rows and…, selftest() (+4 more)

### Community 445 - "Is the occlusion map faithful on H, the deployable model? E78's and E88's designs read at H (E228; pre-registered 2026-12-12 10:20 GMT-3)"
Cohesion: 0.17
Nodes (12): Checks (no score), Design and rule (fixed before the first cell; E78's and E88's, word for word but for the readout), Frozen until the chain logs "chain end", Hypothesis and expectation (the lead's guess, written before the first cell), Is the occlusion map faithful on H, the deployable model? E78's and E88's designs read at H (E228; pre-registered 2026-12-12 10:20 GMT-3), Machines and schedule, Notes, Outcome (2026-12-14 03:37 GMT-3): supported on both blocks (+4 more)

### Community 446 - "Does the Huber loss's absolute-error gain on `gas-drift` hold on `nomao`, the confirmation wide table, at H? (E214; pre-registered 2026-12-10 23:46 GMT-3)"
Cohesion: 0.17
Nodes (12): Checks (no score), Cost, Departures from the plan, Design and rule (fixed before the first cell), Does the Huber loss's absolute-error gain on `gas-drift` hold on `nomao`, the confirmation wide table, at H? (E214; pre-registered 2026-12-10 23:46 GMT-3), Hypothesis and expectation (the lead's guess, written before the first cell), Machines, queues and schedule (2026-12-10, GMT-3), No gate, no smoke (decided before the first cell) (+4 more)

### Community 447 - "Can the default decoder's H be predicted from the K and KC of the same run, with the table left out? (E220; pre-registered 2026-12-10 14:24 GMT-3)"
Cohesion: 0.17
Nodes (12): Can the default decoder's H be predicted from the K and KC of the same run, with the table left out? (E220; pre-registered 2026-12-10 14:24 GMT-3), Cost, Departures from the plan, Design and rule (fixed before the read), Notes, Order against the other reads, Outcome (read once 2026-12-10 14:26 GMT-3; written 2026-12-10 14:28 GMT-3): both targets not refuted, width not met at any level, no estimated column, The checks before the read (no score) (+4 more)

### Community 448 - "Does E184's sliced Wasserstein loss term lower the output's sliced score at H, the deployable readout? (E223; pre-registered 2026-12-11 15:03 GMT-3)"
Cohesion: 0.17
Nodes (12): Checks (no score), Departures from the plan, Design and rule (fixed before the first cell), Does E184's sliced Wasserstein loss term lower the output's sliced score at H, the deployable readout? (E223; pre-registered 2026-12-11 15:03 GMT-3), Gate (no score, never blocks), Hypothesis and expectation (the lead's guess, written before the first cell), Machines, queues and schedule (2026-12-11, GMT-3), Notes (+4 more)

### Community 449 - "Map: Reduced Optuna search for the imputation task"
Cohesion: 0.33
Nodes (6): Decisions so far, Destination, Map: Reduced Optuna search for the imputation task, Not yet specified, Notes, Out of scope

### Community 450 - "imputer_utility_levels.py"
Cohesion: 0.50
Nodes (3): main(), Path, E147 (ticket imputation-protocol/53; run as E149), post hoc and descriptive…

### Community 451 - "run_mimic_chain.sh"
Cohesion: 0.67
Nodes (3): say(), run_mimic_chain.sh script, TZ

### Community 452 - "run_sofa_g1_chain.sh"
Cohesion: 1.00
Nodes (3): queue(), say(), run_sofa_g1_chain.sh script

### Community 453 - "run_tabpfn_lanes.py"
Cohesion: 0.67
Nodes (3): main(), minutes(), Start E55's offline TabPFN v2 pass in GPU lanes (imputation-protocol/10),…

### Community 455 - "Experimentation log"
Cohesion: 0.67
Nodes (3): Experimentation log, Index, Template

### Community 461 - "16-categorical-deficit.md"
Cohesion: 0.15
Nodes (10): Before the ticket (disclosed), Design (fixed before the first cell), Outcome (2026-10-22, 06:33 GMT-3), Reading, fixed now (`categorical_deficit.py --tally`), Where does K lose to TabPFN on kr-vs-kp and credit-g? A per-column read (E61; pre-registered 2026-10-22), Core read (2026-11-23 23:47 GMT-3; first of two reads): calibration is ruled out as the main cause on the core; `credit-g` alone gives no robust read, Correction (2026-11-24 06:23 GMT-3; same read, no new fit), Design and rule (fixed before the first cell) (+2 more)

### Community 479 - "Is H's fill ahead of the four strong imputers by downstream PR AUC, as E203 found for K? E203's comparison on E208's H fills (E230; pre-registered 2026-12-14 01:23 GMT-3)"
Cohesion: 0.17
Nodes (12): Checks (no score), Design (fixed before the first fit), Fallback, Frozen until the read, Hypothesis and expectation (the lead's guess, written before any fit), Is H's fill ahead of the four strong imputers by downstream PR AUC, as E203 found for K? E203's comparison on E208's H fills (E230; pre-registered 2026-12-14 01:23 GMT-3), Machines and schedule, Measures and rule, fixed now (`strong_utility_h_run.py --tally`), E203's with H in TRIDENT A's place (+4 more)

### Community 482 - "macode_report.py"
Cohesion: 0.27
Nodes (11): contrast(), main(), Cells, DataFrame, ndarray, Path, Run, Pre-registered analysis of E48, MaCoDE as an external deep baseline… (+3 more)

### Community 483 - "strong_tier_overview.py"
Cohesion: 0.33
Nodes (11): _against(), _call(), _close(), _interval(), main(), population(), DataFrame, ndarray (+3 more)

### Community 484 - "02. Research: how do tabular masked-modeling transformers decode a masked cell back to a value?"
Cohesion: 0.40
Nodes (4): 02. Research: how do tabular masked-modeling transformers decode a masked cell back to a value?, Answer, Comments, Question

### Community 485 - "On fresh seeds, is MAR's effect on the fill's standing lower on `kr-vs-kp`'s first gap draw than on its later draws? (E196, T74; pre-registered 2026-11-30 22:34 GMT-3)"
Cohesion: 0.18
Nodes (11): Before the first cell (by script), Beside, no role, Design and rule (fixed before the first cell), Note (2026-12-01 00:41 GMT-3): the queues were stopped and relaunched, as stated in advance, On fresh seeds, is MAR's effect on the fill's standing lower on `kr-vs-kp`'s first gap draw than on its later draws? (E196, T74; pre-registered 2026-11-30 22:34 GMT-3), Outcome (read once 2026-12-01 08:24 GMT-3; written 2026-12-01 08:26 GMT-3), Run record, Secondary, no study-level call (each line is the rule's own label) (+3 more)

### Community 486 - "_pr_auc"
Cohesion: 0.20
Nodes (11): _line(), _mechanism(), _pooled(), _pr_auc(), Any, DataFrame, ndarray, Series (+3 more)

### Community 487 - "Reduced Optuna search for imputation: implementation tickets"
Cohesion: 0.50
Nodes (4): Global constraints (apply to every ticket), Reduced Optuna search for imputation: implementation tickets, Status vocabulary, Tickets

### Community 488 - "An imputer that models the mechanism: does not-MIWAE shrink the MNAR bias? (E72; pre-registered 2026-10-24)"
Cohesion: 0.17
Nodes (10): An imputer that models the mechanism: does not-MIWAE shrink the MNAR bias? (E72; pre-registered 2026-10-24), Design (fixed before the first cell), Launch, Measures and reading, fixed now (`vae_mnar_report.py --tally`), Outcome (2026-10-24, 05:33 GMT-3), Design (fixed before the first cell), Launch, Measures and reading, fixed now (`notmiwae_fill_report.py --tally`) (+2 more)

### Community 489 - "wide_huber_nomao_chain.sh"
Cohesion: 0.24
Nodes (9): frozen(), log(), QUEUE_RUNNER, QUEUE_STATE, QUEUE_THREADS, ready(), wide_huber_nomao_chain.sh script, TZ (+1 more)

### Community 490 - "wide_huber_nomao_chain_gorgona8.sh"
Cohesion: 0.22
Nodes (8): frozen(), log(), QUEUE_RUNNER, QUEUE_STATE, QUEUE_THREADS, wide_huber_nomao_chain_gorgona8.sh script, TZ, WIDE_HUBER_TABLE

### Community 491 - "Can the hybrid's weights be chosen without the complete table? (E82; pre-registered 2026-10-27)"
Cohesion: 0.40
Nodes (5): Can the hybrid's weights be chosen without the complete table? (E82; pre-registered 2026-10-27), Design (fixed before the first cell), Limits fixed now, Measures and reading, fixed now (`deployable_hybrid.py --tally`), Outcome (2026-10-27, 18:42 GMT-3): refuted

### Community 492 - "Does the deployable `table` hybrid hold at 20nan? (E95; pre-registered 2026-10-29)"
Cohesion: 0.50
Nodes (4): Design (fixed before the first cell), Does the deployable `table` hybrid hold at 20nan? (E95; pre-registered 2026-10-29), Measures and rule, fixed now (`hybrid_confirmation.py --study e95 --tally`), Outcome

### Community 493 - "test_backfill_search_objective_tag.py"
Cohesion: 0.31
Nodes (10): client(), fixture, MlflowClient, Stamping the search objective on Optuna runs recorded before ADR 0008., Every study before ADR 0008 ranked imputation trials by the masked validation…, Mirrors copy their source's tags (ADR 0006), so a stamped tree is re-mirrored;…, _seed_runs(), test_a_dry_run_writes_nothing_and_a_second_apply_finds_nothing() (+2 more)

### Community 494 - "04. Decoder architecture and the stage that trains it"
Cohesion: 0.40
Nodes (4): 04. Decoder architecture and the stage that trains it, Answer, Comments, Question

### Community 495 - "The deployable hybrid on the MIMIC-IV transplant variants (E163, T55; pre-registered 2026-11-08 21:08 GMT-3)"
Cohesion: 0.40
Nodes (5): Decision, Design, Measures and rule (fixed now), Outcome (read once 2026-11-09 00:09 GMT-3): supported, The deployable hybrid on the MIMIC-IV transplant variants (E163, T55; pre-registered 2026-11-08 21:08 GMT-3)

### Community 496 - "06. How are imputation runs identified in MLflow?"
Cohesion: 0.40
Nodes (4): 06. How are imputation runs identified in MLflow?, Answer, Comments, Question

### Community 497 - "07. Prototype: the human-friendly imputed-vs-actual preview"
Cohesion: 0.40
Nodes (4): 07. Prototype: the human-friendly imputed-vs-actual preview, Answer, Comments, Question

### Community 498 - "08. CLI flag and hyperparameter schema for the imputation task"
Cohesion: 0.40
Nodes (4): 08. CLI flag and hyperparameter schema for the imputation task, Answer, Comments, Question

### Community 499 - "09. How does the training package branch per task without touching classification?"
Cohesion: 0.40
Nodes (4): 09. How does the training package branch per task without touching classification?, Answer, Comments, Question

### Community 500 - "TRIDENT on 10,000 rows of `mimic-wide`: does the lead over TabPFN v2 need the other rows? (E177, T57; pre-registered 2026-11-13 08:28 GMT-3)"
Cohesion: 0.40
Nodes (5): Design, Measures and rule (fixed now), Outcome (2026-11-13 11:29 GMT-3): supported, The flag (commit 9e780d3), TRIDENT on 10,000 rows of `mimic-wide`: does the lead over TabPFN v2 need the other rows? (E177, T57; pre-registered 2026-11-13 08:28 GMT-3)

### Community 501 - "Does ADR 0018's bigger encoder at 20nan under MCAR hold at H? SMALL against BIG on fresh seeds (E231, T86; pre-registered 2026-12-14 01:23 GMT-3)"
Cohesion: 0.20
Nodes (10): Checks (no score), Design and rule (fixed before the first cell), Does ADR 0018's bigger encoder at 20nan under MCAR hold at H? SMALL against BIG on fresh seeds (E231, T86; pre-registered 2026-12-14 01:23 GMT-3), Frozen until the last cell, Hypothesis and expectation (the lead's guess, written before the first cell), Machines and schedule, Notes, Outcome (2026-12-14 04:06 GMT-3, read once on medusa1): holds (+2 more)

### Community 502 - "Where does the imputation default stand on a wide table? (E190, T67; pre-registered 2026-11-25 13:35 GMT-3)"
Cohesion: 0.20
Nodes (10): Amendment (2026-11-25 13:37 GMT-3; no cell finished), Amendment (2026-11-25 14:28 GMT-3; no cell finished, nothing read): three cells do not fit the GPU, Amendment (2026-11-25 15:47 GMT-3; no cell finished, nothing read): seed 7 in two queues, Amendment (2026-11-26 16:34 GMT-3; 12 runs done, no score read): the report's readout at 20nan, Design and rule (fixed before the first cell), Outcome (read once 2026-11-26 16:35 GMT-3; written 2026-11-26 16:37 GMT-3), Prior looks (all on seed 3131, `gas-drift_40nan`, off the store), Run (+2 more)

### Community 503 - "By downstream PR AUC, is TRIDENT's fill ahead of TabPFN's, the strong imputer E203 left out? (E205; pre-registered 2026-12-05 11:58 GMT-3)"
Cohesion: 0.20
Nodes (10): By downstream PR AUC, is TRIDENT's fill ahead of TabPFN's, the strong imputer E203 left out? (E205; pre-registered 2026-12-05 11:58 GMT-3), Corrections, Design (fixed before the first unit), Fallback, Measures and rule, fixed now (`imputer_prauc.py --tally-tabpfn`), Notes, Notes after the Outcome, Outcome (written 2026-12-05 12:42 GMT-3) (+2 more)

### Community 504 - "01. The held set and the ranges"
Cohesion: 0.50
Nodes (4): 01. The held set and the ranges, Answer, Comments, Question

### Community 505 - "02. The search objective is scored on the validation split"
Cohesion: 0.50
Nodes (4): 02. The search objective is scored on the validation split, Answer, Comments, Question

### Community 506 - "03. Study protocol: datasets, variants, budget, schedule, seed"
Cohesion: 0.50
Nodes (4): 03. Study protocol: datasets, variants, budget, schedule, seed, Answer, Comments, Question

### Community 507 - "04. Where a promoted configuration lives and how a run finds it"
Cohesion: 0.50
Nodes (4): 04. Where a promoted configuration lives and how a run finds it, Answer, Comments, Question

### Community 508 - "05. The search-space profile flag and its record"
Cohesion: 0.50
Nodes (4): 05. The search-space profile flag and its record, Answer, Comments, Question

### Community 509 - "06. Checking the reduction and proving the tuning helped"
Cohesion: 0.50
Nodes (4): 06. Checking the reduction and proving the tuning helped, Answer, Comments, Question

### Community 510 - "07. Task: repair the imputation Optuna path and prove it with a two-trial study"
Cohesion: 0.50
Nodes (4): 07. Task: repair the imputation Optuna path and prove it with a two-trial study, Answer, Comments, Question

### Community 511 - "Under MNAR, by downstream PR AUC, is TRIDENT's fill ahead of TabPFN's on fresh seeds? (E207; pre-registered 2026-12-05 17:48 GMT-3)"
Cohesion: 0.20
Nodes (10): Decision (2026-12-07 21:24 GMT-3), Design (fixed before the first cell), Fallback, Measures and rule, fixed now (`imputer_prauc_mnar.py --tally`), Notes, Notes after the Outcome, Outcome (written 2026-12-06 01:31 GMT-3), Smoke cells (scratch directory `/scratch/diogoneiss/e207-smoke`, seed 42, arm A, no PR AUC) (+2 more)

### Community 512 - "c1_run.py"
Cohesion: 0.36
Nodes (9): cell_dir(), cut(), done(), home(), Path, C1's cells (docs/plans/2026-11-04-c1-split.md; tickets docs/tickets/c1-split/),…, The machine a (variant, seed) pair's arms run on (ADR 0035): the one its…, todo() (+1 more)

### Community 513 - "opt.py"
Cohesion: 0.11
Nodes (18): log_param_importances(), ObjectiveFunctionWrapper, promote_best_configuration(), Path, Wrapper class for the Optuna objective function to maintain state, Save the best parameters found so far, inside the study's own directory. The…, Publish a study's winning configuration where the task's runs will find it. The…, Rank the knobs the study sampled and record the ranking on the study parent.… (+10 more)

### Community 514 - "mimic_wide_steps_h_chain.sh"
Cohesion: 0.24
Nodes (8): frozen(), log(), QUEUE_RUNNER, QUEUE_STATE, QUEUE_THREADS, mimic_wide_steps_h_chain.sh script, TRIDENT_DATASETS_ROOT, TZ

### Community 515 - "imputation-decoder/map.md"
Cohesion: 0.33
Nodes (4): Global constraints (apply to every ticket), Imputation decoder task: implementation tickets, Status vocabulary, Tickets

### Community 516 - "Path"
Cohesion: 0.22
Nodes (9): E228 moved to medusa1 (docs/tickets/imputation-interpretability/07-occlusion-…, use(), Path, E88's cells: E84's 12 shifted variants at 60nan, at E84's seeds; 10 and 5 of 12…, E228's blocks at H: "a" E78's 40nan cells, "b" E88's shifted cells, each with…, E85's cells: the ten tables at 20nan and 80nan, each at the seed set its…, _use_grid(), _use_h() (+1 more)

### Community 517 - "off_mcar_contrast_h_chain.sh"
Cohesion: 0.29
Nodes (8): frozen(), log(), QUEUE_RUNNER, QUEUE_STATE, QUEUE_THREADS, off_mcar_contrast_h_chain.sh script, tracked(), TZ

### Community 518 - "Does TRIDENT still lead MLP and SAINT at 40–80nan when classification is scored by PR AUC? (E202; pre-registered 2026-12-04 19:49 GMT-3)"
Cohesion: 0.22
Nodes (9): Corrections, Design (fixed before the first cell), Does TRIDENT still lead MLP and SAINT at 40–80nan when classification is scored by PR AUC? (E202; pre-registered 2026-12-04 19:49 GMT-3), Fallback, Measures and rule, fixed now (`prauc_classification.py --tally`), Notes, Outcome (written 2026-12-05 09:31 GMT-3), Smoke runs (2026-12-04 19:25 GMT-3, scratch directory, no score printed) (+1 more)

### Community 519 - "Does TabPFN v2 still lead TRIDENT's classification when scored by PR AUC, on E202's folds? (E204; pre-registered 2026-12-05 11:58 GMT-3)"
Cohesion: 0.22
Nodes (9): Corrections, Design (fixed before the first cell), Does TabPFN v2 still lead TRIDENT's classification when scored by PR AUC, on E202's folds? (E204; pre-registered 2026-12-05 11:58 GMT-3), Fallback, Measures and rule, fixed now (`prauc_tabpfn.py --tally`), Notes, Outcome (written 2026-12-05 12:45 GMT-3), Smoke run (2026-12-05 about 11:35 GMT-3, scratch directory, no score printed) (+1 more)

### Community 520 - "Does the bigger encoder's gain off MCAR on pendigits and letter hold on H, the deployable readout? (E218; pre-registered 2026-12-09 18:43 GMT-3)"
Cohesion: 0.22
Nodes (9): Design and rule (fixed before the first cell), Does the bigger encoder's gain off MCAR on pendigits and letter hold on H, the deployable readout? (E218; pre-registered 2026-12-09 18:43 GMT-3), Machines and projection, Note (2026-12-10 16:49 GMT-3): the cost stop rule, applied from the progress logs (times only), Notes, Outcome (read once 2026-12-10 16:46 GMT-3; written 2026-12-10 16:49 GMT-3): all four calls hold, Smoke (with the launch), The two original studies, as established on 2026-12-09 (+1 more)

### Community 521 - "Can fewer or better-fed choices close the deployable hybrid's gap to TabPFN? (E89; pre-registered 2026-10-28)"
Cohesion: 0.50
Nodes (4): Can fewer or better-fed choices close the deployable hybrid's gap to TabPFN? (E89; pre-registered 2026-10-28), Design (fixed before the first lane), Measures and rule, fixed now (`hybrid_selection_rules.py --tally`), Outcome

### Community 522 - "Does the deployable hybrid's `table` rule hold on fresh seeds, and where it is not needed? (E90, E91; pre-registered 2026-10-28)"
Cohesion: 0.50
Nodes (4): Design (fixed before the queues), Does the deployable hybrid's `table` rule hold on fresh seeds, and where it is not needed? (E90, E91; pre-registered 2026-10-28), Measures and rule, fixed now (`hybrid_confirmation.py --study <e90|e91> --tally`), Outcome

### Community 523 - "Does the deployable `table` hybrid hold under MNAR and MAR? (E93; pre-registered 2026-10-29)"
Cohesion: 0.40
Nodes (4): Design (fixed before the queues), Does the deployable `table` hybrid hold under MNAR and MAR? (E93; pre-registered 2026-10-29), Measures and rule, fixed now (`hybrid_confirmation.py --study e93 --tally`), Outcome

### Community 524 - "Which score orders imputers as a classifier does, across TRIDENT, the strong baselines and three mechanisms? (E147, a pilot; pre-registered 2026-11-05 as E149)"
Cohesion: 0.50
Nodes (4): Amendment (2026-11-05, 22:40 GMT-3), Design and rule (fixed before the first fit), Outcome (2026-11-06, 06:27 GMT-3; 60 of 60 cells and 396 of 396 files, none failed), Which score orders imputers as a classifier does, across TRIDENT, the strong baselines and three mechanisms? (E147, a pilot; pre-registered 2026-11-05 as E149)

### Community 525 - "Do H's and TabPFN v2's fills hold on a distributional score that sees the rows (E182's sliced Wasserstein)? (E226; pre-registered 2026-12-12 00:38 GMT-3)"
Cohesion: 0.22
Nodes (9): Checks (no score), Design and rule (fixed before the read), Do H's and TabPFN v2's fills hold on a distributional score that sees the rows (E182's sliced Wasserstein)? (E226; pre-registered 2026-12-12 00:38 GMT-3), Hypothesis and expectation (the lead's guess, written before the read), Machines and schedule, Notes, Outcome (read once 2026-12-12 00:38 to 00:55 GMT-3; written 2026-12-12 00:58 GMT-3): Primary 1 mixed, Primary 2 supported, What is already seen (no score was read for this ticket) (+1 more)

### Community 526 - "Does H's fill help a downstream forest more than leaving the gaps, and does E186's split by table hold at H? (E227; pre-registered 2026-12-12 09:12 GMT-3)"
Cohesion: 0.22
Nodes (9): Checks (no score), Design and rule (fixed before any fit), Does H's fill help a downstream forest more than leaving the gaps, and does E186's split by table hold at H? (E227; pre-registered 2026-12-12 09:12 GMT-3), Hypothesis and expectation (the lead's guess, written before any fit), Machines and schedule, Notes, Outcome (2026-12-12 10:03 GMT-3): call 1 no difference, call 2 holds, What is already seen (no score was read for this ticket) (+1 more)

### Community 527 - "Do the large-table defaults hold at H under MCAR? E104's, E116's and E109's trainings read again at the deployable readout (E229; pre-registered 2026-12-12 10:48 GMT-3)"
Cohesion: 0.22
Nodes (9): Checks (no score), Design and rule (fixed before the first cell), Do the large-table defaults hold at H under MCAR? E104's, E116's and E109's trainings read again at the deployable readout (E229; pre-registered 2026-12-12 10:48 GMT-3), Frozen until both machines' chains end, Hypothesis and expectation (the lead's guess, written before the first cell), Machines and schedule, Notes, What is already seen (no score of this study was read) (+1 more)

### Community 528 - "H against missForest on E44's confirmation set, the half of step 0b's confirmation block that is on this disk (E232, T86; pre-registered 2026-12-14 01:23 GMT-3)"
Cohesion: 0.22
Nodes (9): Checks (no score), H against missForest on E44's confirmation set, the half of step 0b's confirmation block that is on this disk (E232, T86; pre-registered 2026-12-14 01:23 GMT-3), Hypothesis and expectation (the agent's guess, written before the read), Machines and schedule, Measures and decision rule (fixed before the read), Notes, Outcome (2026-12-14 01:24 GMT-3, read once on medusa1): some calls differ from K's, What is already seen (no score of this study was read) (+1 more)

### Community 529 - "83 · E194: does E192's `kr-vs-kp` call repeat on its own gap draw under E193's seeds?"
Cohesion: 0.22
Nodes (9): 83 · E194: does E192's `kr-vs-kp` call repeat on its own gap draw under E193's seeds?, Design and rule, Outcome (read once 2026-11-30 12:49 GMT-3; written 2026-11-30 12:52 GMT-3), Prior looks, Run, Run record, The read, unedited, What this does not say (+1 more)

### Community 530 - "Does the default's standing on `biodeg` hold against the tuned bar? (E199, T77; pre-registered 2026-12-01 13:00 GMT-3)"
Cohesion: 0.22
Nodes (9): Before the tuned bar (by script), Design and rule (fixed before the tuned bar is computed), Does the default's standing on `biodeg` hold against the tuned bar? (E199, T77; pre-registered 2026-12-01 13:00 GMT-3), Outcome (read once 2026-12-01 14:28 GMT-3; written 2026-12-01 14:29 GMT-3), Prior looks (what is already seen), Run record, The read, unedited, What this does not say (+1 more)

### Community 531 - "Does the by-table split of E186 and E187 (fill or leave the gaps) hold when scored by PR AUC? (E206; pre-registered 2026-12-05 14:49 GMT-3)"
Cohesion: 0.22
Nodes (9): Decision (2026-12-07 21:24 GMT-3), Design (fixed before the first cell), Does the by-table split of E186 and E187 (fill or leave the gaps) hold when scored by PR AUC? (E206; pre-registered 2026-12-05 14:49 GMT-3), Fallback, Measures and rule, fixed now (`--tally`), Notes, Outcome (written 2026-12-05 16:12 GMT-3), Smoke and dry run (2026-12-05, before this commit) (+1 more)

### Community 532 - "Do E201's losses of the deployable hybrid to TabPFN on categorical tables repeat on fresh seeds? (E211; pre-registered 2026-12-07 21:56 GMT-3)"
Cohesion: 0.22
Nodes (9): Correction (2026-12-08 01:11 GMT-3) to the Outcome of 01:09 and its log, Index and TASKS lines (commit message left as pushed), Decision (2026-12-08 08:45 GMT-3), Design and rule (fixed before the first cell), Do E201's losses of the deployable hybrid to TabPFN on categorical tables repeat on fresh seeds? (E211; pre-registered 2026-12-07 21:56 GMT-3), Machine and cost (fixed before the first cell), Note (2026-12-07 22:53 GMT-3): smoke passed, full study launched, Note (2026-12-08 01:04 GMT-3): all 48 units done; checks before the read (no score), Outcome (2026-12-08 01:09 GMT-3): repeats (4 of 12 worse than TabPFN, none worse than H) (+1 more)

### Community 533 - "At H, is the 10,000-row decoder's loss on `mimic-wide` still rows, not steps? E180's three arms read at the deployable readout (E225; pre-registered 2026-12-11 23:48 GMT-3)"
Cohesion: 0.22
Nodes (9): At H, is the 10,000-row decoder's loss on `mimic-wide` still rows, not steps? E180's three arms read at the deployable readout (E225; pre-registered 2026-12-11 23:48 GMT-3), Checks (no score), Design and rule (fixed before the first cell), Hypothesis and expectation (the lead's guess, written before the first cell), Machines, queues and schedule (2026-12-11 and 12, GMT-3), Notes, Outcome (2026-12-12 05:05 GMT-3): refuted, at H too the loss is rows, What is already seen (no score was read for this ticket) (+1 more)

### Community 534 - "gas_drift_h_chain.sh"
Cohesion: 0.28
Nodes (7): frozen(), log(), QUEUE_RUNNER, QUEUE_STATE, QUEUE_THREADS, gas_drift_h_chain.sh script, TZ

### Community 535 - "gas_drift_h_chain_gorgona8.sh"
Cohesion: 0.28
Nodes (7): frozen(), log(), QUEUE_RUNNER, QUEUE_STATE, QUEUE_THREADS, gas_drift_h_chain_gorgona8.sh script, TZ

### Community 536 - "h_sentinel_chain.sh"
Cohesion: 0.28
Nodes (7): frozen(), log(), QUEUE_RUNNER, QUEUE_STATE, QUEUE_THREADS, h_sentinel_chain.sh script, TZ

### Community 537 - "new_tables_k_seeds_h_chain.sh"
Cohesion: 0.28
Nodes (7): frozen(), log(), QUEUE_RUNNER, QUEUE_STATE, QUEUE_THREADS, new_tables_k_seeds_h_chain.sh script, TZ

### Community 538 - "sliced_loss_h_chain.sh"
Cohesion: 0.28
Nodes (7): frozen(), log(), QUEUE_RUNNER, QUEUE_STATE, QUEUE_THREADS, sliced_loss_h_chain.sh script, TZ

### Community 539 - "wide_huber_run.py"
Cohesion: 0.39
Nodes (8): cell_dir(), finished(), Path, E212 (docs/tickets/imputation-protocol/99-wide-huber.md): the imputation…, A run that died leaves no cross-validation summary., selftest(), todo(), train()

### Community 540 - "Add missForest, with random forests and with LightGBM, to the baseline imputers"
Cohesion: 0.25
Nodes (8): Add missForest, with random forests and with LightGBM, to the baseline imputers, Bias, Consequences, Considered options, Context, Decision, Outcome, Status

### Community 541 - "Ticket 0004: Exact original units in the imputation preview"
Cohesion: 0.25
Nodes (7): Acceptance, Constraints, Decisions, Explicitly not in this ticket, Outcome, The reframing, Ticket 0004: Exact original units in the imputation preview

### Community 542 - "Does the default's standing on `biodeg` against the bar, tuned or not, hold on H, the deployable readout? (E217; pre-registered 2026-12-09 18:43 GMT-3)"
Cohesion: 0.25
Nodes (8): Design and rule (fixed before the first cell), Does the default's standing on `biodeg` against the bar, tuned or not, hold on H, the deployable readout? (E217; pre-registered 2026-12-09 18:43 GMT-3), Machines and cost, Notes, Outcome (read once 2026-12-10 16:42 GMT-3; written 2026-12-10 16:44 GMT-3): E195's rule supported, E199's rule mixed, Smoke (before the launch), What the two original studies are (established 2026-12-09, from the tickets, the files and the store), What this study is and is not (disclosures)

### Community 543 - "ReMasker with the paper's re-mask count (E158, T53; pre-registered 2026-11-07 08:15 GMT-3)"
Cohesion: 0.25
Nodes (7): Design (fixed now, E157's in all else), Limits, stated now, Measures and reading (E157's, fixed now), Outcome (2026-11-07 11:42 GMT-3): K better than ReMasker on 9 of 9; ReMasker better than the strong tier's best on 2 of 9, so an external deep baseline only. The paper's rule removes E157's collapse at 80nan, ReMasker with the paper's re-mask count (E158, T53; pre-registered 2026-11-07 08:15 GMT-3), The change (`src/training/remasker.py`, `remask="paper"`; the default stays E157's `reference`), The thesis sentence (accepted 2026-11-07 12:00 GMT-3)

### Community 544 - "Does the default's standing hold on tables never run? (E197, T75; pre-registered 2026-11-30 22:37 GMT-3)"
Cohesion: 0.25
Nodes (8): Design and rule (fixed before the first cell), Does the default's standing hold on tables never run? (E197, T75; pre-registered 2026-11-30 22:37 GMT-3), Note (2026-12-01 00:41 GMT-3): the tuned bar's lanes restarted with OpenMP capped at four threads, Note (2026-12-01 02:30 GMT-3): the first read attempt crashed in its summary line; the reader's count is fixed before the read, Outcome (read 2026-12-01 02:30 GMT-3, written 2026-12-01 02:33 GMT-3): refuted, Selection record (2026-11-30 22:40 GMT-3, before the first cell), The selection rule (fixed before any table's metadata is fetched), Why

### Community 545 - "large_tables_h_chain.sh"
Cohesion: 0.43
Nodes (6): data(), frozen(), log(), large_tables_h_chain.sh script, tracked(), TZ

### Community 546 - "Use a bigger encoder for imputation on pendigits_20nan and letter_20nan"
Cohesion: 0.29
Nodes (7): Consequences, Context, Decision, Status, Use a bigger encoder for imputation on pendigits_20nan and letter_20nan, Verification, Verification of decision 4 (2026-11-03 23:05 GMT-3)

### Community 547 - "Does a deeper, wider or normed encoder impute better? A screening (pre-registered 2026-10-05)"
Cohesion: 0.29
Nodes (7): Design (fixed before launch), Does a deeper, wider or normed encoder impute better? A screening (pre-registered 2026-10-05), Known limits, stated in advance, Measures, Outcome (2026-10-06, 00:50 GMT-3), Running notes, Why

### Community 548 - "Do batched decoder heads change anything but the training draw? (pre-registered 2026-09-30)"
Cohesion: 0.29
Nodes (7): Arms (fixed before launch), Do batched decoder heads change anything but the training draw? (pre-registered 2026-09-30), Known limits, stated in advance, Measures, Outcome (2026-10-01, 00:08 GMT-3), Question, Why

### Community 549 - "Does the default's standing on a wide table repeat on `nomao`? (E191, T68; pre-registered 2026-11-27 00:25 GMT-3)"
Cohesion: 0.29
Nodes (7): Design and rule (fixed before the first cell), Does the default's standing on a wide table repeat on `nomao`? (E191, T68; pre-registered 2026-11-27 00:25 GMT-3), Outcome (read once 2026-11-29 00:51 GMT-3; written 2026-11-29 00:57 GMT-3), Post hoc, after the read (not registered; descriptive), Prior looks, Run, Why

### Community 550 - "Keep gorgona8's store on its SSD, copied to its hard disk every ten minutes"
Cohesion: 0.33
Nodes (6): Consequences, Context, Decision, How to use, Keep gorgona8's store on its SSD, copied to its hard disk every ten minutes, Status

### Community 551 - "The deep baselines at 00 and 20nan, descriptive (E107; pre-registered 2026-11-01 09:22 GMT-3)"
Cohesion: 0.33
Nodes (5): Design (fixed before the first cell), Measures (`deep_baselines.py --study e107 --tally`), Outcome, The deep baselines at 00 and 20nan, descriptive (E107; pre-registered 2026-11-01 09:22 GMT-3), The tally, unedited (`deep_baselines.py --study e107 --tally`, 2026-11-01 16:15 GMT-3)

### Community 552 - "E99 on fresh seeds: TRIDENT against MLP and SAINT at 40–80nan (E111; pre-registered 2026-11-02 00:01 GMT-3)"
Cohesion: 0.33
Nodes (5): Design (fixed before the first cell), E99 on fresh seeds: TRIDENT against MLP and SAINT at 40–80nan (E111; pre-registered 2026-11-02 00:01 GMT-3), Measures and rule, fixed now (`deep_baselines.py --study e111 --tally`), Outcome, The tally, unedited (`deep_baselines.py --study e111 --tally`, 2026-11-02 05:04 GMT-3)

### Community 553 - "Where does the deployable hybrid lose to TabPFN: the validation pick, the rule's objective, or neither? (E213; pre-registered 2026-12-08 17:26 GMT-3)"
Cohesion: 0.33
Nodes (6): Correction (2026-12-08 18:24 GMT-3), Notes, Outcome (2026-12-08 18:21 GMT-3; read once at 18:19 GMT-3, 142ff3e, exit 0, stderr empty), What it measures (fixed before the read), What this is and is not (disclosures), Where does the deployable hybrid lose to TabPFN: the validation pick, the rule's objective, or neither? (E213; pre-registered 2026-12-08 17:26 GMT-3)

### Community 554 - "Does the Huber loss's absolute-error gain on `gas-drift` hold on H, the deployable readout? (E215; pre-registered 2026-12-09 15:25 GMT-3)"
Cohesion: 0.33
Nodes (6): Design and rule (fixed before the first cell), Does the Huber loss's absolute-error gain on `gas-drift` hold on H, the deployable readout? (E215; pre-registered 2026-12-09 15:25 GMT-3), Notes, Outcome (read once 2026-12-10 14:35 GMT-3; written 2026-12-10 14:38 GMT-3): supported, Smoke (with the launch), What this study is and is not (disclosures)

### Community 555 - "Does the default decoder at H, the deployable readout, beat the bar, tuned or not, on the twelve new OpenML tables? (E216; pre-registered 2026-12-09 15:39 GMT-3)"
Cohesion: 0.33
Nodes (6): Cost, Design and rule (fixed before the first tuned-bar file), Does the default decoder at H, the deployable readout, beat the bar, tuned or not, on the twelve new OpenML tables? (E216; pre-registered 2026-12-09 15:39 GMT-3), Notes, Outcome (read once 2026-12-10 11:39 GMT-3; written 2026-12-10 12:57 GMT-3), What this study is and is not (disclosures)

### Community 556 - "run_occlusion_h_medusa_queue.sh"
Cohesion: 0.33
Nodes (5): MKL_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_occlusion_h_medusa_queue.sh script, TZ

### Community 557 - "directions"
Cohesion: 0.40
Nodes (6): directions(), float64, NDArray, ``count`` unit vectors, the same for every imputer of the fold., The sliced 1-Wasserstein distance between two sets of as many rows: over the…, sliced()

### Community 558 - "pendigits at batch 1024 with the learning rates x4, and a longer decode (E101, T11; pre-registered 2026-10-30 20:31 GMT-3)"
Cohesion: 0.40
Nodes (5): Design (fixed before the first cell), Measures and rule, fixed now (`large_batch.py --tally`), Outcome, pendigits at batch 1024 with the learning rates x4, and a longer decode (E101, T11; pre-registered 2026-10-30 20:31 GMT-3), The tally, unedited (`large_batch.py --tally`, 2026-10-30 23:13 GMT-3)

### Community 559 - "pendigits' large batch and longer decode on fresh seeds (E102; pre-registered 2026-10-30 23:14 GMT-3)"
Cohesion: 0.40
Nodes (5): Design (fixed before the first cell), Measures and rule, fixed now (`large_batch.py --study e102 --tally`), Outcome, pendigits' large batch and longer decode on fresh seeds (E102; pre-registered 2026-10-30 23:14 GMT-3), The tally, unedited (`large_batch.py --study e102 --tally`, 2026-10-31 01:09 GMT-3)

### Community 560 - "The large batch and longer decode on letter and electricity (E103; pre-registered 2026-10-31 00:17 GMT-3)"
Cohesion: 0.40
Nodes (5): Design (fixed before the first cell), Measures and rule, fixed now (`large_batch.py --study e103 --tally`), Outcome, The large batch and longer decode on letter and electricity (E103; pre-registered 2026-10-31 00:17 GMT-3), The tally, unedited (`large_batch.py --study e103 --tally`, 2026-10-31 07:36 GMT-3)

### Community 561 - "The large batch where it helped: pendigits and letter at 20 and 40nan, on fresh seeds (E104; pre-registered 2026-10-31 10:14 GMT-3)"
Cohesion: 0.40
Nodes (5): Design (fixed before the first cell), Measures and rule, fixed now (`large_batch.py --study e104 --tally`), Outcome, The large batch where it helped: pendigits and letter at 20 and 40nan, on fresh seeds (E104; pre-registered 2026-10-31 10:14 GMT-3), The tally, unedited (`large_batch.py --study e104 --tally`, 2026-10-31 12:58 GMT-3)

### Community 562 - "The large batch on pendigits_60nan, on fresh seeds (E109; pre-registered 2026-11-01 22:16 GMT-3)"
Cohesion: 0.40
Nodes (5): Design (fixed before the first cell), Measures and rule, fixed now (`large_batch.py --study e109 --tally`), Outcome, The large batch on pendigits_60nan, on fresh seeds (E109; pre-registered 2026-11-01 22:16 GMT-3), The tally, unedited (`large_batch.py --study e109 --tally`, 2026-11-01 22:42 GMT-3)

### Community 563 - "The bigger encoder on pendigits and letter at 40 and 60nan, on today's defaults (E113, T32; pre-registered 2026-11-02 17:22 GMT-3)"
Cohesion: 0.40
Nodes (5): Design (fixed before the first cell), Measures and rule, fixed now (`large_batch.py --study e113 --tally`), Outcome, The bigger encoder on pendigits and letter at 40 and 60nan, on today's defaults (E113, T32; pre-registered 2026-11-02 17:22 GMT-3), The tally, unedited (`large_batch.py --study e113 --tally`, 2026-11-03 01:44 GMT-3)

### Community 564 - "The bigger encoder on pendigits and letter at 40–60nan, on fresh seeds (E116; pre-registered 2026-11-03 01:45 GMT-3)"
Cohesion: 0.40
Nodes (5): Design (fixed before the first cell), Measures and rule, fixed now (`large_batch.py --study e116 --tally`), Outcome, The bigger encoder on pendigits and letter at 40–60nan, on fresh seeds (E116; pre-registered 2026-11-03 01:45 GMT-3), The tally, unedited (`large_batch.py --study e116 --tally`, 2026-11-03 04:37 GMT-3)

### Community 565 - "48-bigger-encoder-80nan.md"
Cohesion: 0.40
Nodes (4): Design, measures and rule (fixed before the first cell), Outcome, The bigger encoder at 80nan on pendigits and letter (E117; pre-registered 2026-11-03 04:38 GMT-3), The tally, unedited (`large_batch.py --study e117 --tally`, 2026-11-03 06:09 GMT-3)

### Community 566 - "The deployable hybrid with missForest where TRIDENT trails it (E162, T54; pre-registered 2026-11-08 11:01 GMT-3)"
Cohesion: 0.40
Nodes (5): Design, Measures and rule (fixed now), Outcome (2026-11-08 11:46 GMT-3), Printout (unedited), The deployable hybrid with missForest where TRIDENT trails it (E162, T54; pre-registered 2026-11-08 11:01 GMT-3)

### Community 567 - "The cross-fit side pick on the other 26 variants (E169, T54; pre-registered 2026-11-09 19:17 GMT-3)"
Cohesion: 0.40
Nodes (5): Amendment, Design, Measures and rules (fixed now), Outcome (read once 2026-11-10 12:41 GMT-3: mixed; written 2026-11-10 12:44 GMT-3), The cross-fit side pick on the other 26 variants (E169, T54; pre-registered 2026-11-09 19:17 GMT-3)

### Community 568 - "K and S on fresh seeds: does E186's downstream reading repeat? (E187, T64; pre-registered 2026-11-22 17:27 GMT-3)"
Cohesion: 0.40
Nodes (5): Amendment (2026-11-22 17:47 GMT-3): the reads' script, before any of this study's ledgers is scored, Design and rule (fixed before the first cell), K and S on fresh seeds: does E186's downstream reading repeat? (E187, T64; pre-registered 2026-11-22 17:27 GMT-3), Note (2026-12-05 16:12 GMT-3): rescored by PR AUC in E206, Outcome (2026-11-23 19:13 GMT-3): the downstream gain of S over K is not replicated; the by-table split is; the selector's `sw_score` gain is

### Community 569 - "Does the default's standing against the bar hold on `biodeg`, the confirmation table, on fresh seeds? (E195, T73; pre-registered 2026-11-30 22:29 GMT-3)"
Cohesion: 0.40
Nodes (5): Design and rule (fixed before the first cell), Does the default's standing against the bar hold on `biodeg`, the confirmation table, on fresh seeds? (E195, T73; pre-registered 2026-11-30 22:29 GMT-3), Outcome (read 2026-12-01 00:38 GMT-3, written 2026-12-01 00:40 GMT-3): supported, Resolved configuration (by script, before the first cell), Why

### Community 570 - "03. What is the imputation ground truth, and on which cells is error scored?"
Cohesion: 0.40
Nodes (4): 03. What is the imputation ground truth, and on which cells is error scored?, Answer, Comments, Question

### Community 571 - "05. Loss, error metrics and the imputation fold-ranking metric"
Cohesion: 0.40
Nodes (4): 05. Loss, error metrics and the imputation fold-ranking metric, Answer, Comments, Question

### Community 572 - "11. Multi-rate evaluation: across runs or within one run?"
Cohesion: 0.40
Nodes (4): 11. Multi-rate evaluation: across runs or within one run?, Answer, Comments, Question

### Community 573 - "12. Should the [NULL] path be scored as a diagnostic?"
Cohesion: 0.40
Nodes (4): 12. Should the [NULL] path be scored as a diagnostic?, Answer, Comments, Question

### Community 574 - "13-optuna-for-imputation.md"
Cohesion: 0.40
Nodes (4): 13. Optuna for the imputation task, Answer, Comments, Question

### Community 575 - "14. A regression fixture for the imputation task"
Cohesion: 0.40
Nodes (4): 14. A regression fixture for the imputation task, Answer, Comments, Question

### Community 576 - "h_overnight_chain.sh"
Cohesion: 0.60
Nodes (4): late(), log(), h_overnight_chain.sh script, TZ

### Community 577 - "A cross-fit side pick (E168, T54; pre-registered 2026-11-09 00:57 GMT-3)"
Cohesion: 0.50
Nodes (4): A cross-fit side pick (E168, T54; pre-registered 2026-11-09 00:57 GMT-3), Development reading (read once 2026-11-09 01:02 GMT-3, descriptive), Primary reading (read once 2026-11-09 19:01 GMT-3: supported; written 2026-11-09 19:20 GMT-3), Readings (fixed now)

### Community 578 - "Outcome"
Cohesion: 0.50
Nodes (4): A sliced Wasserstein term in the decode loss: do fills trained on the rows' joint distribution score better on it? (E184, T61; pre-registered 2026-11-19 18:18 GMT-3), Core read, S against LS (2026-11-20 05:36 GMT-3): mixed, Final read, both batches (2026-11-20 13:52 GMT-3): mixed, no default change, Outcome

### Community 579 - "Outcome"
Cohesion: 0.50
Nodes (4): Core read, S against LS (2026-11-21 18:22 GMT-3): mixed, E184's sliced Wasserstein loss term on the eight larger MCAR variants (E185, T62; pre-registered 2026-11-20 19:10 GMT-3), Final read, both batches (2026-11-22 08:48 GMT-3): mixed, no default change, Outcome

### Community 580 - "A three-way downstream classification: gaps left missing, the default fills, the fills chosen by `sw_score` (E186, T63; pre-registered 2026-11-22 14:38 GMT-3)"
Cohesion: 0.50
Nodes (4): A three-way downstream classification: gaps left missing, the default fills, the fills chosen by `sw_score` (E186, T63; pre-registered 2026-11-22 14:38 GMT-3), Design and rule (fixed before the first cell), Note (2026-12-05 16:12 GMT-3): rescored by PR AUC in E206, Outcome (2026-11-22 14:54 GMT-3): S by the rule, small and fragile; whether filling helps a forest depends on the table

### Community 581 - "The cross-fit side pick on the MIMIC-IV transplant variants (E171, T55; pre-registered 2026-11-09 21:18 GMT-3)"
Cohesion: 0.50
Nodes (4): Design, Measures and rule (fixed now), Outcome (read once 2026-11-10 04:00 GMT-3: mixed; written 2026-11-10 04:02 GMT-3), The cross-fit side pick on the MIMIC-IV transplant variants (E171, T55; pre-registered 2026-11-09 21:18 GMT-3)

### Community 582 - "08. Record the design: ADR 0005 and the implementation plan"
Cohesion: 0.50
Nodes (4): 08. Record the design: ADR 0005 and the implementation plan, Answer, Comments, Question

## Ambiguous Edges - Review These
- `src/training Package` → `TRIDENT README`  [AMBIGUOUS]
  README.md · relation: conceptually_related_to
- `kr-vs-kp Categorical Columns` → `TRIDENT README`  [AMBIGUOUS]
  README.md · relation: conceptually_related_to

## Knowledge Gaps
- **2693 isolated node(s):** `tables_manifest.sh script`, `info`, `trident`, `c15_chain4.sh script`, `c15_queue.sh script` (+2688 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 5023 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **43 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **What is the exact relationship between `src/training Package` and `TRIDENT README`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `kr-vs-kp Categorical Columns` and `TRIDENT README`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **Why does `build_folds()` connect `DatasetSpec` to `pretrain_probe.py`, `backfill_baseline_imputers.py`, `as_category_strings`, `Counter`, `stage4_gbdt.py`, `deep_baselines.py`, `fold_table`, `joint_draws.py`, `decoding.py`, `categorical_strata.py`, `strong_utility_h_run.py`, `c15_stage0.py`, `imputation_baselines.py`, `prauc_tabpfn.py`, `prauc_classification.py`, `deployable_hybrid.py`?**
  _High betweenness centrality (0.029) - this node is a cross-community bridge._
- **Why does `SyncError` connect `SyncError` to `DatasetSpec`, `test_sync_remote.py`, `test_leadership.py`, `StoreError`, `RsyncTransport`, `sync_remote.py`?**
  _High betweenness centrality (0.027) - this node is a cross-community bridge._
- **Why does `main()` connect `main` to `c1_run.py`, `opt.py`, `cross_machine.py`, `encoder_20nan_h_run.py`, `stage4_trident.py`, `mimic_wide_steps_h_run.py`, `decoding.py`, `logged_hyperparameters`, `occlusion_map.py`, `wide_huber_run.py`, `mechanism_split.py`, `deployable_hybrid.py`, `spread_mechanisms.py`, `run_hyperparameter_optimization`, `sliced_loss_h_run.py`, `complete_configuration`, `encoder_off_mcar_h_run.py`, `steps_rule.py`, `h_sentinel_run.py`, `off_mcar_contrast_h_run.py`, `biodeg_h_run.py`, `gap_reliance.py`, `prauc_classification.py`, `c15_run.py`, `large_batch.py`, `remask_ensemble.py`, `fold_metrics`, `mimic_report.py`, `test_end_to_end_flags.py`, `decode_metric_run.py`, `gas_drift_h_run.py`, `classcond_run.py`?**
  _High betweenness centrality (0.025) - this node is a cross-community bridge._
- **Are the 48 inferred relationships involving `DatasetSpec` (e.g. with `main()` and `run_hyperparameter_optimization()`) actually correct?**
  _`DatasetSpec` has 48 INFERRED edges - model-reasoned connections that need verification._
- **What connects `tables_manifest.sh script`, `info`, `trident` to the rest of the system?**
  _2693 weakly-connected nodes found - possible documentation gaps or missing edges._
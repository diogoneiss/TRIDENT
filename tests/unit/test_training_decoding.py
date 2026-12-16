"""The decode stage: training a decoder and scoring what it reconstructs."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from src.embedder import TabularEmbedder
from src.models import TridentDecoder, TridentPretrainer
from src.training.data import evaluation_mask
from src.training.decoding import train_and_evaluate_decoder
from src.training.imputation_metrics import mean_mode_baselines
from src.training.tracking import BufferedFoldTracker
from src.training.types import FoldSplit, Hyperparameters, PreparedDataset, PretrainingOutcome
from src.transformer import TabularTransformerEncoder
from src.utils import preprocess_table

CATEGORICAL = ["colour", "shape"]
NUMERICAL = ["size", "weight"]


def _complete_frame(rows: int = 36) -> pd.DataFrame:
    """The table before any cell was taken away, as a _00nan sibling is stored."""
    colours = ["red", "blue", "green", "red"]
    shapes = ["round", "square", "round", "square"]
    return pd.DataFrame(
        {
            "colour": [colours[index % 4] for index in range(rows)],
            "shape": [shapes[index % 4] for index in range(rows)],
            "size": [float(index % 9) for index in range(rows)],
            "weight": [float(index % 5) / 2 for index in range(rows)],
            "class": [index % 2 for index in range(rows)],
        }
    )


def _dataset(
    rows: int = 36,
    complete: pd.DataFrame | None = None,
    gaps: dict[str, int] | None = None,
) -> PreparedDataset:
    """That table with cells taken away, then scaled as preparation would leave it.

    ``gaps`` maps a column to the modulus of the rows it loses; by default ``size`` loses
    every fifth row and ``colour`` every seventh.
    """
    frame = (complete if complete is not None else _complete_frame(rows)).copy()
    for column, every in (gaps or {"size": 5, "colour": 7}).items():
        frame.loc[frame.index % every == 0, column] = np.nan
    raw_numerical = frame[NUMERICAL].copy()
    scaler = StandardScaler()
    frame[NUMERICAL] = scaler.fit_transform(frame[NUMERICAL])
    frame.attrs["dataset_name"] = "toy_20nan"
    return PreparedDataset(
        frame=frame,
        raw_numerical=raw_numerical,
        label_column="class",
        categorical_columns=CATEGORICAL,
        numerical_columns=NUMERICAL,
        label_classes=np.array([0, 1]),
        source_path=Path("datasets/processed_datasets/toy/toy_20nan.csv"),
        splits_path=Path("datasets/processed_datasets/splits/toy_split.json"),
        scaler=scaler,
    )


def _fold(rows: int = 36) -> FoldSplit:
    every = np.arange(rows)
    return FoldSplit(
        train_indices=every[: rows // 2],
        validation_indices=every[rows // 2 : rows // 2 + rows // 4],
        test_indices=every[rows // 2 + rows // 4 :],
    )


def _pretrained(dataset: PreparedDataset) -> PretrainingOutcome:
    """The encoder a real run would hand over, without paying for pre-training."""
    torch.manual_seed(0)
    features = dataset.frame.drop(columns=[dataset.label_column])
    embedder = TabularEmbedder(features, CATEGORICAL, NUMERICAL, dimensao=8, hidden_dim=4)
    transformer = TabularTransformerEncoder(
        d_model=8, nhead=2, num_layers=1, dim_feedforward=16, dropout=0.0
    )
    return PretrainingOutcome(
        model=TridentPretrainer(embedder, transformer), train_losses=[], validation_losses=[]
    )


def _hyperparameters(**overrides) -> Hyperparameters:
    return Hyperparameters.from_mapping(
        {
            "DIM": 8, "HIDDEN_DIM": 4, "HEADS": 2, "LAYERS": 1, "DIM_FEED": 16,
            "DROPOUT": 0.0, "EPOCHS_PRE": 1, "BATCH": 16, "PROB_MASCARA": 0.5,
            "EPOCHS_DECODE": 3, "LR_DECODE": 0.01, "EVAL_MASK_RATE": 0.3,
            **overrides,
        }
    )


def _run(dataset=None, hyperparameters=None, sibling=None, **kwargs):
    dataset = dataset if dataset is not None else _dataset()
    tracker = BufferedFoldTracker()
    outcome = train_and_evaluate_decoder(
        dataset=dataset,
        fold=_fold(len(dataset.frame)),
        pretraining=_pretrained(dataset),
        hyperparameters=hyperparameters or _hyperparameters(),
        device=torch.device("cpu"),
        tracker=tracker,
        seed=42,
        fold_ordinal=1,
        complete_sibling=sibling,
        **kwargs,
    )
    return outcome, tracker


def test_the_decode_stage_reports_a_loss_for_every_epoch_it_trained() -> None:
    """Its loss curves are what a reader plots, so every epoch has to be on them."""
    outcome, tracker = _run(hyperparameters=_hyperparameters(EPOCHS_DECODE=3))

    assert len(outcome.train_losses) == 3
    assert len(outcome.validation_losses) == 3
    logged = {event.key for event in tracker.metric_events if event.step is not None}
    assert {"decode/train_loss", "decode/val_loss", "decode/learning_rate"} <= logged


def test_the_sliced_term_is_logged_only_when_it_is_trained() -> None:
    """imputation-protocol/73: ``decode/train_sliced`` is the term's mean over an epoch's batches, logged beside the
    train loss that includes it only when ``DECODE_SW_WEIGHT`` is above 0."""
    for weight in (0.0, 0.5):
        _, tracker = _run(hyperparameters=_hyperparameters(EPOCHS_DECODE=2, DECODE_SW_WEIGHT=weight))
        sliced = [event.value for event in tracker.metric_events if event.key == "decode/train_sliced"]
        assert len(sliced) == (2 if weight else 0)
        assert all(value > 0 for value in sliced)


def test_the_gap_fill_export_covers_every_gap_of_the_table_and_names_its_split() -> None:
    """A table whose gaps have no truth is judged by what a later reader does with the fills
    (tickets/mimic/05), so the export must hold every gap exactly once, training rows included,
    each tagged with the split its row fell in. A run that does not ask carries none."""
    dataset = _dataset()
    fold = _fold(len(dataset.frame))
    outcome, _ = _run(dataset=dataset, hyperparameters=_hyperparameters(EPOCHS_DECODE=2), export_gap_fills=True)

    fills = outcome.gap_fills
    features = dataset.frame.drop(columns=["class"])
    gaps = {(row, column) for column in features for row in np.flatnonzero(features[column].isna())}
    assert set(zip(fills["row"], fills["column"])) == gaps
    assert len(fills) == len(gaps)
    split_of = {
        int(row): name
        for name, rows in (("train", fold.train_indices), ("validation", fold.validation_indices), ("test", fold.test_indices))
        for row in rows
    }
    assert (fills["split"] == fills["row"].map(split_of)).all()
    assert set(fills.loc[fills["column"] == "colour", "imputed"]) <= {"red", "blue", "green"}
    assert fills.loc[fills["column"] == "size", "imputed"].map(np.isfinite).all()

    assert _run(dataset=dataset, hyperparameters=_hyperparameters(EPOCHS_DECODE=2))[0].gap_fills is None


def test_the_decode_stage_scores_the_validation_split_only_when_asked() -> None:
    """A search ranks trials on the validation split, so the test split never chooses
    hyperparameters. Every other run carries no validation score at all, so the
    cross-validation summary never sees one (ADR 0005, decision 3).

    The validation mask is the one the checkpoint already watches; the score is the
    masked-population ``impute_score`` on it, logged in its own family.
    """
    asked, tracker_asked = _run(score_search_objective=True)
    unasked, tracker_unasked = _run()

    key = "validation/impute/masked/impute_score"
    assert key in asked.result.metrics
    assert key in {event.key for event in tracker_asked.metric_events if event.step is None}
    # A different split, so a different number: the score is not the test one relabelled.
    assert asked.result.metrics[key] != asked.result.metrics["impute/masked/impute_score"]
    assert not any(name.startswith("validation/") for name in unasked.result.metrics)
    assert not any(
        "validation/" in event.key for event in tracker_unasked.metric_events
    )
    assert not any(
        event.key.startswith("test/validation/") for event in tracker_asked.metric_events
    )


def test_the_decode_stage_scores_and_lists_every_cell_it_hid() -> None:
    """Two outputs from one pass: numbers that rank the fold, and the cells behind them.

    The count is checked against the mask drawn independently here, so the table cannot
    quietly agree with metrics computed from the same mistake.
    """
    dataset = _dataset()
    hyperparameters = _hyperparameters()
    outcome, tracker = _run(dataset=dataset, hyperparameters=hyperparameters)

    metrics = outcome.result.metrics
    assert "impute/masked/impute_score" in metrics
    assert "impute/masked/rmse_num_z" in metrics
    assert "impute/masked/acc_cat" in metrics

    features = dataset.frame.drop(columns=[dataset.label_column])
    test_frame = features.iloc[_fold(len(dataset.frame)).test_indices].reset_index(drop=True)
    drawn_here = evaluation_mask(test_frame, hyperparameters.eval_mask_rate, 42, 1)
    hidden_here = int((drawn_here == "[MASK]").to_numpy().sum())

    listed = outcome.scored_cells[outcome.scored_cells["population"] == "masked"]
    assert len(listed) == hidden_here
    assert set(listed.columns) >= {"row", "column", "kind", "population", "actual", "imputed"}


def test_cells_the_dataset_is_missing_are_scored_against_the_complete_table() -> None:
    """The gaps in a variant are the real imputation benchmark: their truth is known.

    They reach the model as [MASK], the token the decoder was trained on, rather than as
    [NULL], which it has never been asked to reconstruct.
    """
    dataset = _dataset()
    with_truth, _ = _run(dataset=dataset, sibling=_complete_frame())
    without_truth, _ = _run(dataset=dataset, sibling=None)

    assert "impute/induced/impute_score" in with_truth.result.metrics
    assert not any(key.startswith("impute/induced/") for key in without_truth.result.metrics)

    features = dataset.frame.drop(columns=[dataset.label_column])
    test_rows = features.iloc[_fold(len(dataset.frame)).test_indices]
    gaps_here = int(test_rows.isna().to_numpy().sum())
    listed = with_truth.scored_cells[with_truth.scored_cells["population"] == "induced"]
    assert len(listed) == gaps_here


def test_the_best_epoch_is_the_one_that_is_kept() -> None:
    """Training runs the whole budget, but the model handed back is the best it ever was.

    This only means anything because the validation mask never changes: every epoch is
    graded on the same hidden cells, so the losses are comparable at all.
    """
    dataset = _dataset()
    hyperparameters = _hyperparameters(EPOCHS_DECODE=6, LR_DECODE=0.2)
    outcome, _ = _run(dataset=dataset, hyperparameters=hyperparameters)

    features = dataset.frame.drop(columns=[dataset.label_column])
    validation = features.iloc[_fold(len(dataset.frame)).validation_indices].reset_index(drop=True)
    embedder = outcome.model.embedder
    device = torch.device("cpu")
    hidden = embedder.encode(
        evaluation_mask(validation, hyperparameters.eval_mask_rate, 42, 1), device
    )
    clean = embedder.encode(preprocess_table(validation.copy(), p_base=0.0, fine_tunning=True), device)
    with torch.no_grad():
        kept_model_scores, _ = outcome.model(hidden, clean)

    assert kept_model_scores.item() == pytest.approx(min(outcome.validation_losses), rel=1e-5)


def test_extra_rates_are_scored_as_diagnostics_beside_the_one_that_ranks() -> None:
    """One model, several difficulties. Only the primary rate ranks the fold.

    Scoring a second rate costs one forward pass; training a second model to get it would
    cost the whole pre-training budget again.
    """
    outcome, _ = _run(
        hyperparameters=_hyperparameters(EVAL_MASK_RATES_EXTRA=[0.1, 0.5])
    )

    metrics = outcome.result.metrics
    assert "impute/masked/impute_score" in metrics
    assert "impute/masked/rate_10/rmse_num_z" in metrics
    assert "impute/masked/rate_50/rmse_num_z" in metrics
    assert metrics["impute/masked/rate_10/n_num_cells"] < metrics["impute/masked/rate_50/n_num_cells"]


def test_the_null_path_diagnostic_asks_the_same_cells_through_the_other_token() -> None:
    """The same gaps, shown as [NULL] instead of [MASK], to test whether the head transfers.

    Off unless asked for, and never allowed near the ranking metric.
    """
    dataset = _dataset()
    asked, _ = _run(dataset=dataset, sibling=_complete_frame(), score_null_path=True)
    unasked, _ = _run(dataset=dataset, sibling=_complete_frame())

    assert "impute/induced/null_token/acc_cat" in asked.result.metrics
    assert not any("null_token" in key for key in unasked.result.metrics)
    through_mask = asked.scored_cells["population"] == "induced"
    through_null = asked.scored_cells["population"] == "induced_null_token"
    assert int(through_null.sum()) == int(through_mask.sum())


def test_the_null_path_scores_exactly_the_gaps_whatever_the_column_order() -> None:
    """Critique D-1: credit-g interleaves the two column kinds. The null path picked its cells
    in the file's column order while the decoder reads categorical columns first, so it
    scored mostly cells that were never missing, with the right count."""
    interleaved = _complete_frame()[["size", "colour", "weight", "shape", "class"]]
    asked, _ = _run(dataset=_dataset(complete=interleaved), sibling=interleaved, score_null_path=True)

    cells = asked.scored_cells

    def positions(population: str) -> set[tuple[int, str]]:
        chosen = cells[cells["population"] == population]
        return set(zip(chosen["row"], chosen["column"]))

    assert positions("induced")
    assert positions("induced_null_token") == positions("induced")


def test_the_column_wise_path_asks_each_gap_with_only_its_own_column_hidden(monkeypatch) -> None:
    """T02's training-shaped diagnostic. The decode stage learns with a row's real gaps as
    [NULL] and a share of its other cells as [MASK]; induced scoring shows every gap as
    [MASK] at once, a row shape it never trained on when gaps are many. The column-wise path
    asks the same induced cells one gap column at a time: that column's gaps as [MASK], every
    other gap as the [NULL] the variant stores. Off unless asked for; it never ranks a fold.
    """
    dataset = _dataset()
    unasked, _ = _run(dataset=dataset, sibling=_complete_frame())
    calls = []
    predict = TridentDecoder.predict

    def recording(self, hidden):
        calls.append(hidden)
        return predict(self, hidden)

    monkeypatch.setattr(TridentDecoder, "predict", recording)
    asked, _ = _run(dataset=dataset, sibling=_complete_frame(), score_column_wise=True)

    assert "impute/induced/column_wise/impute_score" in asked.result.metrics
    assert not any("column_wise" in key for key in unasked.result.metrics)
    assert not any("column_wise/baseline" in key for key in asked.result.metrics)
    cells = asked.scored_cells

    def positions(population: str) -> set[tuple[int, str]]:
        chosen = cells[cells["population"] == population]
        return set(zip(chosen["row"], chosen["column"]))

    assert positions("induced")
    assert positions("induced_column_wise") == positions("induced")

    # Each column-wise pass hides exactly one column, only at its gaps, and shows every
    # other gap as [NULL].
    embedder = asked.model.embedder
    order = list(embedder.categorical_columns) + list(embedder.numerical_columns)
    features = dataset.frame.drop(columns=[dataset.label_column])
    test = features.iloc[_fold(len(dataset.frame)).test_indices].reset_index(drop=True)
    gaps = torch.tensor(test[order].isna().to_numpy())
    one_column = [
        hidden for hidden in calls
        if hidden.masked_positions.shape == gaps.shape
        and bool(hidden.masked_positions.any())
        and not bool((hidden.masked_positions & ~gaps).any())
        and int(hidden.masked_positions.any(dim=0).sum()) == 1
    ]
    asked_columns = [order[int(hidden.masked_positions.any(dim=0).nonzero())] for hidden in one_column]
    assert sorted(asked_columns) == sorted(column for column in order if bool(test[column].isna().any()))
    null_id = {
        column: int(embedder.label_encoders[column].transform(["[NULL]"])[0])
        for column in embedder.categorical_columns
    }
    offset = len(embedder.categorical_columns)
    for hidden, asked_column in zip(one_column, asked_columns):
        assert bool(hidden.masked_positions[:, order.index(asked_column)].equal(gaps[:, order.index(asked_column)]))
        for index, column in enumerate(order):
            if column == asked_column:
                continue
            other_gaps = gaps[:, index]
            if index < offset:
                assert bool((hidden.cat_indices[index][other_gaps] == null_id[column]).all())
            else:
                assert bool(hidden.null_flags[index - offset][other_gaps].all())


def test_the_decode_stage_can_show_every_real_gap_as_mask_and_still_learns_only_from_truths(
    monkeypatch,
) -> None:
    """T02 step 2. With ``DECODE_GAP_TOKEN`` ``mask`` the decode stage shows a row's real gaps
    as ``[MASK]``, the shape the induced headline scores in, on its training rows, its
    validation rows and the masked test population alike; no gap ever enters the loss, since
    it has no truth. The default ``null`` leaves every input as it was."""
    seen: list = []
    forward, predict = TridentDecoder.forward, TridentDecoder.predict
    monkeypatch.setattr(TridentDecoder, "forward", lambda self, hidden, targets: (seen.append(("train", hidden, targets)), forward(self, hidden, targets))[1])
    monkeypatch.setattr(TridentDecoder, "predict", lambda self, hidden: (seen.append(("score", hidden, None)), predict(self, hidden))[1])
    dataset = _dataset()

    outcome, _ = _run(dataset=dataset, sibling=_complete_frame(), hyperparameters=_hyperparameters(DECODE_GAP_TOKEN="mask"))

    embedder = outcome.model.embedder
    null_ids = [int(embedder.label_encoders[c].transform(["[NULL]"])[0]) for c in embedder.categorical_columns]
    assert seen
    for role, hidden, targets in seen:
        for index, null_id in enumerate(null_ids):
            assert not bool((hidden.cat_indices[index] == null_id).any()), role
        assert not bool(hidden.null_flags.any()), role
        if targets is not None:
            # A loss position is never a gap: the clean view holds [NULL] exactly there.
            offset = len(null_ids)
            for index, null_id in enumerate(null_ids):
                assert not bool((hidden.masked_positions[:, index] & (targets.cat_indices[index] == null_id)).any())
            assert not bool((hidden.masked_positions[:, offset:].t() & targets.null_flags).any())
    assert set(outcome.result.metrics) >= {"impute/masked/impute_score", "impute/induced/impute_score"}

    seen.clear()
    _run(dataset=dataset, sibling=_complete_frame())
    training = [hidden for role, hidden, _ in seen if role == "train"]
    assert any(bool(hidden.null_flags.any()) for hidden in training)


def test_the_induced_checkpoint_tracks_the_validation_gaps_score_without_touching_the_headline() -> None:
    """``score_induced_checkpoint`` keeps a second checkpoint, the epoch whose validation induced
    score is lowest, and scores the test split there too. The score it tracks each epoch must be
    the one the end-of-run path computes, and the run's own model, metrics and losses must be
    the ones the run would have had without it."""
    dataset = _dataset()
    np.random.seed(0)
    plain, _ = _run(dataset=dataset, sibling=_complete_frame(), score_search_objective=True)
    np.random.seed(0)
    asked, tracker = _run(
        dataset=dataset, sibling=_complete_frame(), score_search_objective=True,
        score_induced_checkpoint=True, score_calibrated=True,
        hyperparameters=_hyperparameters(EPOCHS_DECODE=6),
    )
    np.random.seed(0)
    reference, _ = _run(dataset=dataset, sibling=_complete_frame(), score_search_objective=True, hyperparameters=_hyperparameters(EPOCHS_DECODE=6))

    metrics = asked.result.metrics
    for key, value in reference.result.metrics.items():
        assert metrics[key] == value, key
    assert asked.train_losses == reference.train_losses
    for name, tensor in reference.model.state_dict().items():
        assert bool((asked.model.state_dict()[name] == tensor).all()), name
    series = {event.step: event.value for event in tracker.metric_events if event.key == "decode/val_induced_score"}
    assert sorted(series) == list(range(6))
    losses = [event.value for event in sorted((e for e in tracker.metric_events if e.key == "decode/val_loss"), key=lambda e: e.step)]
    best_epoch = int(np.argmin(losses))
    assert series[best_epoch] == pytest.approx(metrics["validation/impute/induced/impute_score"], abs=1e-9)
    epoch = int(metrics["decode/induced_checkpoint_epoch"])
    assert series[epoch] == min(series.values())
    assert metrics["decode/loss_checkpoint_epoch"] == best_epoch
    for prefix in ("impute/induced/induced_checkpoint", "impute/masked/induced_checkpoint",
                   "impute/induced/calibrated", "impute/induced/induced_checkpoint_calibrated"):
        assert f"{prefix}/impute_score" in metrics, prefix
    assert metrics["impute/induced/calibrated/n_num_cells"] == metrics["impute/induced/n_num_cells"]
    assert metrics["impute/induced/calibrated/n_cat_cells"] == metrics["impute/induced/n_cat_cells"]
    assert not any("induced_checkpoint" in key or "calibrated" in key for key in plain.result.metrics)



def test_the_remask_passes_add_their_own_family_and_move_nothing_else() -> None:
    """T36 (E75): ``score_remask`` fills the induced cells again from averaged re-masking passes,
    at the run's checkpoint and at every other criterion's. The passes draw from their own stream,
    so the run's model, metrics and ledger rows, and the global stream the next fold trains on,
    are those it would have had without the flag."""
    dataset = _dataset()
    hyperparameters = _hyperparameters(EPOCHS_DECODE=6, DECODE_CHECKPOINT="induced", DECODE_CALIBRATION="gaps")
    np.random.seed(0)
    reference, _ = _run(dataset=dataset, sibling=_complete_frame(), score_checkpoints=True, hyperparameters=hyperparameters)
    after_reference = np.random.random()
    np.random.seed(0)
    asked, _ = _run(
        dataset=dataset, sibling=_complete_frame(), score_checkpoints=True, hyperparameters=hyperparameters,
        score_remask=True,
    )
    assert np.random.random() == after_reference

    metrics = asked.result.metrics
    for key, value in reference.result.metrics.items():
        assert metrics[key] == value, key
    for family in ("remask", "remask_calibrated", "loss_checkpoint_remask", "masked_checkpoint_remask"):
        assert f"impute/induced/{family}/impute_score" in metrics, family
    assert not any("remask" in key for key in reference.result.metrics)
    for name, tensor in reference.model.state_dict().items():
        assert bool((asked.model.state_dict()[name] == tensor).all()), name
    cells = asked.scored_cells
    added = cells["population"].str.startswith("induced_remask") | (cells["population"] == "induced_uncalibrated")
    old = cells[~added].drop(columns="spread")
    assert old.reset_index(drop=True).equals(reference.scored_cells)
    induced = cells[cells["population"] == "induced"]
    remasked = cells[cells["population"] == "induced_remask"]
    assert remasked[["row", "column", "actual"]].reset_index(drop=True).equals(
        induced[["row", "column", "actual"]].reset_index(drop=True)
    )
    assert remasked["spread"].notna().all() and (remasked["spread"] >= 0).all()
    assert set(cells["population"]) >= {"induced_remask_loss_checkpoint", "induced_remask_masked_checkpoint"}
    single = cells[cells["population"] == "induced_uncalibrated"]
    assert single[["row", "column", "actual"]].reset_index(drop=True).equals(
        induced[["row", "column", "actual"]].reset_index(drop=True)
    )


def test_with_nothing_re_masked_the_passes_fill_exactly_as_the_single_pass() -> None:
    """At a re-mask rate of 0 every pass is the single pass, so the averaged fill is K's own, with
    no spread and a full vote: the passes change only what is hidden, never how a gap is shown."""
    from src.training import decoding

    dataset = _dataset()
    outcome, _ = _run(dataset=dataset, sibling=_complete_frame())
    model = outcome.model
    features = dataset.frame.drop(columns=[dataset.label_column])
    test = _fold().test_indices
    frame = features.iloc[test].reset_index(drop=True)
    device = torch.device("cpu")
    single = decoding._score_induced_missing(model, dataset, frame, _complete_frame(), test, device)
    passes = decoding._remask_induced(model, dataset, frame, _complete_frame(), test, device, 0.0, 42, 1, "induced_remask")

    shared = ["row", "column", "kind", "actual", "imputed"]
    assert passes[shared].equals(single[shared])
    assert (passes["spread"] == 0).all()
    assert (passes.loc[passes["kind"] == "categorical", "confidence"] == 1.0).all()


def test_under_gaps_the_induced_headline_is_the_calibrated_readout_and_nothing_else_moves() -> None:
    """ADR 0027. With ``DECODE_CALIBRATION gaps`` the induced headline is what the older
    ``score_calibrated`` diagnostic scored on the same trajectory, the uncalibrated headline moves
    to ``uncalibrated``, and the ledger's induced rows hold the calibrated guesses. Training, the
    masked population, the baselines and the search objective are untouched."""
    dataset = _dataset()
    np.random.seed(0)
    plain, _ = _run(
        dataset=dataset, sibling=_complete_frame(), score_calibrated=True, score_search_objective=True,
        hyperparameters=_hyperparameters(EPOCHS_DECODE=6),
    )
    np.random.seed(0)
    calibrated, _ = _run(
        dataset=dataset, sibling=_complete_frame(), score_calibrated=True, score_search_objective=True,
        hyperparameters=_hyperparameters(EPOCHS_DECODE=6, DECODE_CALIBRATION="gaps"),
    )

    before, after = plain.result.metrics, calibrated.result.metrics
    diagnostic = "impute/induced/calibrated/"
    assert any(key.startswith(diagnostic) for key in before)
    for key, value in before.items():
        if key.startswith(diagnostic):
            name = key[len(diagnostic):]
            summary = name in ("mean_alpha", "n_thresholded_columns")
            assert after[f"impute/induced/{'calibration/' if summary else ''}{name}"] == value, key
        elif key.startswith("impute/induced/") and "/" not in key[len("impute/induced/"):]:
            assert after[f"impute/induced/uncalibrated/{key[len('impute/induced/'):]}"] == value, key
        else:
            assert after[key] == value, key
    assert not any(key.startswith(diagnostic) for key in after)
    assert calibrated.train_losses == plain.train_losses
    for name, tensor in plain.model.state_dict().items():
        assert bool((calibrated.model.state_dict()[name] == tensor).all()), name

    def induced(outcome):
        cells = outcome.scored_cells
        return cells[cells["population"] == "induced"].reset_index(drop=True)

    assert induced(calibrated)[["row", "column", "actual"]].equals(induced(plain)[["row", "column", "actual"]])
    assert not induced(calibrated)["imputed"].equals(induced(plain)["imputed"])
    masked = plain.scored_cells["population"] == "masked"
    assert calibrated.scored_cells[masked].equals(plain.scored_cells[masked])


def test_the_masked_calibration_is_fitted_on_the_validation_mask_and_touches_nothing_else() -> None:
    """E47. ``score_masked_calibration`` fits the calibration on the fixed validation mask's cells
    at the run's own checkpoint and scores the test split's masked cells and raw induced output
    after it. Every other key, the model and the losses are those of a run without it."""
    dataset = _dataset()
    np.random.seed(0)
    plain, _ = _run(dataset=dataset, sibling=_complete_frame(), score_search_objective=True, hyperparameters=_hyperparameters(EPOCHS_DECODE=6))
    np.random.seed(0)
    asked, _ = _run(
        dataset=dataset, sibling=_complete_frame(), score_search_objective=True, score_masked_calibration=True,
        hyperparameters=_hyperparameters(EPOCHS_DECODE=6),
    )

    metrics = asked.result.metrics
    for key, value in plain.result.metrics.items():
        assert metrics[key] == value, key
    assert asked.train_losses == plain.train_losses
    for name, tensor in plain.model.state_dict().items():
        assert bool((asked.model.state_dict()[name] == tensor).all()), name
    added = {key for key in metrics if key not in plain.result.metrics}
    assert added and all("/masked_calibrated/" in key for key in added)
    for population in ("masked", "induced"):
        assert f"impute/{population}/masked_calibrated/impute_score" in metrics
        assert metrics[f"impute/{population}/masked_calibrated/n_num_cells"] == metrics[f"impute/{population}/n_num_cells"]
    assert metrics["impute/induced/masked_calibrated/n_fit_cells"] > 0

    np.random.seed(0)
    without_truth, _ = _run(dataset=dataset, score_masked_calibration=True, hyperparameters=_hyperparameters(EPOCHS_DECODE=6))
    assert "impute/masked/masked_calibrated/impute_score" in without_truth.result.metrics
    assert "impute/induced/masked_calibrated/impute_score" not in without_truth.result.metrics


def _encoder_state(model) -> dict:
    return {
        name: tensor.detach().clone()
        for name, tensor in [*model.embedder.state_dict().items(), *(("t." + k, v) for k, v in model.transformer.state_dict().items())]
    }


def test_a_frozen_encoder_stays_the_pre_trained_one_and_trains_again_after_the_freeze() -> None:
    """E50. While ``DECODE_FREEZE_EPOCHS`` lasts, the decode stage trains the heads only: the
    pre-trained embedder and transformer come out exactly as they went in. Past it they train."""
    dataset = _dataset()
    np.random.seed(0)
    pretrained = _pretrained(dataset)
    before = _encoder_state(pretrained.model)
    frozen = train_and_evaluate_decoder(
        dataset=dataset, fold=_fold(len(dataset.frame)), pretraining=pretrained,
        hyperparameters=_hyperparameters(EPOCHS_DECODE=3, DECODE_FREEZE_EPOCHS=3), device=torch.device("cpu"),
        tracker=BufferedFoldTracker(), seed=42, fold_ordinal=1, complete_sibling=_complete_frame(),
    )
    for name, tensor in _encoder_state(frozen.model).items():
        assert torch.equal(tensor, before[name]), name
    assert all(p.requires_grad is False for p in frozen.model.transformer.parameters())

    # The model a run returns is its kept checkpoint, which may be a frozen epoch; the losses
    # show the encoder training once the freeze ends: the same first epoch, then a different path.
    np.random.seed(0)
    thawed = train_and_evaluate_decoder(
        dataset=dataset, fold=_fold(len(dataset.frame)), pretraining=_pretrained(dataset),
        hyperparameters=_hyperparameters(EPOCHS_DECODE=3, DECODE_FREEZE_EPOCHS=1), device=torch.device("cpu"),
        tracker=BufferedFoldTracker(), seed=42, fold_ordinal=1, complete_sibling=_complete_frame(),
    )
    assert thawed.train_losses[0] == frozen.train_losses[0]
    assert thawed.train_losses[1:] != frozen.train_losses[1:]
    assert all(p.requires_grad for p in thawed.model.transformer.parameters())


def test_the_encoder_learning_rate_scale_splits_the_optimizer_into_heads_and_encoder() -> None:
    """E50. A scale other than 1.0 gives the embedder and transformer their own group at that
    fraction of the decode learning rate; every parameter is in exactly one group. At 1.0 the
    optimizer sees the model's parameters as before."""
    from src.models import TridentDecoder
    from src.training.decoding import _decode_parameters

    dataset = _dataset()
    pretrained = _pretrained(dataset)
    model = TridentDecoder(embedder=pretrained.model.embedder, transformer=pretrained.model.transformer)
    groups = _decode_parameters(model, _hyperparameters(DECODE_ENCODER_LR_SCALE=0.1, LR_DECODE=0.01))
    heads, encoder = groups
    assert encoder["lr"] == pytest.approx(0.001) and "lr" not in heads
    ids = [id(p) for g in groups for p in g["params"]]
    assert sorted(ids) == sorted(id(p) for p in model.parameters()) and len(ids) == len(set(ids))
    assert {id(p) for p in encoder["params"]} == {id(p) for p in [*model.embedder.parameters(), *model.transformer.parameters()]}
    assert list(_decode_parameters(model, _hyperparameters())) == list(model.parameters())


def test_with_nothing_to_learn_the_induced_checkpoint_is_the_first_epoch_and_scores_as_the_headline() -> None:
    outcome, _ = _run(
        sibling=_complete_frame(), score_induced_checkpoint=True,
        hyperparameters=_hyperparameters(EPOCHS_DECODE=4, LR_DECODE=0.0),
    )
    metrics = outcome.result.metrics
    assert metrics["decode/induced_checkpoint_epoch"] == 0
    for name in ("impute_score", "rmse_num_z", "acc_cat"):
        assert metrics[f"impute/induced/induced_checkpoint/{name}"] == metrics[f"impute/induced/{name}"]
        assert metrics[f"impute/masked/induced_checkpoint/{name}"] == metrics[f"impute/masked/{name}"]


def test_the_induced_criterion_keeps_the_epoch_the_diagnostic_scored_as_k() -> None:
    """ADR 0015: with ``DECODE_CHECKPOINT induced`` the run's own checkpoint is the epoch whose
    validation rows' own gaps score best, so its headline equals what E34's diagnostic scored
    as K on the same trajectory. Without a complete sibling there are no gaps to score, and the
    criterion falls back to the loss."""
    dataset = _dataset()
    np.random.seed(0)
    by_loss, _ = _run(
        dataset=dataset, sibling=_complete_frame(), score_induced_checkpoint=True,
        hyperparameters=_hyperparameters(EPOCHS_DECODE=6),
    )
    np.random.seed(0)
    by_gaps, tracker = _run(
        dataset=dataset, sibling=_complete_frame(),
        hyperparameters=_hyperparameters(EPOCHS_DECODE=6, DECODE_CHECKPOINT="induced"),
    )

    diagnostic, headline = by_loss.result.metrics, by_gaps.result.metrics
    for population in ("induced", "masked"):
        for name in ("impute_score", "rmse_num_z", "acc_cat"):
            assert headline[f"impute/{population}/{name}"] == diagnostic[f"impute/{population}/induced_checkpoint/{name}"]
    assert headline["decode/induced_checkpoint_epoch"] == diagnostic["decode/induced_checkpoint_epoch"]
    assert any(event.key == "decode/val_induced_score" for event in tracker.metric_events)
    assert not any("induced_checkpoint/" in key for key in headline)

    np.random.seed(0)
    without_truth, _ = _run(dataset=dataset, sibling=None, hyperparameters=_hyperparameters(EPOCHS_DECODE=6, DECODE_CHECKPOINT="induced"))
    np.random.seed(0)
    loss_without_truth, _ = _run(dataset=dataset, sibling=None, hyperparameters=_hyperparameters(EPOCHS_DECODE=6))
    assert without_truth.result.metrics == loss_without_truth.result.metrics


def test_every_checkpoint_is_scored_on_the_same_trajectory_without_touching_the_headline() -> None:
    """``score_checkpoints`` (E43): the test split is also scored at the epoch each other criterion
    would keep (the loss's H, the validation gaps' K, the validation mask's M), on the trajectory
    the run trains anyway. The per-epoch mask score must be the one the end-of-run path computes,
    and the run's own model, metrics and losses those it would have had without the flag."""
    dataset = _dataset()
    gaps = _hyperparameters(EPOCHS_DECODE=6, DECODE_CHECKPOINT="induced")
    np.random.seed(0)
    reference, _ = _run(dataset=dataset, sibling=_complete_frame(), score_search_objective=True, hyperparameters=gaps)
    np.random.seed(0)
    asked, tracker = _run(
        dataset=dataset, sibling=_complete_frame(), score_search_objective=True, hyperparameters=gaps,
        score_checkpoints=True,
    )

    metrics = asked.result.metrics
    for key, value in reference.result.metrics.items():
        assert metrics[key] == value, key
    assert asked.train_losses == reference.train_losses
    for name, tensor in reference.model.state_dict().items():
        assert bool((asked.model.state_dict()[name] == tensor).all()), name
    series = {event.step: event.value for event in tracker.metric_events if event.key == "decode/val_masked_score"}
    assert sorted(series) == list(range(6))
    # The run keeps K's epoch, and the search objective scores the validation mask there.
    kept = int(metrics["decode/induced_checkpoint_epoch"])
    assert series[kept] == pytest.approx(metrics["validation/impute/masked/impute_score"], abs=1e-9)
    assert series[int(metrics["decode/masked_checkpoint_epoch"])] == min(series.values())
    losses = [event.value for event in sorted((e for e in tracker.metric_events if e.key == "decode/val_loss"), key=lambda e: e.step)]
    assert metrics["decode/loss_checkpoint_epoch"] == int(np.argmin(losses))
    for population in ("induced", "masked"):
        for family in ("loss_checkpoint", "masked_checkpoint"):
            assert f"impute/{population}/{family}/impute_score" in metrics, (population, family)
        # K is the run's own checkpoint, so a family for it would repeat the headline.
        assert not any(key.startswith(f"impute/{population}/induced_checkpoint/") for key in metrics)
    assert not any("_checkpoint/baseline" in key for key in metrics)
    assert not any("_checkpoint/" in key for key in reference.result.metrics)


def test_the_masked_criterion_keeps_the_epoch_the_diagnostic_scored_as_m_and_needs_no_truth() -> None:
    """E43's deployable criterion: ``DECODE_CHECKPOINT masked`` keeps the epoch whose fixed
    validation mask scores best, so its headline equals the M family a K run scores on the same
    trajectory, and the K run's H family equals a loss run's headline. It reads only observed
    cells, so it runs, and keeps the same epoch, on a table with no complete sibling."""
    dataset = _dataset()
    epochs = {"EPOCHS_DECODE": 6}
    np.random.seed(0)
    by_gaps, _ = _run(
        dataset=dataset, sibling=_complete_frame(), score_checkpoints=True,
        hyperparameters=_hyperparameters(**epochs, DECODE_CHECKPOINT="induced"),
    )
    np.random.seed(0)
    by_mask, tracker = _run(
        dataset=dataset, sibling=_complete_frame(), score_checkpoints=True,
        hyperparameters=_hyperparameters(**epochs, DECODE_CHECKPOINT="masked"),
    )
    np.random.seed(0)
    by_loss, _ = _run(dataset=dataset, sibling=_complete_frame(), hyperparameters=_hyperparameters(**epochs))

    diagnostic, headline = by_gaps.result.metrics, by_mask.result.metrics
    for population in ("induced", "masked"):
        for name in ("impute_score", "rmse_num_z", "acc_cat"):
            assert headline[f"impute/{population}/{name}"] == diagnostic[f"impute/{population}/masked_checkpoint/{name}"]
            assert by_loss.result.metrics[f"impute/{population}/{name}"] == diagnostic[f"impute/{population}/loss_checkpoint/{name}"]
            assert headline[f"impute/{population}/induced_checkpoint/{name}"] == diagnostic[f"impute/{population}/{name}"]
    assert headline["decode/masked_checkpoint_epoch"] == diagnostic["decode/masked_checkpoint_epoch"]
    assert any(event.key == "decode/val_masked_score" for event in tracker.metric_events)
    assert not any(key.startswith("impute/induced/masked_checkpoint/") for key in headline)

    np.random.seed(0)
    without_truth, _ = _run(dataset=dataset, sibling=None, hyperparameters=_hyperparameters(**epochs, DECODE_CHECKPOINT="masked"))
    assert without_truth.result.metrics["decode/masked_checkpoint_epoch"] == headline["decode/masked_checkpoint_epoch"]
    for name in ("impute_score", "rmse_num_z", "acc_cat"):
        assert without_truth.result.metrics[f"impute/masked/{name}"] == headline[f"impute/masked/{name}"]
    assert not any(key.startswith("impute/induced/") for key in without_truth.result.metrics)


def test_the_patience_counts_from_the_masked_criterions_epoch() -> None:
    outcome, _ = _run(
        sibling=_complete_frame(),
        hyperparameters=_hyperparameters(EPOCHS_DECODE=8, DECODE_CHECKPOINT="masked", DECODE_PATIENCE=1),
    )
    metrics = outcome.result.metrics
    assert metrics["decode/epochs_trained"] == min(8, int(metrics["decode/masked_checkpoint_epoch"]) + 2)


def test_the_truth_beside_each_guess_is_the_number_the_dataset_actually_holds() -> None:
    """Ticket 0004: a known truth should not be reported at the model's precision.

    The scored table's `actual` stays in the scaled float32 space the metrics compare in,
    but the original-unit truth beside it is read from the frame before scaling, so it is
    exact. The two populations take it from different places, which is the part that can
    be silently wrong: a masked cell's truth is the variant's own value, while an induced
    cell's is the sibling's, because the variant holds nothing but a gap there.

    Expectations come from the raw frames directly rather than from any inverse scaling,
    so a value that round-tripped through float32 cannot satisfy them.
    """
    dataset = _dataset()
    fold = _fold(len(dataset.frame))
    outcome, _ = _run(dataset=dataset, sibling=_complete_frame())
    scored = outcome.scored_cells

    variant_truth = dataset.raw_numerical.iloc[fold.test_indices].reset_index(drop=True)
    masked = scored[(scored["population"] == "masked") & (scored["kind"] == "numerical")]
    assert len(masked) > 0
    for _, cell in masked.iterrows():
        assert cell["actual_original"] == variant_truth.loc[cell["row"], cell["column"]]

    sibling_truth = _complete_frame().iloc[fold.test_indices].reset_index(drop=True)
    induced = scored[(scored["population"] == "induced") & (scored["kind"] == "numerical")]
    assert len(induced) > 0
    for _, cell in induced.iterrows():
        assert cell["actual_original"] == sibling_truth.loc[cell["row"], cell["column"]]

    # `actual` still holds the scaled value the metrics compare in. Scaling it back only
    # approximates the exact column, which is the float32 gap this ticket is about.
    sizes = masked[masked["column"] == "size"]
    index = list(dataset.numerical_columns).index("size")
    rescaled = (
        sizes["actual"].astype(float) * dataset.scaler.scale_[index]
        + dataset.scaler.mean_[index]
    )
    assert rescaled.to_numpy() == pytest.approx(
        sizes["actual_original"].astype(float).to_numpy(), abs=1e-5
    )


def test_an_induced_cell_whose_category_the_variant_never_shows_is_scored_as_a_miss() -> None:
    """kr-vs-kp's `spcop` is `f` everywhere but once, and the 40nan generator took that
    one `t`, so the variant's vocabulary lacks it while the sibling's truth holds it at an
    induced cell. The head can never produce a category its embedder never saw, so the
    cell counts as a miss instead of crashing the fold (fold 4 of a 5-fold run did).
    """
    dataset = _dataset()
    sibling = _complete_frame()
    # Row 28 is a gap in the variant (index % 7 == 0) and sits in the test fold.
    sibling.loc[28, "colour"] = "violet"

    outcome, _ = _run(dataset=dataset, sibling=sibling)

    cells = outcome.scored_cells
    induced_colour = cells[(cells["population"] == "induced") & (cells["column"] == "colour")]
    unseen = induced_colour[induced_colour["actual"] == "violet"]
    assert len(unseen) == 1
    assert unseen.iloc[0]["imputed"] != "violet"
    assert unseen.iloc[0]["actual_original"] == "violet"
    # Rows 28 and 35 are the variant's colour gaps in the test fold: both are scored.
    assert outcome.result.metrics["impute/induced/n_cat_cells"] == 2


def test_every_scored_population_carries_both_baseline_imputers_beside_the_model() -> None:
    """Beside every score of the model's, what filling the mean or mode and what a KNN
    imputer would have scored on the very same cells (ADR 0007), so a reader can tell a
    low bar from a cleared one.

    The naive RMSE is recomputed here from the fold's own masked cells: a hook placed
    after the induced cells are appended to the table would score the wrong population
    and disagree with it.
    """
    dataset = _dataset()
    hyperparameters = _hyperparameters(EVAL_MASK_RATES_EXTRA=[0.1])
    outcome, tracker = _run(
        dataset=dataset, hyperparameters=hyperparameters, sibling=_complete_frame()
    )
    metrics = outcome.result.metrics

    for population in ("impute/masked", "impute/masked/rate_10", "impute/induced"):
        for name in ("mean_mode", "knn5", "knn10", "hgb"):
            assert f"{population}/baseline/{name}/impute_score" in metrics, (population, name)
            assert f"{population}/baseline/{name}/rmse_num_z" in metrics, (population, name)
            assert f"{population}/baseline/{name}/acc_cat" in metrics, (population, name)
            assert f"{population}/baseline/{name}/n_num_cells" not in metrics

    features = dataset.frame.drop(columns=[dataset.label_column])
    fold = _fold(len(dataset.frame))
    naive = mean_mode_baselines(
        features.iloc[fold.train_indices].reset_index(drop=True), NUMERICAL, CATEGORICAL
    )
    masked = outcome.scored_cells[outcome.scored_cells["population"] == "masked"]
    numbers = masked[masked["kind"] == "numerical"]
    naive_rmse = float(
        np.sqrt(
            np.mean(
                (numbers["column"].map(naive).to_numpy(dtype=float) - numbers["actual"].to_numpy(dtype=float)) ** 2
            )
        )
    )
    assert metrics["impute/masked/baseline/mean_mode/rmse_num_z"] == pytest.approx(naive_rmse)
    assert metrics["impute/masked/baseline/mean_mode/impute_score"] == pytest.approx(1.0, abs=1e-12)
    logged = {event.key for event in tracker.metric_events if event.step is None}
    for population in ("masked", "induced"):
        rows = outcome.baseline_per_column[population]
        for name in ("mean_mode", "knn5", "knn10", "hgb"):
            assert f"baseline/{name}/rmse_num_z" in set(rows["metric"]), (population, name)
    for name in ("knn5", "knn10", "hgb"):
        assert f"test/impute/masked/baseline/{name}/impute_score" in logged
        assert f"test/impute/induced/baseline/{name}/impute_score" in logged


def test_baseline_imputers_stay_out_of_the_diagnostic_and_search_families() -> None:
    """The null-token path scores the same induced cells, so its baselines would be the
    induced ones repeated; the search objective is compared across trials that all share
    the same data, so a baseline there would be a constant. Neither carries one.
    """
    outcome, tracker = _run(
        sibling=_complete_frame(), score_null_path=True, score_search_objective=True
    )

    keys = set(outcome.result.metrics) | {event.key for event in tracker.metric_events}
    assert any("/baseline/" in key for key in keys)
    assert not any("null_token/baseline" in key for key in keys)
    assert not any("validation/" in key and "baseline" in key for key in keys)


def test_an_integer_coded_category_is_scored_against_the_truth_it_spells() -> None:
    """electricity's ``day`` is a category written as a number. The variant has gaps in
    it, so it is read as floats and its categories spell ``"3.0"``; the complete sibling
    has none, is read as integers, and spells the same day ``"3"``. Compared as they are
    stored, every induced cell of such a column looked like a category the variant never
    shows and was scored a miss, for the model and every baseline alike.

    The induced truth must be spelt the way the variant spells it, so each one is a
    category the model could answer with, and a guess of the right day counts as right.
    """
    complete = _complete_frame()
    complete["shape"] = [1 + index % 3 for index in range(len(complete))]
    dataset = _dataset(complete=complete, gaps={"size": 5, "colour": 7, "shape": 4})
    assert dataset.frame["shape"].dtype == np.float64
    assert complete["shape"].dtype == np.int64

    outcome, _ = _run(dataset=dataset, sibling=complete)

    induced = outcome.scored_cells[outcome.scored_cells["population"] == "induced"]
    shapes = induced[induced["column"] == "shape"]
    assert len(shapes) > 0
    assert set(shapes["actual"]) <= {"1.0", "2.0", "3.0"}
    # The mode baseline answers every cell with the training mode; it is right exactly on
    # the cells whose truth is that mode, which this toy guarantees are not none.
    features = dataset.frame.drop(columns=[dataset.label_column])
    train = features.iloc[_fold(len(dataset.frame)).train_indices]
    mode = str(train["shape"].mode().iloc[0])
    assert (shapes["actual"] == mode).any()
    assert outcome.result.metrics["impute/induced/baseline/mean_mode/acc_cat"] > 0.0


def test_the_search_also_scores_the_validation_splits_own_gaps() -> None:
    """A search may rank trials by the induced population, the headline, rather than the
    masked one (ADR 0008). On the validation split those are the validation rows' own
    gaps, scored against the complete table as the test ones are, and scoring them must
    not move the masked validation score an existing study ranks by.

    The toy's validation rows (18 to 26) hold three gaps: ``size`` at 20 and 25, ``colour``
    at 21.
    """
    dataset = _dataset()
    np.random.seed(0)
    with_truth, _ = _run(dataset=dataset, sibling=_complete_frame(), score_search_objective=True)
    np.random.seed(0)
    without_truth, _ = _run(dataset=dataset, sibling=None, score_search_objective=True)

    metrics = with_truth.result.metrics
    assert "validation/impute/induced/impute_score" in metrics
    assert (metrics["validation/impute/induced/n_num_cells"], metrics["validation/impute/induced/n_cat_cells"]) == (2, 1)
    assert not any(key.startswith("validation/impute/induced/") for key in without_truth.result.metrics)
    assert not any(key.startswith("validation/impute/induced/baseline/") for key in metrics)
    assert metrics["validation/impute/masked/impute_score"] == without_truth.result.metrics[
        "validation/impute/masked/impute_score"
    ]


def test_the_decode_stage_stops_once_validation_has_not_improved_for_its_patience() -> None:
    """With nothing to learn (a zero learning rate) the validation loss never improves on
    its first epoch, so a patience of three trains four epochs and keeps the first."""
    outcome, tracker = _run(
        hyperparameters=_hyperparameters(EPOCHS_DECODE=20, LR_DECODE=0.0, DECODE_PATIENCE=3)
    )

    assert len(outcome.train_losses) == 4
    assert outcome.result.metrics["decode/epochs_trained"] == 4
    logged = [event.step for event in tracker.metric_events if event.key == "decode/val_loss"]
    assert logged == [0, 1, 2, 3]


def test_a_patience_that_never_runs_out_changes_nothing() -> None:
    """Early stopping is only a way to end the loop: a run it never stops is the run
    without it, to the last digit."""
    np.random.seed(0)
    without, _ = _run(hyperparameters=_hyperparameters(EPOCHS_DECODE=6))
    np.random.seed(0)
    patient, _ = _run(hyperparameters=_hyperparameters(EPOCHS_DECODE=6, DECODE_PATIENCE=100))

    assert list(patient.train_losses) == list(without.train_losses)
    shared = {k: v for k, v in without.result.metrics.items()}
    assert {k: patient.result.metrics[k] for k in shared} == shared
    assert "decode/epochs_trained" not in without.result.metrics


def test_the_propensity_weighting_hands_the_folds_weights_to_the_decode_masks(monkeypatch) -> None:
    """E65. With ``DECODE_MASK_WEIGHTING propensity`` the decode stage's epoch masker gets the
    training fold's propensity weights, one per cell; by default it gets none and draws as before."""
    from src.training import decoding

    seen: list = []
    real = decoding.EpochMasker

    def recording(embedder, frame, device, weights=None, row_rates=None):
        seen.append((frame.shape, weights, row_rates))
        return real(embedder, frame, device, weights=weights, row_rates=row_rates)

    monkeypatch.setattr(decoding, "EpochMasker", recording)
    dataset = _dataset()
    # ``MASK_RULE row`` reaches the same training masker, with its rates and no weights.
    arms = ({"DECODE_MASK_WEIGHTING": "propensity"}, {"DECODE_MASK_WEIGHTING": "uniform"}, {"MASK_RULE": "row", "MASK_RATE_MIN": 0.2, "MASK_RATE_MAX": 0.6})
    for arm in arms:
        np.random.seed(0)
        train_and_evaluate_decoder(
            dataset=dataset, fold=_fold(len(dataset.frame)), pretraining=_pretrained(dataset),
            hyperparameters=_hyperparameters(EPOCHS_DECODE=1, **arm), device=torch.device("cpu"),
            tracker=BufferedFoldTracker(), seed=42, fold_ordinal=1, complete_sibling=_complete_frame(),
        )
    (shape, weights, no_rates), (_, none, uniform_rates), (_, row_weights, row_rates) = seen
    assert isinstance(weights, np.ndarray) and weights.shape == shape
    assert none is None and no_rates is None and uniform_rates is None
    assert row_weights is None and row_rates == (0.2, 0.6)


@pytest.mark.parametrize(("checkpoint", "population", "series_key"), [("induced", "induced", "decode/val_induced_score"), ("masked", "masked", "decode/val_masked_score")])
def test_a_run_that_ranks_by_the_distributional_score_keeps_the_epoch_it_names(checkpoint: str, population: str, series_key: str) -> None:
    """``DECODE_METRIC dist_score`` (imputation-protocol/51): the per-epoch score the checkpoint
    watches is the distributional one, equal at the kept epoch to what the pandas path computes on
    the same cells, and the run logs it beside ``impute_score``. A run that does not ask carries no
    such key."""
    dataset = _dataset()
    np.random.seed(0)
    asked, tracker = _run(
        dataset=dataset, sibling=_complete_frame(), score_search_objective=True,
        hyperparameters=_hyperparameters(EPOCHS_DECODE=6, DECODE_CHECKPOINT=checkpoint, DECODE_METRIC="dist_score"),
    )
    np.random.seed(0)
    plain, plain_tracker = _run(
        dataset=dataset, sibling=_complete_frame(), score_search_objective=True,
        hyperparameters=_hyperparameters(EPOCHS_DECODE=6, DECODE_CHECKPOINT=checkpoint),
    )

    metrics = asked.result.metrics
    series = {event.step: event.value for event in tracker.metric_events if event.key == series_key}
    assert sorted(series) == list(range(6))
    kept = min(series, key=lambda epoch: (series[epoch], epoch))
    assert series[kept] == pytest.approx(metrics[f"validation/impute/{population}/dist_score"], abs=1e-9)
    for prefix in ("impute/masked", "impute/induced", "validation/impute/masked", "validation/impute/induced"):
        assert f"{prefix}/dist_score" in metrics and f"{prefix}/impute_score" in metrics
    # The same trajectory: only the kept epoch may differ.
    assert asked.train_losses == plain.train_losses
    assert not any("dist_score" in key or "wd_num_z" in key or "tv_cat" in key for key in plain.result.metrics)
    plain_series = {event.step: event.value for event in plain_tracker.metric_events if event.key == series_key}
    assert plain_series != series


def test_a_training_row_cap_shrinks_what_the_model_trains_on_and_not_what_the_bar_is_fit_on(monkeypatch) -> None:
    """mimic/15. Under ``TRAIN_ROWS`` the decode stage's masker gets the capped rows, while the
    baseline imputers still get the fold's whole training split, so the scores keep their units."""
    from src.training import decoding

    masked: list[int] = []
    fitted: list[int] = []
    real_masker, real_scorer = decoding.EpochMasker, decoding.BaselineScorer

    def masker(embedder, frame, device, weights=None, row_rates=None):
        masked.append(len(frame))
        return real_masker(embedder, frame, device, weights=weights, row_rates=row_rates)

    def scorer(frame, *rest):
        fitted.append(len(frame))
        return real_scorer(frame, *rest)

    monkeypatch.setattr(decoding, "EpochMasker", masker)
    monkeypatch.setattr(decoding, "BaselineScorer", scorer)
    _run(hyperparameters=_hyperparameters(EPOCHS_DECODE=1, TRAIN_ROWS=10))
    _run(hyperparameters=_hyperparameters(EPOCHS_DECODE=1))
    assert masked == [10, 18]
    assert fitted == [18, 18]


@pytest.mark.parametrize(("checkpoint", "population", "series_key"), [("induced", "induced", "decode/val_induced_score"), ("masked", "masked", "decode/val_masked_score")])
def test_a_run_that_ranks_by_the_class_conditional_score_keeps_the_epoch_it_names(checkpoint: str, population: str, series_key: str) -> None:
    """``DECODE_METRIC impute_score_classcond`` (imputation-protocol/70): the per-epoch score the
    checkpoint watches divides by the class-conditional fill's errors, equal at the kept epoch to
    what the pandas path computes on the same cells, and the run logs it beside ``impute_score`` for
    the model and for every baseline. A run that does not ask carries no such key."""
    dataset = _dataset()
    np.random.seed(0)
    asked, tracker = _run(
        dataset=dataset, sibling=_complete_frame(), score_search_objective=True,
        hyperparameters=_hyperparameters(EPOCHS_DECODE=6, DECODE_CHECKPOINT=checkpoint, DECODE_METRIC="impute_score_classcond"),
    )
    np.random.seed(0)
    plain, _ = _run(
        dataset=dataset, sibling=_complete_frame(), score_search_objective=True,
        hyperparameters=_hyperparameters(EPOCHS_DECODE=6, DECODE_CHECKPOINT=checkpoint),
    )

    metrics = asked.result.metrics
    series = {event.step: event.value for event in tracker.metric_events if event.key == series_key}
    kept = min(series, key=lambda epoch: (series[epoch], epoch))
    assert series[kept] == pytest.approx(metrics[f"validation/impute/{population}/impute_score_classcond"], abs=1e-9)
    for prefix in ("impute/masked", "impute/induced", "validation/impute/masked", "validation/impute/induced"):
        assert f"{prefix}/impute_score_classcond" in metrics and f"{prefix}/impute_score" in metrics
    for prefix in ("impute/masked", "impute/induced"):
        plain_bar = {key for key in metrics if key.startswith(f"{prefix}/baseline/") and key.endswith("/impute_score")}
        assert plain_bar and all(f"{key}_classcond" in metrics for key in plain_bar)
        assert f"{prefix}/classcond_naive_rmse_num_z" in metrics and f"{prefix}/classcond_naive_error_cat" in metrics
    # The same trajectory and the same errors: only the kept epoch and the new keys may differ.
    assert asked.train_losses == plain.train_losses
    assert not any("classcond" in key for key in plain.result.metrics)

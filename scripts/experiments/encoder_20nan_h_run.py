"""E231 (ticket imputation-protocol/116, T88): ADR 0018's bigger encoder on MCAR pendigits_20nan and letter_20nan, read
at H (ADR 0024 as amended 2026-12-09), on fresh seeds, on medusa1. ADR 0018 was read at 20nan on K only (E38, at the
256/450 configuration of its day); E229 does not cover 20nan in its block E, and E38 cannot be read again.

    uv run --python 3.11 python -B scripts/experiments/encoder_20nan_h_run.py train <arm> <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/encoder_20nan_h_run.py --todo <queue> <queues>
    uv run --python 3.11 python -B scripts/experiments/encoder_20nan_h_run.py --units
    uv run --python 3.11 python -B scripts/experiments/encoder_20nan_h_run.py --checks [--partial]   # no score
    uv run --python 3.11 python -B scripts/experiments/encoder_20nan_h_run.py --selftest             # no score
    uv run --python 3.11 python -B scripts/experiments/encoder_20nan_h_run.py --read                 # the one read

Arms ``SMALL`` and ``BIG``, E229's block E encoders (``large_tables_h_run.SMALL`` and ``BIG``), each an override over
the variant's own promoted file resolved today (ADR 0036's P600 and ADR 0018's encoder), so BIG is the promoted file and
SMALL the same with the encoder undone, as E218 built its arms; ADR 0024's recipe (``large_tables_h_run.RECIPE``) beside
it. A unit is one variant and seed, SMALL then BIG in one queue, so BIG reads the fold's baselines SMALL cached and both
arms of a pair run on one card (ADR 0035). Two queues (``--todo <q> 2``). ``train`` refuses another machine than
medusa1, a ``QUEUE_STATE`` other than ``STATE``, ``OMP_NUM_THREADS`` other than 4 and a missing CUDA device. A cell is
done when its cross-validation summary is written, so relaunching resumes. Launch through ``c15_queue.sh`` with
``QUEUE_RUNNER``, ``QUEUE_STATE`` and ``QUEUE_THREADS=4``, from a login shell. ``--read`` reruns the full checks and
refuses a partial set. Run from the checkout root.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import socket
import sqlite3
import sys
import tempfile
from argparse import Namespace
from pathlib import Path
from typing import TYPE_CHECKING

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import large_tables_h_run as e229  # noqa: E402  (frozen; constants and its two config checks)

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    from numpy.typing import NDArray

EXPERIMENT = "encoder-20nan-h-2026-12-14"
STATE = Path("/scratch/diogoneiss/trident-2026-12-14-encoder-20nan-h")
HOST = "medusa"  # socket.gethostname() on medusa1, and the store's ``host`` tag
ARMS = {"SMALL": e229.SMALL, "BIG": e229.BIG}  # (first, second): BIG − SMALL is the primary
VARIANTS = ("pendigits_20nan", "letter_20nan")
SEEDS = (2342, 3453, 4564)  # in no store run, ticket, plan or script on 2026-12-14 (ticket 116, Seeds)
RECORD_SEEDS = (2468, 3579)  # E104's P600 cells at 20nan on medusa1, whose configuration BIG must equal
Unit = tuple[str, int]  # variant, seed
# letter's unit costs about three to four times pendigits', so the split is 2 letter + 1 pendigits against 1 + 2;
# queue 2 opens on pendigits so the first complete pair (--checks --partial, no smoke) comes after about 25 minutes
QUEUES: dict[int, list[Unit]] = {1: [("letter_20nan", 2342), ("letter_20nan", 3453), ("pendigits_20nan", 4564)],
                                 2: [("pendigits_20nan", 2342), ("letter_20nan", 4564), ("pendigits_20nan", 3453)]}
UNITS = [unit for q in sorted(QUEUES) for unit in QUEUES[q]]
Cell = tuple[str, int, str]  # variant, seed, arm
SESOI = 0.01  # on the per-fold relative difference, E229's (``large_tables_h_report.relative``)
RULE = ("holds if BIG is better on both and worse on none; does not hold if better on neither, or worse on any; partial "
        "otherwise (E121's rule for ADR 0018 at 20nan, as E218 block B read it at H)")


def configuration(arm: str, variant: str) -> dict[str, object]:
    """The variant's promoted file resolved today with the arm's encoder; the recipe is passed beside it and wins."""
    from src.training.config import build_training_parser, logged_hyperparameters, resolve_training_request

    plain = build_training_parser().parse_args(["--dataset_name", variant, "--task", "imputation"])
    return {**logged_hyperparameters(resolve_training_request(plain)), **ARMS[arm]}


def cell_dir(arm: str, variant: str, seed: int) -> Path:
    return STATE / "results" / f"{variant}_s{seed}_{arm}"


def runs_of(arm: str, variant: str, seed: int) -> list[Path]:
    """Finished runs only: a run that died leaves its timestamp directory but no cross-validation summary."""
    return [s.parents[1] for s in (cell_dir(arm, variant, seed) / variant).glob("*/metrics/cv_summary.json")]


def request(arm: str, variant: str, seed: int) -> Namespace:
    out = cell_dir(arm, variant, seed)
    return Namespace(dataset_name=variant, label_column="class", output_dir=str(out), metrics_dir=str(out / "metrics"),
                     disable_mlflow=False, plot_losses=False, save_model=False, seed=seed, cv_folds=5, task="imputation",
                     mlflow_tags={"experiment": EXPERIMENT, "arm": arm}, hyperparams_override=configuration(arm, variant), **e229.RECIPE)


def expected(arm: str, variant: str, seed: int) -> dict[str, object]:
    """The ``hyperparameters.json`` a cell must write: the namespace ``train`` passes, resolved."""
    from src.training.config import complete_configuration, resolve_training_request

    return complete_configuration(resolve_training_request(request(arm, variant, seed)).hyperparameters, "imputation")


def _guard() -> None:
    if socket.gethostname() != HOST:  # medusa1 only (gorgona8 lost since 2026-12-12; ADR 0035, one machine)
        sys.exit(f"E231 runs on medusa1 only, not {socket.gethostname()}")
    if os.environ.get("QUEUE_STATE") != str(STATE):  # c15_queue.sh writes progress.log and logs there
        sys.exit(f"QUEUE_STATE is {os.environ.get('QUEUE_STATE')!r}, not {STATE}")


def train(arm: str, variant: str, seed: int) -> None:
    import torch

    from train import main as train_main

    if arm not in ARMS or (variant, seed) not in UNITS:
        sys.exit(f"{arm} {variant} seed {seed} is not a cell of E231 (--units)")
    _guard()
    if os.environ.get("OMP_NUM_THREADS") != e229.THREADS:  # c15_queue.sh exports it from QUEUE_THREADS
        sys.exit(f"OMP_NUM_THREADS is {os.environ.get('OMP_NUM_THREADS')!r}, not {e229.THREADS}: launch with QUEUE_THREADS={e229.THREADS}")
    if not torch.cuda.is_available():  # a lost GPU would otherwise train the cell on the CPU, silently
        sys.exit("no CUDA device: the cell is not run")
    train_main(request(arm, variant, seed), return_metrics=True)
    print("CELL_DONE", arm, variant, seed, flush=True)


def todo(which: int, queues: int) -> None:
    _guard()
    if queues != len(QUEUES) or which not in QUEUES:
        sys.exit(f"E231 has queues 1 to {len(QUEUES)}, not {which} of {queues}")
    for variant, seed in QUEUES[which]:
        for arm in ARMS:
            if not runs_of(arm, variant, seed):
                print(arm, variant, seed)


def store_checks(cells: list[Cell]) -> None:
    """One FINISHED parent per cell under the tag, host medusa, loss/none/0, none RUNNING, its mirror (read-only)."""
    store = sqlite3.connect("file:mlflow.db?mode=ro", uri=True, timeout=30)
    rows = store.execute(
        """select r.run_uuid, r.status, r.lifecycle_stage, d.value, s.value, a.value, coalesce(h.value, ''), coalesce(c.value, ''),
                  coalesce(k.value, ''), coalesce(q.value, '')
           from runs r
           join tags x on x.run_uuid = r.run_uuid and x.key = 'experiment' and x.value = ?
           join tags d on d.run_uuid = r.run_uuid and d.key = 'dataset'
           join tags s on s.run_uuid = r.run_uuid and s.key = 'seed'
           join tags a on a.run_uuid = r.run_uuid and a.key = 'arm'
           join tags p on p.run_uuid = r.run_uuid and p.key = 'run_role' and p.value = 'parent'
           join tags m on m.run_uuid = r.run_uuid and m.key = 'is_mirror' and m.value = 'false'
           left join tags h on h.run_uuid = r.run_uuid and h.key = 'host'
           left join tags c on c.run_uuid = r.run_uuid and c.key = 'decode_checkpoint'
           left join tags k on k.run_uuid = r.run_uuid and k.key = 'decode_calibration'
           left join tags q on q.run_uuid = r.run_uuid and q.key = 'decode_patience'""", (EXPERIMENT,)).fetchall()
    mirrors = [value for (value,) in store.execute("select value from tags where key = 'source_run_id'")]
    for variant, seed, arm in cells:
        mine = [row for row in rows if (row[3], int(row[4]), row[5]) == (variant, seed, arm)]
        done = [row for row in mine if row[1:3] == ("FINISHED", "active")]
        assert len(done) == 1 and not [row for row in mine if row[1] == "RUNNING"], (arm, variant, seed, [row[1] for row in mine])
        assert done[0][6:] == (HOST, "loss", "none", "0"), (arm, variant, seed, done[0][6:])
        assert mirrors.count(done[0][0]) == 1, (arm, variant, seed, "mirror")


def checks(partial: bool = False, store: bool = True) -> dict[Cell, pd.DataFrame]:
    """No score: one finished run per cell, its configuration exactly as ``train`` resolves it, five folds, every column
    the read uses with no null, the readout keys as report_common resolves them, the bar resolved, the pair's arms
    apart only in the encoder (E229's ``pair_check``), baselines equal within the pair (a count), the store."""
    import numpy as np

    from scripts.experiments import large_tables_h_report as rep
    from scripts.experiments import report_common

    frames: dict[Cell, pd.DataFrame] = {}
    configurations: dict[Cell, dict[str, object]] = {}
    for variant, seed in UNITS:
        for arm in ARMS:
            hits = runs_of(arm, variant, seed)
            if partial and not hits:
                continue
            if len(hits) != 1:
                sys.exit(f"{arm} {variant} seed {seed}: {len(hits)} finished runs; only --checks --partial takes an incomplete study")
            cell = (variant, seed, arm)
            configurations[cell] = json.loads((hits[0] / "hyperparameters.json").read_text())
            assert configurations[cell] == expected(arm, variant, seed), cell
            frame = rep.table(hits[0])
            assert len(frame) == 5, (cell, len(frame))
            missing = [c for c in rep.USED if c not in frame or frame[c].isna().any()]
            assert not missing, (cell, "missing or null", missing)
            for (readout, population), key in rep.READOUTS.items():
                assert report_common.readout_key(frame.columns, "loss", readout, population, "impute_score") == key, (cell, readout)
            report_common.opponent(frame, "bar")  # raises on a baseline no class names; nothing printed
            frames[cell] = frame
    pairs = [(v, s) for v, s in UNITS if all((v, s, arm) in frames for arm in ARMS)]
    for v, s in pairs:
        e229.pair_check("E", v, configurations[(v, s, "SMALL")], configurations[(v, s, "BIG")])
    same = sum(all(np.array_equal(frames[(v, s, "BIG")][c].to_numpy(), frames[(v, s, "SMALL")][c].to_numpy())
                   for c in frames[(v, s, "SMALL")].columns if "/baseline/" in c) for v, s in pairs)
    if store:
        store_checks(list(frames))
    print(f"checks passed: {len(frames)} of {2 * len(UNITS)} cells, five folds each, each hyperparameters.json as train resolves "
          f"it (loss, none, DECODE_PATIENCE 0); the {len(rep.USED)} columns the read uses present with no null, H, K and KC keys "
          f"as report_common resolves them, the bar resolved; the pair's arms apart in the encoder only on {len(pairs)} of "
          f"{len(pairs)} complete pairs, baselines equal within the pair on {same}; store: "
          + (f"one FINISHED parent, host {HOST}, loss/none/0, none RUNNING, its mirror, for each of the {len(frames)}" if store else "not checked"))
    return frames


def reading(calls: list[str]) -> str:
    """E121's two-variant rule (ticket 50), "holds" as E218 block B read it at H."""
    assert len(calls) == len(VARIANTS), calls
    better, worse = calls.count("better"), calls.count("worse")
    return "holds" if better == 2 and not worse else "does not hold" if better == 0 or worse else "partial"


def read(store: bool = True) -> None:
    import numpy as np

    from scripts.experiments import large_tables_h_report as rep
    from scripts.experiments import report_common

    frames = checks(partial=False, store=store)

    def col(arm: str, variant: str, key: str) -> list[NDArray[np.float64]]:
        return [frames[(variant, seed, arm)][key].to_numpy(dtype=float) for seed in SEEDS]

    print(f"\n## E231: BIG − SMALL on impute/induced/impute_score at H (loss checkpoint, no calibration), relative to SMALL, "
          f"seeds {list(SEEDS)}, 15 fold pairs a variant ({report_common.RULE}, SESOI {SESOI})")
    calls = []
    for variant in VARIANTS:
        h = "impute/induced/impute_score"
        print(f"\n{variant}")
        masked = float(np.mean([np.mean((b - s) / s) for b, s in zip(col("BIG", variant, "impute/masked/impute_score"),
                                                                       col("SMALL", variant, "impute/masked/impute_score"))]))
        calls.append(rep.relative("PRIMARY BIG − SMALL impute_score at H", col("BIG", variant, h), col("SMALL", variant, h),
                                  f"; secondary, masked {masked:+.2%}"))
        print("  beside, no call:")
        for label, family in rep.BESIDE.items():
            rep.relative(f"BIG − SMALL impute_score at {label}", col("BIG", variant, f"impute/induced/{family}/impute_score"),
                         col("SMALL", variant, f"impute/induced/{family}/impute_score"))
        for arm in ARMS:
            for label, family in rep.BESIDE.items():
                rep.absolute(f"{arm}: H − {label} impute_score", col(arm, variant, h), col(arm, variant, f"impute/induced/{family}/impute_score"))
            bar = [report_common.opponent(frames[(variant, seed, arm)], "bar") for seed in SEEDS]
            rep.absolute(f"{arm} at H − bar ({', '.join(sorted({name for name, _ in bar}))}) impute_score", col(arm, variant, h),
                         [values for _, values in bar])
            for criterion in ("loss", "induced"):
                epochs = np.concatenate(col(arm, variant, f"decode/{criterion}_checkpoint_epoch"))
                print(f"  {arm}: {criterion} checkpoint epoch per fold {epochs.min():.0f} to {epochs.max():.0f} (median {np.median(epochs):.0f})")
            hours = sum(float(frames[(variant, seed, arm)]["total_seconds"].sum()) for seed in SEEDS) / 3600 / len(SEEDS)
            print(f"  {arm}: {hours:.2f} h per run (folds' total_seconds)")
    print(f"\nPRIMARY (E231, BIG − SMALL at H): {report_common.tally(calls)} of {len(calls)} -> {reading(calls)}\n  ({RULE})")


def _refusals() -> None:
    """``train``'s and ``todo``'s refusals, each asserted to exit with its message; ``train.main`` is replaced by a
    function that raises, so no call here can train even if a guard were missing."""
    import torch

    import train as entry

    def forbidden(*_: object, **__: object) -> None:
        raise AssertionError("a refusal let train() reach train.main")

    def exits(text: str, call: object, *args: object) -> None:
        assert callable(call)
        try:
            call(*args)
        except SystemExit as raised:
            assert text in str(raised.code), (text, raised.code)
        else:
            raise AssertionError(f"no refusal: {text}")

    variant, seed = UNITS[0]
    kept = (entry.main, {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "QUEUE_STATE")}, torch.cuda.is_available, socket.gethostname)
    entry.main = forbidden
    try:
        os.environ["QUEUE_STATE"], os.environ["OMP_NUM_THREADS"] = str(STATE), e229.THREADS
        socket.gethostname = lambda: HOST
        exits("is not a cell of", train, "SMALL", variant, 1)
        exits("is not a cell of", train, "P600", variant, seed)
        socket.gethostname = lambda: "gorgona8"
        exits("medusa1 only", train, "SMALL", variant, seed)
        exits("medusa1 only", todo, 1, 2)
        socket.gethostname = lambda: HOST
        os.environ["QUEUE_STATE"] = str(STATE.parent / "not-e231")
        exits("QUEUE_STATE is", train, "SMALL", variant, seed)
        exits("QUEUE_STATE is", todo, 1, 2)
        os.environ["QUEUE_STATE"] = str(STATE)
        for threads in (None, "2"):
            if threads is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = threads
            exits("OMP_NUM_THREADS is", train, "SMALL", variant, seed)
        os.environ["OMP_NUM_THREADS"] = e229.THREADS
        torch.cuda.is_available = lambda: False
        exits("no CUDA device", train, "SMALL", variant, seed)
        for which, queues in ((0, 2), (3, 2), (1, 4)):
            exits("has queues 1 to", todo, which, queues)
    finally:
        entry.main, torch.cuda.is_available, socket.gethostname = kept[0], kept[2], kept[3]
        for key, value in kept[1].items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _synthetic(state: Path, factor: dict[str, float]) -> None:
    """Every cell's run in a scratch state, BIG's H scores ``factor[variant]`` times SMALL's; numbers made up."""
    import numpy as np
    import pandas as pd

    from scripts.experiments import large_tables_h_report as rep

    rng = np.random.default_rng(0)
    for variant, seed in UNITS:
        base = 0.5 + 0.01 * np.arange(5) + rng.normal(0, 0.01, 5)
        for arm in ARMS:
            directory = state / "results" / f"{variant}_s{seed}_{arm}" / variant / "20261214_000000"
            (directory / "metrics").mkdir(parents=True)
            (directory / "metrics" / "cv_summary.json").write_text("{}")
            (directory / "hyperparameters.json").write_text(json.dumps(expected(arm, variant, seed)))
            score = base * (factor[variant] if arm == "BIG" else 1.0) * (1 + rng.normal(0, 0.002, 5))
            frame = pd.DataFrame({"fold": np.arange(1, 6), **{c: base for c in rep.USED}, "impute/induced/impute_score": score,
                                  "impute/induced/baseline/mean_mode/impute_score": base + 0.1})
            frame.to_csv(directory / "metrics" / "raw_fold_metrics.csv", index=False)
        (state / "results" / f"{variant}_s{seed}_SMALL" / variant / "20261213_235959").mkdir()  # a dead run beside: ignored


def selftest() -> None:
    """No score: everything here is structure, resolution, or made-up numbers in a scratch directory."""
    global STATE
    from src.training.config import complete_configuration, resolve_training_request

    assert not e229.SMOKE, "unset LARGE_TABLES_H_SMOKE: E229's smoke changes the configuration checks"
    assert len(UNITS) == len(set(UNITS)) == 6 and set(UNITS) == {(v, s) for v in VARIANTS for s in SEEDS}
    assert all(len(QUEUES[q]) == 3 and sum(v == "letter_20nan" for v, _ in QUEUES[q]) == (2 if q == 1 else 1) for q in (1, 2))
    assert QUEUES[2][0][0] == "pendigits_20nan"  # the first complete pair, for the first --checks --partial
    # fresh: no run of these variants at these seeds in the store, but this study's own
    store = sqlite3.connect("file:mlflow.db?mode=ro", uri=True, timeout=30)
    used = store.execute(
        f"""select count(*) from tags d join tags s on s.run_uuid = d.run_uuid and s.key = 'seed'
            where d.key = 'dataset' and d.value in ({','.join('?' * len(VARIANTS))}) and s.value in ({','.join('?' * len(SEEDS))})
            and d.run_uuid not in (select run_uuid from tags where key = 'experiment' and value = ?)""",
        (*VARIANTS, *map(str, SEEDS), EXPERIMENT)).fetchone()[0]
    assert used == 0, f"{used} store runs already on these variants and seeds"
    records = 0
    for variant, seed in UNITS:
        logged = {}
        for arm in ARMS:  # the recipe wins over the override and over ``auto``
            resolved = resolve_training_request(request(arm, variant, seed))
            values = resolved.hyperparameters
            assert (resolved.config_source, values.decode_checkpoint, values.decode_calibration) == ("override", "loss", "none"), (arm, variant)
            assert resolved.score_induced_checkpoint and resolved.score_calibrated and resolved.runtime.tracking_enabled, (arm, variant)
            assert values.decode_patience == 0, (arm, variant)  # the decode trains every epoch whatever the checkpoint
            logged[arm] = complete_configuration(values, "imputation")
        e229.pair_check("E", variant, logged["SMALL"], logged["BIG"])  # the encoder only, over P600 (1024, 600)
        own = request("BIG", variant, seed)  # ADR 0018 and 0036: BIG is the variant's promoted file
        del own.hyperparams_override
        plain = resolve_training_request(own)
        assert plain.config_source.endswith(f"{variant}.imputation.json"), plain.config_source
        assert complete_configuration(plain.hyperparameters, "imputation") == logged["BIG"], variant
        for pinned in RECORD_SEEDS:  # and equals E104's P600 at 20nan (E229 block P's P600 arm) but for the readout
            if e229.recorded_runs("P", "P600", variant, pinned):
                e229.check_configuration(logged["BIG"], "P", "P600", variant, pinned)
                records += 1
    b, n, w, e = "better", "none", "worse", "equivalent"
    assert [reading(c) for c in ([b, b], [b, n], [b, e], [n, n], [b, w], [w, w], [e, e])] == [
        "holds", "partial", "partial", "does not hold", "does not hold", "does not hold", "does not hold"]
    import numpy as np

    from scripts.experiments import report_common

    assert report_common.verdict([np.linspace(-0.051, -0.049, 5)] * 3, sesoi=SESOI).call == "better"  # the direction: lower is better
    _refusals()
    kept = STATE
    try:
        with tempfile.TemporaryDirectory() as directory:
            STATE = Path(directory) / "empty"
            try:
                checks(store=False)
            except SystemExit as raised:
                assert "0 finished runs" in str(raised.code), raised.code
            else:
                raise AssertionError("--checks took an empty study")
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                checks(partial=True, store=False)
            assert "checks passed: 0 of 12 cells" in printed.getvalue(), printed.getvalue()
            for name, factor, call in (("both better", {"pendigits_20nan": 0.95, "letter_20nan": 0.95}, "holds"),
                                       ("one better", {"pendigits_20nan": 0.95, "letter_20nan": 1.0}, "partial"),
                                       ("one worse", {"pendigits_20nan": 0.95, "letter_20nan": 1.05}, "does not hold")):
                STATE = Path(directory) / name
                _synthetic(STATE, factor)
                with contextlib.redirect_stdout(io.StringIO()) as printed:
                    read(store=False)
                found = re.findall(r"^PRIMARY \(E231[^\n]*-> ([\w ]+)$", printed.getvalue(), re.M)
                assert found == [call], (name, found)
                assert "checks passed: 12 of 12 cells" in printed.getvalue() and "baselines equal within the pair on 6" in printed.getvalue()
    finally:
        STATE = kept
    print(f"selftest passed: 6 units, 12 cells, each once in 2 queues (letter 2 and 1); seeds {list(SEEDS)} in no store run on "
          f"these variants; both arms resolve as override with loss, none, DECODE_PATIENCE 0 and both score flags; the arms apart "
          f"in the encoder only (E229's pair_check, block E); BIG equal to the promoted file and, on {records} of "
          f"{len(UNITS) * len(RECORD_SEEDS)} unit-record pairs, to E104's P600 record at 20nan but for the readout; E121's rule "
          f"as a truth table; the refusals of train and todo; --checks refuses an empty state; on made-up scores (a dead run "
          f"beside each SMALL) the read gives holds, partial and does not hold where built to")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["train"] and len(argv) == 4:
        train(argv[1], argv[2], int(argv[3]))
    elif argv[:1] == ["--todo"] and len(argv) == 3:
        todo(int(argv[1]), int(argv[2]))
    elif argv == ["--units"]:
        for q in sorted(QUEUES):
            for variant, seed in QUEUES[q]:
                print(q, variant, seed)
    elif argv in (["--checks"], ["--checks", "--partial"]):
        checks(partial=argv == ["--checks", "--partial"])
    elif argv == ["--read"]:
        read()
    elif argv == ["--selftest"]:
        selftest()
    else:
        sys.exit(__doc__)

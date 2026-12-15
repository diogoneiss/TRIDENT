"""E210's one read (docs/tickets/imputation-protocol/97-wide-table-tabpfn.md): the imputation default against TabPFN v2
on ``gas-drift`` at 20 to 80nan.

    uv run --python 3.11 python -B scripts/experiments/wide_tabpfn_report.py --check      # no score
    uv run --python 3.11 python -B scripts/experiments/wide_tabpfn_report.py              # the read, once
    uv run --python 3.11 python -B scripts/experiments/wide_tabpfn_report.py --selftest   # fabricated data

Sources, each pair (variant, seed) from one machine (ADR 0035): seeds 42 and 7 are E190's runs
(``E190_STATE``) against ``STATE/tabpfn``, both on gorgona8; seed 13 is E210's own cells and TabPFN files from
medusa1, copied with their ``SHA256SUMS`` into ``STATE/medusa1``. E190's seed-13 runs are not read, except their
``hyperparameters.json``, the reference for seed 13's configuration.

**Primary**, per variant: the default's output on the induced cells (``KC`` at 40nan and above, ``K`` at 20nan,
asserted equal to the run's headline ``impute/induced/impute_score``) minus TabPFN's ``impute_score``, 15 (seed,
fold) pairs, by ``report_common.verdict`` with an equivalence margin of 1% of TabPFN's mean (E176's rule). **Study
call:** "decoder ahead" with "better" on at least 3 of the 4 variants and "worse" on none; "TabPFN ahead" with "worse"
on at least 3 and "better" on none; otherwise "mixed". **Beside, no call:** the same contrast on ``rmse_num_z`` and
``mae_num_z``; the decoder minus the strong tier with TabPFN in it (ADR 0028) and TabPFN minus the strong tier the
runs log (``strong_live``); TabPFN's fit seconds a fold, by seed.

``--check`` prints no score: one finished run and one TabPFN file of five folds per pair; the readout is ``K`` at
20nan and ``KC`` above and equals the headline, and each run's ``hyperparameters.json`` says ``DECODE_CHECKPOINT``
induced and ``DECODE_CALIBRATION`` none at 20nan, gaps above; the store holds exactly one ``FINISHED`` non-mirror
parent per pair under its tag (E190's for seeds on gorgona8, E210's for seed 13 on medusa1) with the pair's ``host``;
every medusa1 file read is in its ``SHA256SUMS`` with that hash; each TabPFN pair's sidecar names its
machine and a GPU, one tabpfn version throughout; seed 13's configuration equals E190's seed-13 run's on every key
both carry; and the cells are the run's own: ``recompute_folds(naive_only=True)`` reproduces each run's mean/mode
``rmse_num_z`` on both populations within 1e-9 (mean/mode only, no learned imputer, so it can run before any
TabPFN file exists), and so does the mean/mode column the TabPFN pass logged on its own cells. The
read runs every check first and refuses on any problem. Run from the checkout root.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tempfile
from collections.abc import Callable
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

E190_STATE = Path("/scratch2/diogoneiss/trident-2026-11-25-wide-standing")
STATE = Path("/scratch2/diogoneiss/trident-2026-12-06-wide-tabpfn")
# wide_table_report imports wide_table_run, which exits without a state directory; E190's is the one it describes
os.environ.setdefault("QUEUE_STATE", str(E190_STATE))

from scripts.backfill_baseline_imputers import TOLERANCE, FoldMetrics, recompute_folds  # noqa: E402
from scripts.experiments import report_common as common  # noqa: E402
from scripts.experiments.tabpfn_report import _with_tabpfn  # noqa: E402
from scripts.experiments.wide_table_report import fold_table  # noqa: E402
from scripts.experiments.wide_tabpfn_run import EXPERIMENT, MACHINE, NAIVE, SEEDS, VARIANTS  # noqa: E402

COPY = "medusa1"  # STATE/medusa1: medusa1's state directory, copied with its SHA256SUMS
POPULATION = "induced"
TABPFN = f"impute/{POPULATION}/baseline/tabpfn"
E190_TAG = "wide-table-standing-2026-11-25"  # wide_table_run.EXPERIMENT for gas-drift
Recompute = Callable[[str, int], FoldMetrics]
Hosts = Callable[[str], dict[tuple[str, int], list[str]]]


def store_hosts(experiment: str) -> dict[tuple[str, int], list[str]]:
    """The ``host`` tag of every finished, non-mirror arm-``K`` parent under ``experiment``, by (variant, seed)."""
    rows = common._store().execute(
        f"""
        select d.value, s.value, coalesce(h.value, '') from runs r
        join tags x on x.run_uuid = r.run_uuid and x.key = 'experiment' and x.value = ?
        join tags d on d.run_uuid = r.run_uuid and d.key = 'dataset'
        join tags s on s.run_uuid = r.run_uuid and s.key = 'seed'
        join tags p on p.run_uuid = r.run_uuid and p.key = 'run_role' and p.value = 'parent'
        join tags a on a.run_uuid = r.run_uuid and a.key = 'arm' and a.value = 'K'
        left join tags h on h.run_uuid = r.run_uuid and h.key = 'host'
        where {common._SOURCE}""",
        (experiment,),
    )
    found: dict[tuple[str, int], list[str]] = {}
    for variant, seed, host in rows:
        found.setdefault((str(variant), int(seed)), []).append(str(host))
    return found


def naive_folds(variant: str, seed: int) -> FoldMetrics:
    with redirect_stdout(io.StringIO()):  # prepare_dataset prints the label mapping
        return recompute_folds(variant, seed, 5, 0.2, [], naive_only=True)


def cells_state(e190: Path, state: Path, seed: int) -> Path:
    return state / COPY if MACHINE[seed] == "medusa" else e190


def tabpfn_dir(state: Path, seed: int) -> Path:
    return state / COPY / "tabpfn" if MACHINE[seed] == "medusa" else state / "tabpfn"


def finished(root: Path, variant: str, seed: int) -> list[Path]:
    """As ``wide_table_run.finished``, under any state directory."""
    return [path.parents[1] for path in (root / "results" / f"{variant}_s{seed}_K" / variant).glob("*/metrics/cv_summary.json")]


def expected(variant: str) -> tuple[str, str]:
    """The readout and ``DECODE_CALIBRATION`` the default gives a variant: uncalibrated at 20nan (ADR 0027)."""
    return ("K", "none") if variant.endswith("_20nan") else ("KC", "gaps")


def readout(frame: pd.DataFrame) -> str:
    """The run's headline: calibrated from 40nan up (ADR 0027), the uncalibrated output at 20nan."""
    return "KC" if f"impute/{POPULATION}/uncalibrated/impute_score" in frame else "K"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(e190: Path, state: Path, recompute: Recompute = naive_folds, store: Hosts = store_hosts) -> list[str]:
    """Every check before the read; prints no score, returns the problems."""
    problems: list[str] = []
    manifest = state / COPY / "SHA256SUMS"
    listed: dict[Path, str] = {}
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            listed[(state / COPY / name.lstrip("*")).resolve()] = digest
    elif "medusa" in MACHINE.values():  # after the fallback (seed 13 on gorgona8) nothing is copied
        problems.append(f"{manifest} missing: medusa1's files were not copied by hash")

    def copied(path: Path) -> None:
        if listed.get(path.resolve()) != _sha(path):  # an empty manifest fails every file, not none
            problems.append(f"{path}: not in SHA256SUMS or a different hash")

    versions: set[str] = set()
    parents = {tag: store(tag) for tag in (E190_TAG, EXPERIMENT)}
    for variant in VARIANTS:
        for seed in SEEDS:
            name, remote = f"{variant} s{seed}", MACHINE[seed] == "medusa"
            tag = EXPERIMENT if remote else E190_TAG
            hosts_logged = parents[tag].get((variant, seed), [])
            if hosts_logged != [MACHINE[seed]]:
                problems.append(f"{name}: store parents under {tag} with hosts {hosts_logged}, not one on {MACHINE[seed]}")
            runs = finished(cells_state(e190, state, seed), variant, seed)
            if len(runs) != 1:
                problems.append(f"{name}: {len(runs)} finished runs")
                continue
            try:
                frame = fold_table(runs[0])
            except AssertionError:
                problems.append(f"{name}: the run's fold table has not five folds")
                continue
            run = common.Run(variant, seed, "", POPULATION)
            if not (common.model(frame, run, readout(frame)) == frame[f"impute/{POPULATION}/impute_score"].to_numpy()).all():
                problems.append(f"{name}: the readout {readout(frame)} is not the run's headline")
            config = json.loads((runs[0] / "hyperparameters.json").read_text())
            settings = (readout(frame), config.get("DECODE_CHECKPOINT"), config.get("DECODE_CALIBRATION"))
            if settings != (expected(variant)[0], POPULATION, expected(variant)[1]):
                problems.append(f"{name}: readout, DECODE_CHECKPOINT, DECODE_CALIBRATION are {settings}, not the default's")
            if remote:
                copied(runs[0] / "metrics" / "raw_fold_metrics.csv")
                copied(runs[0] / "hyperparameters.json")
                reference = finished(e190, variant, seed)
                if len(reference) != 1:
                    problems.append(f"{name}: E190's run, the configuration's reference, not found")
                else:
                    mine = json.loads((runs[0] / "hyperparameters.json").read_text())
                    theirs = json.loads((reference[0] / "hyperparameters.json").read_text())
                    differ = sorted(key for key in mine.keys() & theirs.keys() if mine[key] != theirs[key])
                    if differ:
                        problems.append(f"{name}: configuration differs from E190's on {differ}")
                    print(f"{name}: configuration equal to E190's on {len(mine.keys() & theirs.keys())} keys; "
                          f"added since: {sorted(mine.keys() - theirs.keys())}; gone: {sorted(theirs.keys() - mine.keys())}")
            folds = recompute(variant, seed)
            for population in ("masked", POPULATION):
                key = f"impute/{population}/baseline/mean_mode/rmse_num_z"
                again = np.array([folds[fold][key] for fold in range(1, 6)])
                if key not in frame or np.abs(frame[key].to_numpy(float) - again).max() > TOLERANCE:
                    problems.append(f"{name}: {population} cells are not the run's (mean/mode rmse_num_z not reproduced)")
                else:
                    print(f"{name}: {population} cells are the run's (mean/mode rmse_num_z within {TOLERANCE:g} on 5 folds)")
            csv = tabpfn_dir(state, seed) / f"{variant}_s{seed}.csv"
            sidecar = csv.with_name(f"{variant}_s{seed}.env.json")
            if not csv.exists() or not sidecar.exists():
                problems.append(f"{name}: TabPFN's file or its sidecar missing")
                continue
            theirs_frame = pd.read_csv(csv).sort_values("fold").reset_index(drop=True)
            if sorted(theirs_frame["fold"]) != [1, 2, 3, 4, 5] or not np.isfinite(theirs_frame[f"{TABPFN}/impute_score"]).all():
                problems.append(f"{name}: TabPFN's file has not five finite folds")
            else:
                for population in ("masked", POPULATION):
                    key = f"impute/{population}/{NAIVE}"
                    if key not in theirs_frame or np.abs(theirs_frame[key].to_numpy(float) - frame[key].to_numpy(float)).max() > TOLERANCE:
                        problems.append(f"{name}: TabPFN's {population} cells are not the run's (its mean/mode rmse_num_z)")
                    else:
                        print(f"{name}: TabPFN's {population} cells are the run's (mean/mode rmse_num_z within {TOLERANCE:g})")
            if remote:
                copied(csv)
                copied(sidecar)
            sessions = json.loads(sidecar.read_text())
            hosts = {entry["host"] for entry in sessions}
            if hosts != {MACHINE[seed]} or any(entry["device"] == "cpu" for entry in sessions):
                problems.append(f"{name}: TabPFN ran on {hosts}, devices {[e['device'] for e in sessions]}")
            versions.update(entry["tabpfn"] for entry in sessions)
            print(f"{name}: run {runs[0].name}, readout {readout(frame)}; TabPFN on "
                  + "; ".join(f"{e['host']} {e['device']} torch {e['torch']} tabpfn {e['tabpfn']} {e['environment']} "
                              f"commit {e['commit']} folds {e['computed_folds']}" for e in sessions))
    if len(versions) > 1:
        problems.append(f"more than one tabpfn version: {sorted(versions)}")
    print(f"CHECKS: {len(problems)} problem(s)" + "".join(f"\n  - {p}" for p in problems))
    return problems


def study_call(calls: list[str]) -> str:
    better, worse = calls.count("better"), calls.count("worse")
    if better >= 3 and worse == 0:
        return "decoder ahead"
    if worse >= 3 and better == 0:
        return "TabPFN ahead"
    return "mixed"


def _line(label: str, v: common.Verdict) -> str:
    return (f"  {label}: {v.mean:+.4f} [{v.low:+.4f}, {v.high:+.4f}], by seed "
            + ", ".join(f"{s:+.4f}" for s in v.seeds) + f" -> {v.call}")


def read(e190: Path, state: Path, recompute: Recompute = naive_folds, store: Hosts = store_hosts) -> str:
    problems = check(e190, state, recompute, store)
    if problems:
        sys.exit("the read refuses: the checks above failed")
    calls = {}
    for variant in VARIANTS:
        cells = []
        for seed in SEEDS:
            run = common.Run(variant, seed, "", POPULATION)
            merged = _with_tabpfn([(run, fold_table(finished(cells_state(e190, state, seed), variant, seed)[0]))], tabpfn_dir(state, seed))
            assert merged is not None
            cells.extend(merged)
        own = [common.model(frame, run, readout(frame)) for run, frame in cells]
        theirs = [frame[f"{TABPFN}/impute_score"].to_numpy(float) for _, frame in cells]
        mean = float(np.concatenate(theirs).mean())
        v = common.verdict([a - b for a, b in zip(own, theirs)], 0.01 * mean)
        calls[variant] = v.call
        print(f"{variant}: decoder ({'/'.join(sorted({readout(f) for _, f in cells}))}) {np.concatenate(own).mean():.4f}, "
              f"TabPFN {mean:.4f}, 15 fold pairs")
        print(_line(f"PRIMARY decoder - TabPFN, impute_score (margin {0.01 * mean:.4f})", v))
        for metric in ("rmse_num_z", "mae_num_z"):  # beside, no call
            mine = [common.model(frame, run, readout(frame), POPULATION, metric) for run, frame in cells]
            other = [frame[f"{TABPFN}/{metric}"].to_numpy(float) for _, frame in cells]
            margin = 0.01 * float(np.concatenate(other).mean())
            print(_line(f"beside, decoder - TabPFN, {metric}", common.verdict([a - b for a, b in zip(mine, other)], margin)))
        strong = [common.opponent(frame, "strong", POPULATION) for _, frame in cells]
        live = [common.opponent(frame, "strong_live", POPULATION) for _, frame in cells]
        for label, first, second in (("decoder - strong tier with TabPFN (ADR 0028)", own, strong),
                                     ("TabPFN - strong_live", theirs, live)):
            margin = 0.01 * float(np.concatenate([values for _, values in second]).mean())
            names = sorted({name for name, _ in second})
            print(_line(f"beside, {label}, best by run {names}",
                        common.verdict([a - b for a, (_, b) in zip(first, second)], margin)))
        print("  TabPFN fit seconds a fold, by seed: " + ", ".join(
            f"s{run.seed} ({MACHINE[run.seed]}) {frame[f'{TABPFN}/fit_seconds'].mean():.0f}" for run, frame in cells))
    study = study_call(list(calls.values()))
    print(f"STUDY, decoder against TabPFN v2 over {len(calls)} variants: {common.tally(calls.values())} -> {study} "
          f"(margin 1% of TabPFN's mean)")
    return study


def _fabricate(root: Path) -> tuple[Path, Path, dict[tuple[str, int], float]]:
    """E190's and E210's directories with every column the reader takes; the decoder better than TabPFN by 0.05 at
    20 to 60nan and level at 80nan. Returns the mean/mode values a fake ``recompute_folds`` gives back."""
    rng = np.random.default_rng(1)
    e190, state = root / "e190", root / "state"
    naive: dict[tuple[str, int], float] = {}
    names = (*common.WEAK, *common.STRONG)
    for variant in VARIANTS:
        calibrated = not variant.endswith("_20nan")
        for seed in SEEDS:
            tabpfn = 0.2 + rng.normal(0, 0.005, 5)
            gap = 0.0 if variant.endswith("_80nan") else -0.05
            columns: dict[str, object] = {"fold": [1, 2, 3, 4, 5], "dataset": variant}
            for metric, scale in (("impute_score", 1.0), ("rmse_num_z", 1.0), ("mae_num_z", 0.3)):
                columns[f"impute/induced/{metric}"] = scale * (tabpfn + gap + rng.normal(0, 0.002, 5))
                if calibrated:
                    columns[f"impute/induced/uncalibrated/{metric}"] = scale * (tabpfn + gap + 0.01)
                for k, name in enumerate(names):
                    columns[f"impute/induced/baseline/{name}/{metric}"] = scale * (tabpfn + 0.01 * (k + 1))
            naive[(variant, seed)] = 1.0 + 0.001 * seed  # the masked population's value is 0.1 above it
            for population, offset in (("masked", 0.1), ("induced", 0.0)):
                columns[f"impute/{population}/baseline/mean_mode/rmse_num_z"] = [
                    naive[(variant, seed)] + offset + fold * 1e-4 for fold in range(1, 6)]
            for source in ([e190] if seed != 13 else [e190, state / COPY]):
                run = source / "results" / f"{variant}_s{seed}_K" / variant / "20261206_000000"
                (run / "metrics").mkdir(parents=True)
                pd.DataFrame(columns).to_csv(run / "metrics" / "raw_fold_metrics.csv", index=False)
                (run / "metrics" / "cv_summary.json").write_text("{}")
                config = {"DECODE_CALIBRATION": "gaps" if calibrated else "none", "DECODE_CHECKPOINT": "induced", "LAYERS": 2}
                (run / "hyperparameters.json").write_text(json.dumps(config | ({"NEW_KEY": 0} if source != e190 else {})))
            out = tabpfn_dir(state, seed)
            out.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"variant": variant, "seed": seed, "fold": [1, 2, 3, 4, 5],
                          f"{TABPFN}/impute_score": tabpfn, f"{TABPFN}/rmse_num_z": tabpfn, f"{TABPFN}/mae_num_z": 0.3 * tabpfn,
                          f"{TABPFN}/fit_seconds": 1101.0, "impute/masked/baseline/tabpfn/impute_score": tabpfn,
                          **{key: columns[key] for key in (f"impute/{p}/{NAIVE}" for p in ("masked", "induced"))},
                          }).to_csv(out / f"{variant}_s{seed}.csv", index=False)
            (out / f"{variant}_s{seed}.env.json").write_text(json.dumps([{
                "host": MACHINE[seed], "device": "NVIDIA fake", "torch": "2.11.0", "tabpfn": "9.2.0",
                "environment": {"OMP_NUM_THREADS": "4"}, "commit": "abc", "computed_folds": [1, 2, 3, 4, 5]}]))
    copy = state / COPY
    files = sorted(p for p in copy.rglob("*") if p.is_file())
    (copy / "SHA256SUMS").write_text("".join(f"{_sha(p)}  {p.relative_to(copy)}\n" for p in files))
    return e190, state, naive


def selftest() -> None:
    """The whole read on fabricated directories, and each check refusing what it guards."""
    assert study_call(["better", "better", "better", "none"]) == "decoder ahead"
    assert study_call(["better", "better", "better", "worse"]) == "mixed"
    assert study_call(["worse", "worse", "equivalent", "worse"]) == "TabPFN ahead"
    assert study_call(["better", "better", "none", "none"]) == "mixed"
    with tempfile.TemporaryDirectory() as scratch:
        e190, state, naive = _fabricate(Path(scratch))

        def recompute(masked_offset: float) -> Recompute:
            def folds(variant: str, seed: int) -> FoldMetrics:
                value = naive[(variant, seed)]
                return {fold: {"impute/masked/baseline/mean_mode/rmse_num_z": value + masked_offset + fold * 1e-4,
                               "impute/induced/baseline/mean_mode/rmse_num_z": value + fold * 1e-4} for fold in range(1, 6)}

            return folds

        fixed, other_cells = recompute(0.1), recompute(0.0)
        logged = {E190_TAG: {(v, s): ["gorgona8"] for v in VARIANTS for s in SEEDS},
                  EXPERIMENT: {(v, 13): ["medusa"] for v in VARIANTS}}

        def store(experiment: str) -> dict[tuple[str, int], list[str]]:
            return logged[experiment]

        def refuses(says: str) -> None:
            with redirect_stdout(io.StringIO()):
                problems = check(e190, state, fixed, store)
            assert any(says in p for p in problems), (says, problems)

        with redirect_stdout(io.StringIO()) as printed:
            assert check(e190, state, fixed, store) == []
            study = read(e190, state, fixed, store)
        text = printed.getvalue()
        assert study == "decoder ahead", text
        assert text.count("PRIMARY") == 4 and text.count("-> better") >= 3, text
        # 12 pairs x 2 populations x (recompute, TabPFN's pass), checked twice
        assert text.count("cells are the run's") == 2 * 48 and text.count("TabPFN's induced cells are the run's") == 24, text
        assert "added since: ['NEW_KEY']" in text and "beside, TabPFN - strong_live" in text and "fit seconds" in text

        with redirect_stdout(io.StringIO()):
            assert any("not the run's" in p for p in check(e190, state, other_cells, store))  # cells not reproduced
        logged[EXPERIMENT][("gas-drift_60nan", 13)] = ["medusa", "medusa"]  # a second finished parent
        refuses("store parents")
        logged[EXPERIMENT][("gas-drift_60nan", 13)] = ["medusa"]
        logged[E190_TAG][("gas-drift_80nan", 7)] = ["medusa"]
        refuses("store parents")
        logged[E190_TAG][("gas-drift_80nan", 7)] = ["gorgona8"]
        manifest = state / COPY / "SHA256SUMS"
        kept = manifest.read_text()
        manifest.write_text("")  # an empty manifest fails every medusa1 file
        refuses("SHA256SUMS")
        manifest.write_text(kept)
        tabpfn_csv = state / "tabpfn" / "gas-drift_20nan_s7.csv"
        original = tabpfn_csv.read_text()
        shifted = pd.read_csv(tabpfn_csv)
        shifted[f"impute/induced/{NAIVE}"] += 1e-6
        shifted.to_csv(tabpfn_csv, index=False)
        refuses("TabPFN's induced cells are not the run's")
        tabpfn_csv.write_text(original)
        raw = finished(e190, "gas-drift_40nan", 42)[0] / "metrics" / "raw_fold_metrics.csv"
        uncalibrated = pd.read_csv(raw)
        uncalibrated.drop(columns=[c for c in uncalibrated.columns if "/uncalibrated/" in str(c)]).to_csv(raw, index=False)
        refuses("not the default's")  # a 40nan run read as K
        uncalibrated.to_csv(raw, index=False)
        with redirect_stdout(io.StringIO()):
            assert check(e190, state, fixed, store) == []  # every fault above undone

        target = state / COPY / "tabpfn" / "gas-drift_40nan_s13.csv"
        target.write_text(target.read_text() + "\n")
        refuses("SHA256SUMS")
        sidecar = state / "tabpfn" / "gas-drift_20nan_s42.env.json"
        sidecar.write_text(json.dumps([{**json.loads(sidecar.read_text())[0], "host": "medusa"}]))
        refuses("TabPFN ran on")
        (state / "tabpfn" / "gas-drift_60nan_s7.csv").unlink()
        refuses("missing")
        config = finished(state / COPY, "gas-drift_20nan", 13)[0]
        (config / "hyperparameters.json").write_text(json.dumps({"DECODE_CALIBRATION": "gaps", "LAYERS": 2}))
        refuses("configuration differs")
        try:
            with redirect_stdout(io.StringIO()):
                read(e190, state, fixed, store)
            raise AssertionError("the read did not refuse")
        except SystemExit:
            pass
    print("selftest passed")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    elif sys.argv[1:] == ["--check"]:
        raise SystemExit(1 if check(E190_STATE, STATE) else 0)
    elif sys.argv[1:] == []:
        read(E190_STATE, STATE)
    else:
        sys.exit(__doc__)

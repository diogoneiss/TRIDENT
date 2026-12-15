"""E225's checks and read (docs/tickets/mimic/18-wide-table-matched-steps-h.md): E180's three arms on ``mimic-wide`` at
H, all 27 cells trained fresh on medusa1 (``mimic_wide_steps_h_run.py``).

    uv run --python 3.11 python -B scripts/experiments/mimic_wide_steps_h_report.py --checks [--partial]
    uv run --python 3.11 python -B scripts/experiments/mimic_wide_steps_h_report.py --selftest
    uv run --python 3.11 python -B scripts/experiments/mimic_wide_steps_h_report.py          # the read, once

``--checks`` prints no score. It exits 0 only when, for every cell (``--partial``: every finished one): one finished run
with five folds; ``hyperparameters.json`` with the loss checkpoint, no calibration and ``DECODE_PATIENCE`` 0; a
(variant, seed)'s three arms configured as E180's (the capped arm differing from the full one in ``TRAIN_ROWS`` only,
the matched-steps arm in ``TRAIN_ROWS``, ``EPOCHS_PRE`` and ``EPOCHS_DECODE`` only); H and the readouts beside (M on
the natural table, K and KC on the donor variants) present with no null; the three arms' cell counts equal per fold;
where E180's runs are on the disk (gorgona8), each configuration against its E180 run's (the runner's
``check_configuration``) and the cell counts per fold equal to it; and on gorgona8 while it leads the store
(``sync/role.json``), each cell's one ``FINISHED`` source parent under the tag and its arm with host ``medusa``, tags
``loss``, ``none`` and patience 0, none ``RUNNING`` but those a ``KILLED <run id>`` line of the committed ticket names,
and one mirror. The read runs the full checks, then E180's reading at H (mimic/17's rule, unchanged), the same
contrasts at E180's readout on these cells beside, E180's printed read beside, and each arm against E178's TabPFN means
(not fold-paired). Run from the checkout root.
"""

from __future__ import annotations

import json
import re
import socket
import sqlite3
import subprocess
import sys
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import mimic_report  # noqa: E402  (E180's reading, loss_belongs_to)
from scripts.experiments import mimic_wide_steps_h_run as run  # noqa: E402
from scripts.experiments import report_common  # noqa: E402

TICKET = "docs/tickets/mimic/18-wide-table-matched-steps-h.md"
Floats = NDArray[np.float64]
Frames = dict[tuple[str, str, int], pd.DataFrame]
POPULATION = {run.NATURAL: "masked", "mimic-wide-donor_tmatch_20nan": "induced", "mimic-wide-donor_mcar_20nan": "induced"}
E180_READOUT = {run.NATURAL: "M", "mimic-wide-donor_tmatch_20nan": "K", "mimic-wide-donor_mcar_20nan": "K"}
BESIDE = {run.NATURAL: ("M",), "mimic-wide-donor_tmatch_20nan": ("K", "KC"), "mimic-wide-donor_mcar_20nan": ("K", "KC")}
# E178's TabPFN v2 means on gorgona8 at these seeds and folds (mimic/16's printout), as E180 printed them beside
TABPFN = {run.NATURAL: 0.7644, "mimic-wide-donor_tmatch_20nan": 0.9662, "mimic-wide-donor_mcar_20nan": 0.7216}
# E180's primaries' reading at its readout (mimic/17's Outcome, gorgona8), printed beside, never tested against
E180_READ = {run.NATURAL: "rows", "mimic-wide-donor_tmatch_20nan": "rows", "mimic-wide-donor_mcar_20nan": "rows"}
NAMES = (("F", ""), ("C", "10k"), ("S", "10kS"))
KILLED_LINE = re.compile(r"^KILLED ([0-9a-f]{32})$", re.M)


def arms(variant: str) -> dict[str, str]:
    """E180's arm names of a variant by role: F full, C capped, S capped at the full table's steps."""
    base = next(arm for arm, v in run.WIDE_CELLS if v == variant)
    return {name: base + suffix for name, suffix in NAMES}


def frame_of(arm: str, variant: str, seed: int) -> pd.DataFrame | None:
    runs = run.finished(arm, variant, seed)
    if not runs:
        return None
    assert len(runs) == 1, (arm, variant, seed, f"{len(runs)} finished runs")
    frame = pd.read_csv(runs[0] / "metrics" / "raw_fold_metrics.csv").sort_values("fold").reset_index(drop=True)
    assert list(frame["fold"]) == [1, 2, 3, 4, 5], (arm, variant, seed)
    return frame


def keys(variant: str, columns: Collection[str]) -> list[str]:
    population = POPULATION[variant]
    return [report_common.readout_key(columns, "loss", r, population, "impute_score") for r in ("H", *BESIDE[variant])]


def counts(frame: pd.DataFrame, variant: str) -> list[tuple[int, int]]:
    p = POPULATION[variant]
    return list(zip(frame[f"impute/{p}/n_num_cells"].astype(int), frame[f"impute/{p}/n_cat_cells"].astype(int)))


def config_of(arm: str, variant: str, seed: int) -> dict[str, object]:
    return dict(json.loads((run.finished(arm, variant, seed)[0] / "hyperparameters.json").read_text()))


def check_cells(found: Frames, recorded: bool) -> None:
    """Every check but the store's, on the found cells."""
    for (arm, variant, seed), frame in found.items():
        conf = config_of(arm, variant, seed)
        assert (conf["DECODE_CHECKPOINT"], conf["DECODE_CALIBRATION"], conf["DECODE_PATIENCE"]) == ("loss", "none", 0), (arm, variant, seed)
        assert not frame[keys(variant, frame.columns)].isna().any().any(), (arm, variant, seed, "null")
        if recorded:
            run.check_configuration(conf, arm, variant, seed)
            theirs = pd.read_csv(run.recorded_run(arm, variant, seed) / "metrics" / "raw_fold_metrics.csv").sort_values("fold")
            assert counts(frame, variant) == counts(theirs, variant), (arm, variant, seed, "cell counts against E180's run")
    for variant in POPULATION:
        roles = arms(variant)
        for seed in run.SEEDS:
            present = {name: (arm, variant, seed) for name, arm in roles.items() if (arm, variant, seed) in found}
            if len(present) < 2:
                continue
            confs = {name: config_of(*cell) for name, cell in present.items()}
            if "F" in confs:
                for name, allowed in (("C", {"TRAIN_ROWS"}), ("S", {"TRAIN_ROWS", "EPOCHS_PRE", "EPOCHS_DECODE"})):
                    if name in confs:
                        assert {k for k in confs["F"] if confs["F"][k] != confs[name].get(k)} == allowed, (variant, seed, name)
            seen = {name: counts(found[cell], variant) for name, cell in present.items()}
            assert len(set(map(tuple, seen.values()))) == 1, (variant, seed, "cell counts across arms")


def committed_ticket() -> str:
    return subprocess.run(["git", "show", f"HEAD:{TICKET}"], capture_output=True, text=True, check=True).stdout


def leads() -> bool:
    role = Path("sync/role.json")
    return socket.gethostname() == "gorgona8" and role.exists() and json.loads(role.read_text()).get("role") == "leader"


def parents(db: sqlite3.Connection) -> list[tuple[str, ...]]:
    """Every source parent under the tag: uuid, status, stage, arm, dataset, seed, host, checkpoint, calibration, patience."""
    return [tuple(str(x) for x in row) for row in db.execute(
        """select r.run_uuid, r.status, r.lifecycle_stage, coalesce(a.value, ''), d.value, s.value, coalesce(h.value, ''),
                  coalesce(c.value, ''), coalesce(k.value, ''), coalesce(q.value, '')
           from runs r
           join tags x on x.run_uuid = r.run_uuid and x.key = 'experiment' and x.value = ?
           join tags d on d.run_uuid = r.run_uuid and d.key = 'dataset'
           join tags s on s.run_uuid = r.run_uuid and s.key = 'seed'
           join tags p on p.run_uuid = r.run_uuid and p.key = 'run_role' and p.value = 'parent'
           join tags m on m.run_uuid = r.run_uuid and m.key = 'is_mirror' and m.value = 'false'
           left join tags a on a.run_uuid = r.run_uuid and a.key = 'arm'
           left join tags h on h.run_uuid = r.run_uuid and h.key = 'host'
           left join tags c on c.run_uuid = r.run_uuid and c.key = 'decode_checkpoint'
           left join tags k on k.run_uuid = r.run_uuid and k.key = 'decode_calibration'
           left join tags q on q.run_uuid = r.run_uuid and q.key = 'decode_patience'""", (run.EXPERIMENT,))]


def finished_parent(rows: Sequence[tuple[str, ...]], arm: str, variant: str, seed: int, dead: Collection[str] = ()) -> str:
    """The cell's one FINISHED parent; a RUNNING one refuses unless ``dead`` names it."""
    mine = [row for row in rows if row[3:6] == (arm, variant, str(seed))]
    done = [row for row in mine if row[1:3] == ("FINISHED", "active")]
    assert len(done) == 1 and not [row for row in mine if row[1] == "RUNNING" and row[0] not in dead], (arm, variant, seed, [row[1] for row in mine])
    assert done[0][6:] == (run.HOST, "loss", "none", "0"), (arm, variant, seed, done[0][6:])
    return done[0][0]


def store_checks(found: Collection[tuple[str, str, int]]) -> None:
    db = sqlite3.connect("file:mlflow.db?mode=ro", uri=True, timeout=30)
    rows = parents(db)
    dead = set(KILLED_LINE.findall(committed_ticket()))
    mirrors = [value for (value,) in db.execute("select value from tags where key = 'source_run_id'")]
    for arm, variant, seed in found:
        assert mirrors.count(finished_parent(rows, arm, variant, seed, dead)) == 1, (arm, variant, seed, "mirror")


def checks(partial: bool) -> Frames:
    found: Frames = {}
    for cell in run.CELLS:
        frame = frame_of(*cell)
        if frame is not None:
            found[cell] = frame
    if not partial:
        missing = [cell for cell in run.CELLS if cell not in found]
        assert not missing, f"{len(missing)} cells missing, e.g. {missing[:3]}"
    recorded = run.recorded_here()
    check_cells(found, recorded)
    store = leads()
    if store:
        store_checks(found)
    for (arm, variant, seed), frame in sorted(found.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        seconds = frame["total_seconds"].to_numpy(float) / 60
        print(f"  {arm} {variant} s{seed}: total minutes per fold {seconds.min():.0f} to {seconds.max():.0f}")
    print(f"checks passed: {len(found)} of {len(run.CELLS)} cells; one finished run each, five folds, loss checkpoint, no "
          f"calibration, DECODE_PATIENCE 0; H and the readouts beside with no null; a (variant, seed)'s arms configured "
          f"as E180's and with equal cell counts per fold; {len(found) if recorded else 0} against E180's runs' "
          f"configuration and cell counts; store: " + (f"one FINISHED parent per cell with host {run.HOST}, tags loss, none "
          "and 0, none RUNNING but a KILLED line's, its mirror" if store else "not checked (not gorgona8 as leader)"))
    return found


def contrasts(found: Frames, readout: str | None) -> dict[str, str]:
    """E180's reading per variant at ``readout`` (None: H); prints mimic/17's lines. Returns the readings."""
    readings = {}
    for variant in POPULATION:
        roles, population = arms(variant), POPULATION[variant]
        r = readout or "H"
        if readout is not None and readout not in BESIDE[variant]:
            continue
        scores = {name: [np.asarray(found[(arm, variant, s)][report_common.readout_key(found[(arm, variant, s)].columns, "loss", r, population, "impute_score")], float)
                         for s in run.SEEDS] for name, arm in roles.items()}
        means = {name: float(np.concatenate(v).mean()) for name, v in scores.items()}
        print(f"{variant} ({population} cells, {r}): full F {means['F']:.4f}, capped C {means['C']:.4f}, "
              f"capped at the full table's steps S {means['S']:.4f}")
        calls = {}
        for a, b, what in (("C", "F", "E177's contrast"), ("S", "C", "steps, rows fixed"), ("S", "F", "rows, steps fixed")):
            v = report_common.verdict([x - y for x, y in zip(scores[a], scores[b])], 0.01 * means["F"])
            calls[a + b] = v.call
            print(f"  {a} - {b} ({what}): {v.mean:+.4f} [{v.low:+.4f}, {v.high:+.4f}], by seed "
                  + ", ".join(f"{s:+.4f}" for s in v.seeds) + f" -> {v.call}")
        readings[variant] = mimic_report.loss_belongs_to(calls["CF"], calls["SC"], calls["SF"])
        share = (means["C"] - means["S"]) / (means["C"] - means["F"]) if means["C"] != means["F"] else float("nan")
        print(f"  share of C - F the steps recover: {share:.0%} -> the loss belongs to: {readings[variant]}")
        if readout is None:
            print("  beside, means only (not fold-paired), against E178's TabPFN v2 on gorgona8: "
                  + ", ".join(f"{name} {means[name] - TABPFN[variant]:+.4f}" for name in ("F", "C", "S")))
    return readings


def study_call(readings: Mapping[str, str]) -> str:
    """mimic/17's hypothesis rule on the primaries (natural, tmatch), unchanged."""
    primaries = [readings[v] for v in (run.NATURAL, "mimic-wide-donor_tmatch_20nan")]
    if all(p in ("steps", "both") for p in primaries):
        return "supported"
    if all(p == "rows" for p in primaries):
        return "refuted"
    return "mixed"


def read() -> None:
    if not (leads() and run.recorded_here()):
        sys.exit("E225 is read once on gorgona8 while it leads the store, with E180's runs on its disk (ticket mimic/18); not here")
    found = checks(partial=False)
    print()
    print("# E225 read: E180's arms at H (loss checkpoint, no calibration), medusa1, seeds 42/7/13")
    readings = contrasts(found, None)
    primaries = [readings[v] for v in (run.NATURAL, "mimic-wide-donor_tmatch_20nan")]
    print(f"PRIMARIES (natural, tmatch) at H: {primaries} -> {study_call(readings)} "
          f"({report_common.RULE}, margin 1% of the full arm's mean; supported: both steps or both; refuted: both rows; mixed: otherwise)")
    print()
    print("Beside, no call: the same contrasts at E180's readout on these cells (M on the natural table, K on the donor variants; KC beside, not an E180 readout)")
    for r in ("M", "K", "KC"):
        beside = contrasts(found, r)
        print(f"  readings at {r}: {beside}")
    print(f"Beside, no test: E180's readings at its readout (gorgona8, mimic/17): {E180_READ}; at H here: {readings}")


def selftest() -> None:
    assert mimic_report.loss_belongs_to("worse", "worse", "worse") == "rows"
    assert mimic_report.loss_belongs_to("worse", "better", "equivalent") == "steps"
    assert mimic_report.loss_belongs_to("worse", "better", "worse") == "both"
    assert mimic_report.loss_belongs_to("none", "better", "worse") == "no loss to split"
    nat, tm = run.NATURAL, "mimic-wide-donor_tmatch_20nan"
    assert study_call({nat: "rows", tm: "rows"}) == "refuted" and study_call({nat: "steps", tm: "both"}) == "supported"
    assert study_call({nat: "rows", tm: "steps"}) == study_call({nat: "no loss to split", tm: "rows"}) == "mixed"
    assert arms(nat) == {"F": "M", "C": "M10k", "S": "M10kS"} and arms(tm) == {"F": "D", "C": "D10k", "S": "D10kS"}
    # the read's arithmetic on fabricated folds: S = C + 0.002, C = F + 0.016 -> rows; and the beside keys resolve
    rng = np.random.default_rng(0)
    OFFSET = {"M": 1.0, "K": 2.0, "KC": 3.0}  # each readout its own column: a mix-up moves the printed means
    found: Frames = {}
    for arm, variant, seed in run.CELLS:
        p = POPULATION[variant]
        role = next(name for name, a in arms(variant).items() if a == arm)
        base = 0.66 + {"F": 0.0, "C": 0.016, "S": 0.018}[role] + rng.normal(0, 0.0005, 5)
        cols = {"fold": [1, 2, 3, 4, 5], f"impute/{p}/impute_score": base, f"impute/{p}/n_num_cells": [9] * 5,
                f"impute/{p}/n_cat_cells": [3] * 5, "total_seconds": [60.0] * 5}
        if variant == nat:
            cols[f"impute/{p}/masked_checkpoint/impute_score"] = base + OFFSET["M"]
        else:
            cols[f"impute/{p}/induced_checkpoint/impute_score"] = base + OFFSET["K"]
            cols[f"impute/{p}/induced_checkpoint_calibrated/impute_score"] = base + OFFSET["KC"]
        found[(arm, variant, seed)] = pd.DataFrame(cols)
    readings = contrasts(found, None)
    assert readings == {v: "rows" for v in POPULATION} and study_call(readings) == "refuted", readings
    assert set(contrasts(found, "M")) == {nat} and set(contrasts(found, "K")) == set(contrasts(found, "KC")) == set(POPULATION) - {nat}
    import contextlib
    import io

    for r, variant in (("M", nat), ("K", tm), ("KC", tm)):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            contrasts(found, r)
        f_mean = float(np.concatenate([found[(arms(variant)["F"], variant, s)][f"impute/{POPULATION[variant]}/impute_score"] for s in run.SEEDS]).mean())
        assert f"full F {f_mean + OFFSET[r]:.4f}" in printed.getvalue(), (r, printed.getvalue()[:200])
    assert all(len(keys(v, found[(arms(v)["F"], v, 42)].columns)) == 1 + len(BESIDE[v]) for v in POPULATION)
    # the store rule on fabricated rows
    ok = ("a" * 32, "FINISHED", "active", "M", nat, "42", run.HOST, "loss", "none", "0")
    dead = ("b" * 32, "RUNNING", "active", "M", nat, "42", run.HOST, "loss", "none", "0")
    assert finished_parent([ok], "M", nat, 42) == "a" * 32 and finished_parent([ok, dead], "M", nat, 42, {"b" * 32}) == "a" * 32
    for rows in ([ok, dead], [dead]):
        try:
            finished_parent(rows, "M", nat, 42)
        except AssertionError:
            continue
        raise AssertionError("a RUNNING parent no KILLED line names must refuse")
    assert KILLED_LINE.findall("x\nKILLED " + "c" * 32 + "\n  KILLED " + "d" * 32) == ["c" * 32]
    print("selftest passed: E180's reading (rows, steps, both, no loss to split) and mimic/17's rule on the primaries "
          "(supported, refuted, mixed); on 27 fabricated cells the read's contrasts come out rows and refuted, M beside "
          "on the natural table only, K and KC on the donor variants only, each read from its own column; the store rule refuses a RUNNING parent unless "
          "a KILLED line (column 0) names it")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv == ["--checks"]:
        checks(partial=False)
    elif argv == ["--checks", "--partial"]:
        checks(partial=True)
    elif argv == ["--selftest"]:
        selftest()
    elif not argv:
        read()
    else:
        sys.exit(__doc__)

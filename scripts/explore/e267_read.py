"""E267 (ticket 134, the reviewer's X44): can an imputer be chosen by hiding observed cells? Descriptive, no training.

    uv run --no-sync --python 3.11 python -B scripts/explore/e267_read.py read
    uv run --no-sync --python 3.11 python -B scripts/explore/e267_read.py selftest

Every run already scored two sets of cells of each test fold: the ones the variant hides (``induced``) and some observed ones, hidden
for the test (``masked``): each with probability 0.2 x its row's observed share, at least one a row, whatever the mechanism. A user has only the second. Per fold the candidate with the lowest masked
``impute_score`` is picked and read on the induced cells. No ``e266-*`` directory is a source: its scores are unread.
"""
from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from scripts.experiments.report_common import table_of  # noqa: E402
from scripts.explore import e262_read as x37  # noqa: E402
from scripts.explore.e236_read import MCAR, PRIMARY, SEEDS, level_of, numerical_only  # noqa: E402
from scripts.explore.e238_downstream import e265_sources  # noqa: E402
from scripts.explore.e238_panel import CLASSICS, LABEL, Item, record_path  # noqa: E402
from scripts.explore.e238_read import B2_ARMS  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, nadeau_bengio_interval  # noqa: E402

CANDIDATES = ("b2", "tabpfn", "macode", *CLASSICS)  # ties go to the first
WITHOUT_MACODE = tuple(m for m in CANDIDATES if m != "macode")  # X37: its MaCoDE is E266's, not read yet
KEY = ["variant", "seed", "fold"]
ORDERED = tuple(t for t in PRIMARY if numerical_only(t))
LEVELS: dict[str, list[str]] = {
    **{f"MCAR {level}": [f"{t}_{level}" for t in PRIMARY] for level in MCAR},
    **{f"MAR {level}": [f"{t}_marf_{level}" for t in PRIMARY] for level in ("20nan", "60nan")},
    "self-masking 60nan": [f"{t}_probit_60nan" for t in ORDERED], "censoring 60nan": [f"{t}_censor_60nan" for t in ORDERED]}
NEW = {"X37 MCAR": list(x37.MCAR), "X37 MAR": list(x37.MAR), "X37 self-masking": list(x37.MNAR)}
SAME_TABLES = {"MCAR": "60nan", "MAR": "marf_60nan", "self-masking": "probit_60nan", "censoring": "censor_60nan"}


def key(method: str, population: str, score: str = "impute_score") -> str:
    return f"impute/{population}/{score}" if method == "b2" else f"impute/{population}/baseline/{method}/{score}"


def unit(variant: str, seed: int, run: Path, offline: Mapping[str, Path]) -> pd.DataFrame:
    """One (variant, seed): a row per fold and candidate. Raises when an offline CSV hid other cells than the run."""
    raw = pd.read_csv(run / "metrics" / "raw_fold_metrics.csv").set_index("fold").sort_index()
    parts = {method: raw for method in ("b2", *CLASSICS)}
    for method, path in offline.items():
        parts[method] = pd.read_csv(path).set_index("fold").sort_index()
        for population in ("masked", "induced"):
            for score in ("mae_num_z", "acc_cat"):
                name = key("mean_mode", population, score)
                if name in raw and not np.allclose(raw[name], parts[method][name], rtol=1e-6, atol=0.0, equal_nan=True):
                    raise ValueError(f"{method} {variant} {seed}: its {population} cells are not the run's")
    rows = [pd.DataFrame({"fold": part.index, "method": method, "masked": part[key(method, "masked")].to_numpy(dtype=float),
                          "induced": part[key(method, "induced")].to_numpy(dtype=float)}) for method, part in parts.items()]
    out = pd.concat(rows, ignore_index=True).assign(variant=variant, seed=seed)
    if len(raw) != 5 or not np.isfinite(out[["masked", "induced"]].to_numpy()).all():
        raise ValueError(f"{variant} {seed}: a fold or a score is missing")
    return out


def load(root: Path) -> pd.DataFrame:
    runs, new, parts = finished_runs(root, B2_ARMS[1]), finished_runs(root, x37.B2), []
    for variant in (v for group in (*LEVELS.values(), *NEW.values()) for v in group):
        for seed in SEEDS:
            item = Item(variant, seed, 1)
            if table_of(variant) not in PRIMARY:
                run, offline = new[(variant, seed)], {"tabpfn": root / "e262-tabpfn" / "tabpfn" / f"{item.name}.csv"}
            elif level_of(variant) in MCAR:
                run, offline = runs[(variant, seed)], {m: record_path(m, item, root) for m in ("tabpfn", "macode")}
            else:
                found, files, absent = e265_sources(item, ("b2", "tabpfn", "macode"), root)
                if found is None or absent:
                    raise ValueError(f"{item.name}: absent {absent}")
                run, offline = found, {m: record for m, (_, record) in files.items()}
            parts.append(unit(variant, seed, run, offline))
    return pd.concat(parts, ignore_index=True)


def policies(frame: pd.DataFrame, candidates: Sequence[str]) -> pd.DataFrame:
    """Per fold the induced score of each candidate, of the masked pick (``pick``), of the pick on the seed's five-fold mean
    (``pick_run``) and of the best candidate in hindsight (``oracle``), with the names picked and the rank agreement."""
    masked = frame.pivot(index=KEY, columns="method", values="masked")[list(candidates)]
    induced = frame.pivot(index=KEY, columns="method", values="induced")[list(candidates)]
    out = induced.copy()
    chosen, run = masked.idxmin(axis=1), masked.groupby(level=["variant", "seed"]).transform("mean").idxmin(axis=1)
    for name, picks in (("pick", chosen), ("pick_run", run)):
        out[name] = [induced.at[row, method] for row, method in picks.items()]
    out["oracle"], out["picked"] = induced.min(axis=1), chosen
    out["hit"] = out["pick"] == out["oracle"]  # by score: a tie for the best is a hit
    out["rho"] = masked.rank(axis=1).corrwith(induced.rank(axis=1), axis=1)
    return out


def regret(table: pd.DataFrame, policy: str) -> pd.Series:
    """Per variant, how far the policy's mean induced score is above the oracle's, as a share of it."""
    means = table[[policy, "oracle"]].groupby(level="variant").mean()
    return means[policy] / means["oracle"] - 1


def against(table: pd.DataFrame, policy: str, fixed: str) -> tuple[float, str, float]:
    """The pick against always using ``fixed``: median gap over variants, better / none / worse, and an uncorrected Wilcoxon p over tables."""
    gaps, calls = {}, []
    for variant, group in table.groupby(level="variant"):
        _, low, high = nadeau_bengio_interval(group[policy] - group[fixed], 0.25)
        calls.append("better" if high < 0 else "worse" if low > 0 else "none")
        gaps[variant] = group[policy].mean() / group[fixed].mean() - 1
    by_table = pd.Series(gaps).groupby(lambda v: table_of(str(v))).mean()
    p = float(wilcoxon(by_table).pvalue) if (by_table != 0).any() else 1.0
    return float(np.median(list(gaps.values()))), " / ".join(str(calls.count(c)) for c in ("better", "none", "worse")), p


def verdict(table: pd.DataFrame) -> str:
    """The ticket's word: the choice holds when its median regret is at most 2% and it is not worse than always-B2 more often than better."""
    better, _, worse = (int(n) for n in against(table, "pick", "b2")[1].split(" / "))
    return "holds" if regret(table, "pick").median() <= 0.02 and worse <= better else "does not hold"


def render(frame: pd.DataFrame) -> str:
    out = ["# E267: choosing an imputer by hiding observed cells", "",
           "Descriptive (ticket 134): the scores on the cells the variant hides had been read before, those on the masked cells had not. Regret: how far a policy's `impute_score` on the cells the variant hides is above the best "
           "candidate's of the same fold, in hindsight, median over variants. Tallies are the pick's, better / none / worse by the Nadeau–Bengio 95% interval at 1/4; p is an uncorrected "
           "Wilcoxon test over tables. Candidates: B2, TabPFN v2, MaCoDE and nine classics; on X37's tables, without MaCoDE.", "",
           "## 1. The choice", "",
           "| level | variants | the choice | regret of the pick | regret, one pick a seed | always B2 | always TabPFN v2 | pick is the best | rank agreement (ρ) | pick against always B2 (gap, tally, p) | against always TabPFN v2 |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    tables = {name: policies(frame[frame["variant"].isin(variants)], WITHOUT_MACODE if name in NEW else CANDIDATES) for name, variants in {**LEVELS, **NEW}.items()}
    for name, table in tables.items():
        cells = [f"{regret(table, policy).median():.1%}" for policy in ("pick", "pick_run", "b2", "tabpfn")]
        versus = ["{:+.1%}, {}, p {:.3g}".format(*against(table, "pick", fixed)) for fixed in ("b2", "tabpfn")]
        rho = table["rho"].groupby(level="variant").mean().median()
        out.append(f"| {name} | {table.index.get_level_values('variant').nunique()} | {verdict(table)} | " + " | ".join(cells) + f" | {table['hit'].mean():.0%} | {rho:.2f} | " + " | ".join(versus) + " |")
    out += ["", "## 2. Does the mechanism break it? (the same 8 numerical tables, 60nan)", "", "| mechanism | regret of the pick, median | minus MCAR's, median | tables above MCAR's | p |", "|---|---|---|---|---|"]
    every = {name: regret(policies(frame[frame["variant"].isin([f"{t}_{level}" for t in ORDERED])], CANDIDATES), "pick").rename(lambda v: table_of(str(v))) for name, level in SAME_TABLES.items()}
    for name, one in every.items():
        gap = one - every["MCAR"]
        p = float(wilcoxon(gap).pvalue) if (gap != 0).any() else float("nan")
        out.append(f"| {name} | {one.median():.1%} | {gap.median():+.1%} | {int((gap > 0).sum())} of {len(gap)} | {p:.3g} |")
    out += ["", "## 3. Regret of always using one method, median", "", "| level | " + " | ".join(LABEL[m] for m in CANDIDATES) + " |", "|---|" + "---|" * len(CANDIDATES)]
    for name, table in tables.items():
        out.append(f"| {name} | " + " | ".join(f"{regret(table, m).median():.1%}" if m in table else "—" for m in CANDIDATES) + " |")
    out += ["", "## 4. What was picked, share of folds", "", "| level | " + " | ".join(LABEL[m] for m in CANDIDATES) + " |", "|---|" + "---|" * len(CANDIDATES)]
    for name, table in tables.items():
        share = table["picked"].value_counts(normalize=True)
        out.append(f"| {name} | " + " | ".join(f"{share.get(m, 0):.0%}" if m in table else "—" for m in CANDIDATES) + " |")
    out += ["", "## 5. Every variant", "", "| variant | regret of the pick | always B2 | always TabPFN v2 |", "|---|---|---|---|"]
    for table in tables.values():
        rows = pd.concat([regret(table, p) for p in ("pick", "b2", "tabpfn")], axis=1)
        out += [f"| {v} | " + " | ".join(f"{x:.1%}" for x in row) + " |" for v, row in zip(rows.index, rows.to_numpy())]
    return "\n".join(out) + "\n"


def selftest() -> None:
    rng, rows = np.random.default_rng(0), []
    for name, variants in {**LEVELS, **NEW}.items():
        for variant in variants:
            for seed in SEEDS:
                for fold in range(1, 6):
                    truth = {m: 0.5 + 0.1 * i for i, m in enumerate(CANDIDATES[::-1])}  # b2 is the worst, condexp the best
                    for m, value in truth.items():
                        seen = 2 - value if name == "censoring 60nan" else value  # there the masked order is reversed
                        rows.append({"variant": variant, "seed": seed, "fold": fold, "method": m, "masked": seen, "induced": value + 1e-4 * rng.random()})
    frame = pd.DataFrame(rows)
    good, bad = (policies(frame[frame["variant"].isin(LEVELS[n])], CANDIDATES) for n in ("MCAR 60nan", "censoring 60nan"))
    assert (good["picked"] == "condexp").all() and good["hit"].all() and regret(good, "pick").max() == 0 and verdict(good) == "holds"
    assert (bad["picked"] == "b2").all() and not bad["hit"].any() and np.allclose(regret(bad, "pick"), 1.6 / 0.5 - 1, atol=1e-2) and verdict(bad) == "does not hold"
    assert np.allclose(good["rho"], 1) and np.allclose(bad["rho"], -1) and against(good, "pick", "b2")[1] == "12 / 0 / 0"
    text = render(frame)
    assert "| censoring | 220.0% | +220.0% | 8 of 8 | 0.00781 |" in text, text[2000:5000]
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    elif sys.argv[1:] == ["read"]:
        print(render(load(DEFAULT_ROOT)), end="")
    else:
        sys.exit(__doc__)

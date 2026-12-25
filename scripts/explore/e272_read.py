"""E272's reads (ticket imputation-protocol/138): the studies against TabPFN v2, each by its own reader with v3.5 in v2's place.

    uv run --python 3.11 python -B scripts/explore/e272_read.py coverage | read <e240|e247|e249|e250|e251|e261> [<FAILED item>...] | selftest

Run from the checkout root with ``TRIDENT_DATASETS_ROOT`` set and everything committed. Prints Markdown. ``E272_PROCESSES`` (default 16),
one BLAS thread each. ``e247`` is E236's block 4 and E247; ``e249`` is E249 and E263's cost of MAR. Exit 3, with no score printed, while a v3.5
item of the study is open, or FAILED and not named on the command line (naming it says its failure was explained). E249, E251, E261 and MIMIC
also use stage 4 of E270: read that stage first.

How v3.5 takes v2's place: the original readers take the explore directory as an argument and v3.5's files have v2's names and columns, so each
reader runs twice, on two mirrors of that directory (``mirror``): one with v2's TabPFN files, one with v3.5's. Every other file is the same link in
both, and a v3.5 file that is not there is missing, never v2's. No measure, comparison or rule is written here.

A variant with a FAILED item, or one whose file fails a check (mean/mode equal to every B2 run's at rel 1e-6, finite ``impute_score``, scores that
are not v2's own), leaves both mirrors, so the two sides are always read on the same variants. Where a contrast needs it, its table or pair goes too.

*Stands*: the same call from the study's rule, or the same Nadeau-Bengio 1/4 word where the study is descriptive, line by line. A study stands
when every line does. The ticket gives no other rule for it.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # one BLAS thread per worker, before numpy loads
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_variable] = "1"

import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from collections.abc import Callable, Collection, Mapping, Sequence  # noqa: E402
from dataclasses import dataclass, replace  # noqa: E402
from pathlib import Path  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.report_common import table_of  # noqa: E402
from scripts.explore import (  # noqa: E402
    e236_read as e236, e238_panel as panel, e239_e240_read as e240, e244_read as e244, e247_read as e247, e249_read as e249, e261_read as e261,
    e263_read as e263, e270_read as e270,
)
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown  # noqa: E402

NEW, CLUSTER = "e272-tabpfn35", "e270-tabpfn35-slurm"
HOMES = (NEW, *e270.HOMES)
V2 = ("e236-offline", "e238-offline", "e238-panel", "e240-offline", "e240-slurm", "e247-tabpfn", "e249-tabpfn", "e250-tabpfn", "e251-tabpfn",
      "e261-tabpfn", "e263-tabpfn")  # where the original readers look for TabPFN
IN_E270 = {v for stage in e270.STAGES.values() for level in stage.values() for v in level}

Page = tuple[str, int]  # an original reader's text and its exit code
Readings = dict[str, tuple[str, str]]  # what is read -> the study's call or word, and its numbers


@dataclass(frozen=True)
class Item(panel.Item):
    context: bool = False  # 20% extra gaps in TabPFN's context

    @property
    def kind(self) -> str:
        return self.variant + "_ctx20" * self.context

    @property
    def name(self) -> str:
        return f"{self.variant}_s{self.seed}" + "_ctx20" * self.context


@dataclass(frozen=True)
class Part:
    title: str
    original: str  # v2's published report
    variants: Sequence[str]
    arms: Collection[str]  # B2's experiments
    read: Callable[[Path, Collection[str], int], Page]  # explore directory, kinds left out, processes
    readings: Callable[[str], Readings]
    shown: tuple[tuple[str, str], ...]  # the parts of v3.5's page to print, from one heading to the next
    context: Sequence[str] = ()  # the variants also read with the extra gaps

    @property
    def items(self) -> list[Item]:
        return [Item(v, s, 0, extra) for extra, variants in ((False, self.variants), (True, self.context)) for v in variants for s in e236.SEEDS]


# ---------------------------------------------------------------- the original readers, on a directory and without the kinds left out

def read_e240(root: Path, gone: Collection[str], processes: int) -> Page:
    with mock.patch.object(e240, "GAS", tuple(v for v in e240.GAS if v not in gone)):
        text, done = e240.render_gas(root, 1)
    return text, 0 if done else 3


def read_block4(root: Path, gone: Collection[str], processes: int) -> Page:
    text, done = e236.read(4, root, root / "e236-offline", offline_closed=True)  # a kind left out has no CSV, which the reader takes as a failed pass
    return text, 0 if done else 3


def read_e247(root: Path, gone: Collection[str], processes: int) -> Page:
    with mock.patch.object(e247, "DONORS", tuple(d for d in e247.DONORS if d not in {table_of(kind) for kind in gone})):
        return e247.read_e247(root, "", processes)


def read_off_mcar(study: str, root: Path, gone: Collection[str], processes: int) -> Page:
    out = {table_of(kind) for kind in gone if kind in e249.variants_of(study)}
    with mock.patch.object(e249, "SECONDARY", tuple(t for t in e236.SECONDARY if t not in out)):
        return e249.read(study, root, "", processes)


def read_e263(root: Path, gone: Collection[str], processes: int) -> Page:
    return e263.read("e263", root, {}, "", processes)  # ``mirror``'s log names what is left out, and this reader drops FAILED items itself


def study_e251(gone: Collection[str] = ()) -> e244.Study:
    """E251 without its exploration tables, the slope's pairs beside the others: its ranking with TabPFN is printed for ``pairs`` only."""
    s4 = e244.STUDIES["s4"]
    out = {v for v in s4.variants if table_of(v) in ("kc2", "spambase")} | set(gone)
    pairs = tuple(p for p in (*s4.pairs, *(p for _, p in s4.slopes)) if not out & set(p))
    return replace(s4, pairs=pairs, slopes=(), probit=tuple(v for v in s4.probit if any(v in p for p in pairs)))


def read_e251(root: Path, gone: Collection[str], processes: int) -> Page:
    return e244.read(study_e251(gone), root, "", processes)


def read_e261(root: Path, gone: Collection[str], processes: int) -> Page:
    def kept(pairs: Mapping[str, str]) -> dict[str, str]:
        return {c: p for c, p in pairs.items() if not {c, p} & set(gone)}

    primary, mimic, quantile = map(kept, (e261.PRIMARY, e261.MIMIC, e261.QUANTILE))
    pairs = primary | mimic | quantile
    probit = {c: p for c, p in kept(e261.PROBIT).items() if c in pairs}
    sided = {v: c for v, c in e261.SIDED.items() if c in pairs and (v in (c, pairs[c]) or probit.get(c) == v)}
    with mock.patch.multiple(e261, PRIMARY=primary, MIMIC=mimic, QUANTILE=quantile, PAIRS=pairs, PROBIT=probit, SIDED=sided,
                             ITEMS=[i for i in e261.ITEMS if i.variant in sided]):
        return e261.read(root, json.loads(e261.MANIFEST.read_text())["variants"], "", processes)


# ---------------------------------------------------------------- what each page says

def table(page: str, *headings: str) -> list[dict[str, str]]:
    """The first table after the headings, taken in order: a row is column -> cell."""
    for heading in headings:
        page = page.split(heading, 1)[1]
    lines = page[page.index("| "):].split("\n\n", 1)[0].splitlines()
    header, _, *rows = ([c.strip() for c in line.strip().strip("|").split(" | ")] for line in lines)
    return [dict(zip(header, row, strict=True)) for row in rows]


def calls(pattern: str) -> Callable[[str], Readings]:
    return lambda page: {m[1]: (m[2], m[3]) for m in re.finditer(pattern, page)}


def words_block4(page: str) -> Readings:
    cells = {f"{row['variant']}, B2 against {who}": row[f"B2 vs {who}"] for row in table(page, "## 5.", "\n\n", "\n\n") for who in ("TabPFN v2", "TabPFN v2 PM")}
    return {name: (cell.split("(")[1].rstrip(")"), cell.split(" (")[0]) for name, cell in cells.items() if "(" in cell}


def words_e247(page: str) -> Readings:
    cells = {f"{donor}, {row['quantity']}, {a} − {b}": row[f"{a} − {b}"] for donor in e247.DONORS if f"## {donor}\n" in page
             for row in table(page, f"## {donor}\n") if "TabPFN v2" in row["quantity"] for a, b in e247.CONTRASTS}
    cells |= {f"{row['table']}, {name}, tmatch": row[name] for row in table(page, "## TabPFN v2 with 20%") for name in ("PM − TabPFN v2", "PM − B2")}
    return {name: (cell.split(" · ")[1].split(" / ")[0], cell.split(" · ")[0]) for name, cell in cells.items()}


def calls_e263(page: str) -> Readings:
    return {f"MAR minus its control at {row['rate']}, B2 − `strong`": (row["call"].strip("*"), f"median {row['median contrast']}, Holm p {row['Holm p']}, {row['tables above 0']} above 0")
            for row in table(page, "## 2. Cost of the mechanism") if row["rival"] == "`strong`"}


def words_e251(page: str) -> Readings:
    out = {}
    for row in table(page, "### 1.2 Beside"):
        pair, rank = row["MNAR − MCAR"], row["B2's rank"]
        theirs = next(r for r in table(page, f"{pair}\n") if r["method"] == "TabPFN v2")
        out[f"{pair}, B2's rank by abs. shift, with TabPFN"] = f"{rank}, {row['NB 1/4']}", f"B2 {row['B2 abs. mean shift']}, TabPFN {theirs['abs.']} (rank {theirs['rank']})"
    return out | {f"{row['variant']}, B2 against TabPFN v2": (row["NB 1/4"], row["gap"]) for row in table(page, "### B2 against TabPFN v2")}


E251 = study_e251()
END = "\0"  # no page has it: to the end
STUDIES: dict[str, tuple[Part, ...]] = {
    "e240": (Part("E240, `gas-drift` under MCAR", "e240-gas-drift-tabpfn-classics.md", e240.GAS, [e240.GAS_B2], read_e240,
                  calls(r"\*\*(B2 against TabPFN v2): (.+?)\*\*, (.+)"), (("## 3. Beside", END),)),),
    "e247": (Part("E236 block 4, MIMIC (`v1` and `v2` are TRIDENT's)", "e236-block4.md", e236.MIMIC_GRID, [e236.BLOCKS[4][0]["B2"]], read_block4, words_block4,
                  (("## 2. Against", END),), e236.MIMIC_GRID[:3]),
             Part("E247, the gap patterns of MIMIC moved and scattered", "e247-mimic-transplants.md", [e247.variant_of(d, cut) for d in e247.DONORS for cut in e247.CUTS],
                  set(e247.B2_RUNS.values()), read_e247, words_e247, (("## mimic-", END),), [e247.variant_of(d, "tmatch") for d in e247.DONORS])),
    "e249": (Part("E249, MAR minus its control, four tables", "e249-mar-against-its-control.md", e249.variants_of("e249"), [e249.B2_ARM[x] for x in e249.LEVELS["e249"]],
                  lambda root, gone, n: read_off_mcar("e249", root, gone, n), calls(r"\*\*Primary, (B2 − `strong`): ([^,*]+), (.+?)\*\*"), (("## 2. The difference", END),)),
             Part("E263, MAR minus its control, 12 tables", "e263-mar.md", e263.variants_of("e263"), [e263.B2, e263.B2_SPARE], read_e263, calls_e263,
                  (("## 2. Cost of the mechanism", "## 3."),))),
    "e250": (Part("E250, self-masking at 80nan", "e250-mnar-at-80nan.md", e249.variants_of("e250"), [e249.B2_ARM[e249.MNAR]],
                  lambda root, gone, n: read_off_mcar("e250", root, gone, n), calls(r"\*\*(B2 against TabPFN v2): ([^,*]+), (.+?)\*\*"), (("## 2. `impute_score`", END),)),),
    "e251": (Part("E251, the signed bias under self-masking (without `kc2` and `spambase`, not run with v3.5; the slope's pairs beside the others)", "e251-mnar-bias-more-pairs.md", E251.variants, {e244.arm_of(v) for v in E251.variants}, read_e251, words_e251,
                  (("### 1.2 Beside", "No call:"), ("## 2. Every method", "## 4."), ("### B2 against TabPFN v2", END))),),
    "e261": (Part("E261, censoring", "e261-censor-mnar.md", list(e261.SIDED), {e261.SPARE, *map(e261.arm_of, e261.SIDED)}, read_e261,
                  calls(r"\*\*(P[123], [^:]+): ([A-Z ]+)[,.] ?(.*?)\.?\*\*"), (("## 4. P2", "## 5."), ("## 6. P4", "## 8."))),),
}


# ---------------------------------------------------------------- v3.5's items, and the mirrors

def items_of(study: str) -> list[Item]:
    return list(dict.fromkeys(i for part in STUDIES[study] for i in part.items))


def state(study: str, root: Path) -> tuple[dict[Item, tuple[Path, Path]], list[str], list[str]]:
    """The whole items' fills directory and record, the FAILED items and the open ones; no score is read."""
    # E270's FAILED lines on medusa1 are its lost card's (ticket 136, amendment); in E272's own log a MIMIC name is the item with the extra gaps.
    logs = {home: {name.split(":")[-1]: word for name, word in e236.last_status(root, home).items()} for home in (NEW, CLUSTER)}
    files, failed, still = {}, list[str](), list[str]()
    for item in items_of(study):
        if found := e270.new(item, root, HOMES):
            files[item] = found
            continue
        log = logs[NEW if item.context or item.variant not in IN_E270 else CLUSTER]
        (failed if log.get(f"{item.variant}_s{item.seed}") == "FAILED" else still).append(item.name)
    return files, failed, still


def wrong(item: Item, record: Path, old: Path, runs: Sequence[Path]) -> str | None:
    """Why v3.5's file is not of these folds, or not v3.5's; no value is quoted."""
    mine, v2 = (pd.read_csv(path).sort_values("fold") for path in (record, old))
    folds = {str(run): {item.variant: e236.run_rows(pd.read_csv(run / "metrics" / "raw_fold_metrics.csv"), item.seed, {})} for run in runs}
    if off := e236.tabpfn_mismatches(folds, {item.variant: mine}).get(item.variant, "" if runs else "no B2 run to check against"):
        return f"mean/mode against B2's run: {off.split(': run ')[0].split('/')[-1]}"
    key = f"impute/{panel.population(item.variant)}/baseline/tabpfn/impute_score"
    if not np.isfinite(mine[key]).all():
        return "a fold without impute_score"
    return "v3.5's scores are v2's, the version was not set" if np.array_equal(mine[key], v2[key]) else None


def problems_of(study: str, root: Path, files: Mapping[Item, tuple[Path, Path]]) -> dict[str, str]:
    old = {path.stem: path for home in V2 for path in (root / home / "tabpfn").glob("*.csv")}
    found = {}
    for part in STUDIES[study]:
        arms = [finished_runs(root, arm) for arm in part.arms]
        for item in (i for i in part.items if i in files):
            if why := wrong(item, files[item][1], old[item.name], [arm[item.variant, item.seed] for arm in arms if (item.variant, item.seed) in arm]):
                found[item.name] = why
    return found


def mirror(root: Path, into: Path, kept: Mapping[str, tuple[Path, Path] | None], out: Collection[str]) -> None:
    """``root`` by links, but every TabPFN file is ``kept``'s: v3.5's fills and record under v2's name and place, or v2's own (None).
    ``out`` is what was left out, as FAILED in each log. A TabPFN directory that is not v2's has no link."""
    for entry in root.iterdir():
        if not (entry / "tabpfn").is_dir():
            (into / entry.name).symlink_to(entry.resolve())
            continue
        if entry.name not in V2:
            continue
        (into / entry.name / "tabpfn" / "fills").mkdir(parents=True)
        (into / entry.name / "progress.log").write_text("".join(f"- FAILED tabpfn_cell:{name}\n" for name in out))
        for child in entry.iterdir():
            if child.name not in ("tabpfn", "progress.log"):
                (into / entry.name / child.name).symlink_to(child.resolve())
        for old in (entry / "tabpfn").rglob("*.csv"):
            name = old.stem.split("_fold")[0]
            if name in kept:
                new = kept[name]
                source = old if new is None else new[0] / old.name if old.parent.name == "fills" else new[1]
                (into / old.relative_to(root)).symlink_to(source.resolve())


# ---------------------------------------------------------------- the read

def between(page: str, start: str, end: str) -> str:
    """A part of v3.5's page, one heading level down and under its own name."""
    text = start + page.split(start, 1)[1].split(end, 1)[0]
    return re.sub(r"(?m)^#", "##", text).replace("TabPFN v2", "TabPFN v3.5").replace("—", "-").strip()


def compared(part: Part, old: str, new: str) -> tuple[list[list[str]], int]:
    """The part's lines, v2 beside v3.5, and how many change. v2's published result is added where the variants left out moved it."""
    v2, v35, published = map(part.readings, (old, new, (REPO / "docs" / "reports" / part.original).read_text()))
    assert v2 and v2.keys() == v35.keys(), part.title
    said = {name: ["; ".join(filter(None, page[name])) for page in (v2, v35, {**v2, **published})] for name in v2}
    rows = [[name.replace("TabPFN v2", "TabPFN"), mine + (" (not in the published ranking)" if name not in published else f" (published: {first})" if first != mine else ""), theirs, "stands" if v2[name][0] == v35[name][0] else "**changes**"]
            for name, (mine, theirs, first) in said.items()]
    return rows, sum(row[-1] != "stands" for row in rows)


def read(study: str, root: Path, named: Collection[str], processes: int, head: str) -> Page:
    """The report and 0; or why there is none, with no score, and 3 (an item is open or its failure not explained) or 1 (a reader's own check failed)."""
    parts, items = STUDIES[study], items_of(study)
    files, failed, still = state(study, root)
    if still:
        return f"NOT READ: {len(still)} items open, e.g. {still[:4]}", 3
    if set(failed) != set(named):
        return f"NOT READ: FAILED items {sorted(failed)}; explain them, then name them on the command line", 3
    bad = dict.fromkeys(failed, "FAILED") | problems_of(study, root, files)
    gone = {i.kind for i in items if i.name in bad}
    out = [i.name for i in items if i.kind in gone]
    pages: dict[str, list[str]] = {"v2": [], "v3.5": []}
    for version, found in pages.items():
        with tempfile.TemporaryDirectory() as tmp:
            mirror(root, Path(tmp), {i.name: None if version == "v2" else files[i] for i in items if i.kind not in gone}, out)
            for part in parts:
                text, code = part.read(Path(tmp), gone, processes)
                if code:
                    return f"NOT READ: with TabPFN {version}, the reader of {part.title} stopped:\n\n{text}", 1
                found.append(text)
    rows, changed, shown = [], 0, []
    for part, old, new in zip(parts, pages["v2"], pages["v3.5"]):
        lines, n = compared(part, old, new)
        rows += [[part.title.split(",")[0], *line] for line in lines]
        changed += n
        shown += [f"## {part.title}: v3.5's tables, by the study's own reader (v2's: `docs/reports/{part.original}`)", *(between(new, *cut) for cut in part.shown)]
    return "\n\n".join([
        f"# E272, {' and '.join(part.title.split(',')[0] for part in parts)} with TabPFN v3.5 in v2's place (ticket 138)", head,
        "Each study's own measure, comparison and rule. Both versions are read on the same variants; v3.5 has no cap on rows or classes, so a difference mixes the model and the "
        "caps where v2's 10,000 rows bind (`letter`, `gas-drift`, `mimic-wide`). A robustness check of the study's conclusion, not new evidence for it.",
        f"- v3.5 items: {len(files)} of {len(items)} whole. FAILED: {', '.join(failed) or 'none'}.\n- Left out of both versions: "
        f"{', '.join(sorted(gone)) or 'none'}{''.join(f'; {name}: {why}' for name, why in bad.items())}.",
        "## Stands or changes",
        f"**{'CHANGES' if changed else 'STANDS'}**: {len(rows) - changed} of {len(rows)} lines keep their call (or their Nadeau-Bengio 1/4 word, where the study makes no call). "
        "Lines TabPFN does not enter are not listed, except E261's P1 and P3, which cannot move.",
        markdown(["study", "line", "TabPFN v2", "TabPFN v3.5", "result"], rows), *shown]).replace("—", "-") + "\n", 0


# ---------------------------------------------------------------- selftest

def _published() -> None:
    """Every pattern finds its lines in v2's published report, with the calls written there."""
    said = {part.title.split(",")[0]: part.readings((REPO / "docs" / "reports" / part.original).read_text()) for parts in STUDIES.values() for part in parts}
    assert {k: len(v) for k, v in said.items()} == {"E240": 1, "E236 block 4": 9, "E247": 18, "E249": 1, "E263": 2, "E250": 1, "E251": 10, "E261": 4}, said
    for study, line, call in (("E240", "B2 against TabPFN v2", "SUPPORTED (B2 ahead)"), ("E250", "B2 against TabPFN v2", "SUPPORTED"),
                              ("E236 block 4", "mimic-wide_natural, B2 against TabPFN v2 PM", "better"), ("E236 block 4", "mimic-sofa-donor_tmatch_20nan, B2 against TabPFN v2", "none"),
                              ("E247", "mimic-cardio-donor, B2 − TabPFN v2, trand − mcar", "lower"), ("E247", "mimic-wide-donor, PM − B2, tmatch", "higher"),
                              ("E249", "B2 − `strong`", "NO COST DETECTED (LOW POWER)"), ("E263", "MAR minus its control at 60nan, B2 − `strong`", "no cost detected"),
                              ("E251", "spambase_probit_60nan − spambase_60nan, B2's rank by abs. shift, with TabPFN", "2, behind"),
                              ("E251", "kc2_probit_60nan, B2 against TabPFN v2", "better"), ("E261", "P1, sign (low severity)", "SUPPORTED"),
                              ("E261", "P2, B2 against TabPFN v2 on `impute_score`", "REFUTED"), ("E261", "P3, does modelling the mechanism shrink the bias it adds", "SUPPORTED")):
        assert said[study][line][0] == call, (study, line, said[study])


def _give(root: Path, study: str, change: Callable[[str, pd.Series], pd.Series]) -> None:
    """v3.5's files, in the home each item has: v2's CSVs with their scores changed, and fills the tested readers do not open."""
    old = {path.stem: path for home in V2 for path in (root / home / "tabpfn").glob("*.csv")}
    for item in items_of(study):
        at = root / (NEW if item.context or item.variant not in IN_E270 else CLUSTER) / "tabpfn"
        (at / "fills").mkdir(parents=True, exist_ok=True)
        frame = pd.read_csv(old[item.name])
        key = f"impute/{panel.population(item.variant)}/baseline/tabpfn/impute_score"
        frame.assign(**{key: change(item.kind, frame[key])}).to_csv(at / f"{item.name}.csv", index=False)
        for k in panel.FOLDS:
            (at / "fills" / f"{item.name}_fold{k}.csv").write_text("")


def _off_mcar_checks(root: Path) -> None:
    """E250 whole, on E249's fabricated files: v2 is REFUTED (better / none / worse 1 / 1 / 2)."""
    e249._fabricate(root)

    def got(*named: str) -> Page:
        return read("e250", root, named, 1, "head")

    text, code = got()
    assert code == 3 and "12 items open" in text, text
    for by, call, said in ((-0.001, "REFUTED", "**STANDS**: 1 of 1"), (0.3, "SUPPORTED", "**CHANGES**: 0 of 1"), (-0.3, "REFUTED", "**STANDS**: 1 of 1")):
        _give(root, "e250", lambda _, x: x + by)
        text, code = got()
        assert code == 0 and said in text and f"| E250 | B2 against TabPFN | REFUTED; tables better / none / worse 1 / 1 / 2 (published: SUPPORTED; tables better / none / worse 2 / 2 / 0) | {call};" in text, text
        assert "TabPFN v3.5 | +0" in text or "TabPFN v3.5 | -0" in text, text
        assert "Left out of both versions: none." in text and "—" not in text
    _give(root, "e250", lambda _, x: x + 0.3)
    record = root / NEW / "tabpfn" / "letter_probit_80nan_s7002.csv"
    kept, v2 = record.read_bytes(), (root / "e250-tabpfn" / "tabpfn" / record.name).read_bytes()

    def left_out(why: str) -> None:
        text, code = got()
        assert code == 0 and f"Left out of both versions: letter_probit_80nan; letter_probit_80nan_s7002: {why}" in text and "| letter_" not in text and "3 / 0 / 0" in text, text

    naive = "impute/induced/baseline/mean_mode/rmse_num_z"
    for column, by, why in ((naive, 1 + 3e-6, "mean/mode against B2's run: rmse_num_z"), ("impute/induced/baseline/tabpfn/impute_score", np.nan, "a fold without impute_score")):
        frame = pd.read_csv(record)
        frame.assign(**{column: frame[column] * by}).to_csv(record, index=False)
        left_out(why)
        record.write_bytes(kept)
    record.write_bytes(v2)
    left_out("v3.5's scores are v2's, the version was not set")
    record.unlink()  # never read as v2's
    text, code = got()
    assert code == 3 and text == "NOT READ: 1 items open, e.g. ['letter_probit_80nan_s7002']", text
    (root / NEW / "progress.log").write_text("- FAILED tabpfn_cell:letter_probit_80nan_s7002\n")
    text, code = got()
    assert code == 3 and "FAILED items ['letter_probit_80nan_s7002']" in text and "0." not in text, text
    assert got("letter_probit_80nan_s7001")[1] == 3
    text, code = got(record.stem)
    assert code == 0 and "FAILED: letter_probit_80nan_s7002." in text and "| letter_" not in text and "3 / 0 / 0" in text, text
    # The mirror: one TabPFN for each version, nothing of v2 where v3.5 has no file.
    with tempfile.TemporaryDirectory() as tmp:
        mirror(root, Path(tmp), {"vehicle_probit_80nan_s7001": (record.parent / "fills", record.with_name("vehicle_probit_80nan_s7001.csv"))}, [record.stem])
        assert [p.name for p in Path(tmp).glob("*/tabpfn/*.csv")] == ["vehicle_probit_80nan_s7001.csv"]
        assert next(Path(tmp).glob("e250-tabpfn/tabpfn/*.csv")).resolve().parents[1].name == NEW and not (Path(tmp) / NEW).exists()
        assert len(finished_runs(Path(tmp), "e250-b2")) == 12

    # E249's strong is TabPFN under MAR and missForest under the control, so v3.5 moves the call by being chosen or not. The folds are its reader's to check.
    with mock.patch.object(e249, "pairing_problems", return_value=[]), mock.patch.dict(STUDIES, {"e249": STUDIES["e249"][:1]}):
        for by, call, said in ((-0.001, "SUPPORTED", "STANDS"), (0.3, "NO COST DETECTED (LOW POWER)", "CHANGES")):
            _give(root, "e249", lambda _, x: x + by)
            text, code = read("e249", root, (), 1, "head")
            assert code == 0 and f"**{said}**" in text and f"| B2 − `strong` | SUPPORTED; tables worse / none / better 2 / 2 / 0 (published: " in text and f"| {call}; tables worse" in text, text


def _block4_checks(root: Path) -> None:
    """MIMIC's block, B2 at 0.72 against v2 at 0.74 plain and 0.78 with the extra gaps: the two kinds of an item never mix."""
    for variant in e236.MIMIC_GRID:
        population = panel.population(variant)
        for seed in e236.SEEDS:
            for arm, experiment in e236.BLOCKS[4][0].items():
                e236._fake_run(root, experiment, variant, seed, {"v2": 0.70, "v1": 0.75, "B2": 0.72}[arm], population=population)
            for suffix, score in (("", 0.74), *((("_ctx20", 0.78),) if population == "masked" else ())):
                e236._fake_offline(root / "e236-offline" / "tabpfn", variant, seed, "tabpfn", score, population=population, suffix=suffix)
    with mock.patch.dict(STUDIES, {"e247": STUDIES["e247"][:1]}):
        _give(root, "e247", lambda kind, x: x - 0.2 * kind.endswith("_ctx20") - 0.001)
        text, code = read("e247", root, (), 1, "head")
        assert code == 0 and "**CHANGES**: 6 of 9" in text and text.count("| **changes** |") == 3, text
        assert "| mimic-wide_natural, B2 against TabPFN PM | better;" in text and "| worse; +" in text, text
        (root / CLUSTER / "tabpfn" / "mimic-wide_natural_s7001.csv").unlink()  # E270's item; E272's log names the other kind
        (root / NEW / "progress.log").write_text("- FAILED tabpfn_cell:mimic-wide_natural_s7001_0.2\n")
        assert state("e247", root)[1:] == ([], ["mimic-wide_natural_s7001"])
        (root / CLUSTER / "progress.log").write_text("- FAILED tabpfn_cell:mimic-wide_natural_s7001\n")
        text, code = read("e247", root, ["mimic-wide_natural_s7001"], 1, "head")
        assert code == 0 and "of 8 lines" in text and "mimic-wide_natural, B2 against TabPFN PM |" in text and "mimic-wide_natural, B2 against TabPFN |" not in text, text


def _grid_checks() -> None:
    """The ticket's items, and what leaves each study with a variant."""
    own = {study: {i.name for i in items_of(study) if i.context or i.variant not in IN_E270} for study in STUDIES}
    assert {k: len(v) for k, v in own.items()} == {"e240": 12, "e247": 36, "e249": 84, "e250": 12, "e251": 15, "e261": 54}  # E261's 51 and E247's `mimic-wide-donor_mcar`
    assert len(set().union(*own.values())) == 210
    assert len(study_e251().pairs) == 6 and study_e251(["biodeg_20nan"]).probit == ("vehicle_probit_20nan",) and not study_e251(["biodeg_60nan"]).pairs[2:]
    seen: list[object] = []

    def grids(*_: object) -> Page:
        seen.extend((dict(e261.PAIRS), dict(e261.PROBIT), set(e261.SIDED), len(e261.ITEMS)))
        return "", 0

    with mock.patch.object(e261, "read", side_effect=grids):
        read_e261(Path(), (), 1)
        read_e261(Path(), ["letter_60nan"], 1)
        read_e261(Path(), ["letter_probit_60nan"], 1)
    assert seen[:4] == [e261.PAIRS, e261.PROBIT, set(e261.SIDED), 90]
    assert seen[4:8] == [{c: p for c, p in e261.PAIRS.items() if p != "letter_60nan"}, {"pendigits_censor_60nan": "pendigits_probit_60nan"},
                         set(e261.SIDED) - {"letter_censor_60nan", "letter_60nan", "letter_probit_60nan"}, 81], seen[4:8]
    assert seen[8] == e261.PAIRS and seen[10] == set(e261.SIDED) - {"letter_probit_60nan"}


def selftest() -> None:
    _published()
    _grid_checks()
    for check in (_off_mcar_checks, _block4_checks):
        with tempfile.TemporaryDirectory() as tmp:
            check(Path(tmp))
    dirty = subprocess.CompletedProcess([], 0, stdout=" M scripts/x.py\n")
    with mock.patch.object(subprocess, "run", return_value=dirty), mock.patch(f"{__name__}.read", side_effect=AssertionError("read")):
        try:
            main(["read", "e250"])
        except SystemExit as stop:
            assert str(stop.code).startswith("NOT READ: scripts, src or the tickets"), stop.code
        else:
            raise AssertionError("main did not refuse")
    print("selftest ok")


def main(argv: Sequence[str]) -> int:
    if list(argv) == ["selftest"]:
        selftest()
        return 0
    if list(argv) == ["coverage"]:
        for study in STUDIES:
            files, failed, still = state(study, DEFAULT_ROOT)
            print(f"{study}: {len(files)} whole, {len(failed)} FAILED, {len(still)} open")
        return 0
    if len(argv) < 2 or argv[0] != "read" or argv[1] not in STUDIES:
        sys.exit(__doc__)
    if subprocess.run(["git", "status", "--porcelain", "--", "scripts", "src", "docs/tickets"], capture_output=True, text=True, check=True, cwd=REPO).stdout:
        sys.exit("NOT READ: scripts, src or the tickets hold uncommitted changes")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, cwd=REPO).stdout.strip()
    text, code = read(argv[1], DEFAULT_ROOT, argv[2:], int(os.environ.get("E272_PROCESSES", "16")), f"Reader at `{commit}`, seeds 7001 to 7003.")
    print(text, end="" if code == 0 else "\n", file=sys.stderr if code else sys.stdout)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""The baseline imputers' scores, cached across runs that share a fold (ADR 0007).

The baseline imputers are fit on a fold's training rows and scored on exactly the cells the
model is scored on. Neither step depends on the model, so every arm of a study and every
trial of a search recomputes the same numbers. ``BaselineScorer`` answers from a file when
the same computation was done before, and fits the imputers only when some population is
not cached, once per fold at most.

The key is a hash of everything that enters the computation: the machine (hgb's last digits
differ between the two machines), the library versions, the source of the modules that
compute the numbers, the training and test frames, the scored cells' positions, kinds and
truths (never the model's guesses, which differ per arm), the naive baselines and the column
lists. A change to any of them misses, so a stale entry cannot be read.

Each family of baselines has entries of its own, keyed also on its own module's source:
ADR 0007's four, keyed exactly as before ADR 0016, so no later family invalidated one of
their entries; ``lgbm`` (ADR 0017); and missForest (ADR 0016). Editing one family's module
misses only its entries; editing the ADR 0007 module, which the other two read, misses all.

A lookup that names the fold's ``draw`` (seed, fold) also answers with ``dist_score``,
``sw_score`` and the fills themselves, so a hit can write what a fit would have written.
``VERSION`` is part of every key: raise it whenever what an entry holds changes.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from types import ModuleType
from typing import Callable, Collection, Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from . import distribution_metrics, imputation_baselines, imputation_metrics, lightgbm_baseline, linear_baselines, missforest
from .distribution_metrics import fold_distribution_scores
from .imputation_baselines import BaselineImputer, fit_baseline_imputers, score_baselines
from .imputation_metrics import ImputationScores
from .lightgbm_baseline import fit_lightgbm_imputers
from .linear_baselines import fit_linear_imputers
from .missforest import fit_missforest_imputers

_PER_COLUMN = ["column", "metric", "value"]
VERSION = 2  # 2: dist_score, sw_score and the fills


def _frame_digest(frame: pd.DataFrame) -> bytes:
    columns = json.dumps([[str(name), str(dtype)] for name, dtype in frame.dtypes.items()])
    rows = pd.util.hash_pandas_object(frame, index=True).to_numpy()
    return columns.encode() + np.ascontiguousarray(rows).tobytes()


@dataclass(frozen=True)
class _Family:
    """Baselines cached together: the modules their numbers come from, the libraries
    beyond scikit-learn, pandas and numpy that compute them, and how to fit them."""

    name: str
    sources: tuple[ModuleType, ...]
    libraries: tuple[str, ...]
    fit: Callable[[pd.DataFrame, Sequence[str], Sequence[str]], list[BaselineImputer]]


# In the order their metrics and per-column rows are reported. The name is not part of
# the key.
_FAMILIES = (
    _Family("adr0007", (imputation_baselines, imputation_metrics), (), fit_baseline_imputers),
    _Family(
        "lgbm",
        (imputation_baselines, imputation_metrics, lightgbm_baseline),
        ("lightgbm",),
        fit_lightgbm_imputers,
    ),
    _Family("missforest", (imputation_baselines, imputation_metrics, missforest), (), fit_missforest_imputers),
    # ADR 0021's strong tier, beside missForest: condexp, SoftImpute and ICE (ICE subclasses
    # missForest, so its source is part of the key).
    _Family("linear", (imputation_baselines, imputation_metrics, missforest, linear_baselines), (), fit_linear_imputers),
)
FAMILIES = tuple(family.name for family in _FAMILIES)


def _environment_digest(family: _Family) -> bytes:
    sources = b""
    for module in (*family.sources, distribution_metrics):
        assert module.__file__ is not None  # all are plain source modules
        sources += Path(module.__file__).read_bytes()
    libraries = [version(name) for name in ("scikit-learn", "pandas", "numpy", "scipy", *family.libraries)]
    return json.dumps([VERSION, socket.gethostname(), *libraries]).encode() + sources


class BaselineScorer:
    """Scores one fold's baseline imputers on any population of its cells, from the cache
    when it can. ``hits`` counts the lookups the cache answered, one per family."""

    def __init__(
        self,
        train_frame: pd.DataFrame,
        numerical_columns: Sequence[str],
        categorical_columns: Sequence[str],
        cache_dir: Path | None,
        families: Collection[str] = FAMILIES,
    ) -> None:
        unknown = set(families) - set(FAMILIES)
        if unknown:
            raise ValueError(f"no family of baselines is called {sorted(unknown)}; there are {list(FAMILIES)}")
        # Every family a live run scores; a backfill that recomputes only some names them.
        self._families = [index for index, family in enumerate(_FAMILIES) if family.name in families]
        self._train_frame = train_frame
        self._numerical = list(numerical_columns)
        self._categorical = list(categorical_columns)
        self._cache_dir = cache_dir
        self._imputers: dict[int, list[BaselineImputer]] = {}
        self.hits = 0

    def score(
        self, test_frame: pd.DataFrame, cells: pd.DataFrame, baselines: Mapping[str, float | str],
        draw: tuple[int, int] | None = None,
    ) -> ImputationScores:
        """``draw``, the run's seed and the fold's ordinal, also asks for the fills and their
        ``dist_score`` and ``sw_score``, whose directions it draws."""
        parts = [self._score(family, test_frame, cells, baselines, draw) for family in self._families]
        return ImputationScores(
            metrics={name: value for part in parts for name, value in part.metrics.items()},
            per_column=pd.concat([part.per_column for part in parts], ignore_index=True),
            fills={name: values for part in parts for name, values in part.fills.items()},
            distribution={name: value for part in parts for name, value in part.distribution.items()},
        )

    def _score(
        self, family: int, test_frame: pd.DataFrame, cells: pd.DataFrame, baselines: Mapping[str, float | str],
        draw: tuple[int, int] | None,
    ) -> ImputationScores:
        if self._cache_dir is None or cells.empty:
            return self._compute(family, test_frame, cells, baselines, draw)
        path = self._cache_dir / f"{self._key(_FAMILIES[family], test_frame, cells, baselines, draw)}.json"
        if path.exists():
            self.hits += 1
            # A hit refreshes the entry's modification time, so ``scripts/prune_cache.py``
            # drops the entries used longest ago first.
            os.utime(path)
            return _load(path, cells)
        scores = self._compute(family, test_frame, cells, baselines, draw)
        # A score left empty by a failure is not kept: the next run tries it again.
        if np.isfinite(list(scores.distribution.values())).all():
            _store(path, scores, cells)
        return scores

    def _compute(
        self, family: int, test_frame: pd.DataFrame, cells: pd.DataFrame, baselines: Mapping[str, float | str],
        draw: tuple[int, int] | None,
    ) -> ImputationScores:
        scores = score_baselines(self._fitted(family), test_frame, cells, baselines)
        if draw is None:
            return replace(scores, fills={})
        named = {f"baseline/{name}": values for name, values in scores.fills.items()}
        return replace(
            scores,
            distribution=fold_distribution_scores(
                named, cells, self._train_frame, test_frame, self._numerical, baselines, *draw
            ),
        )

    def _fitted(self, family: int) -> list[BaselineImputer]:
        if family not in self._imputers:
            self._imputers[family] = _FAMILIES[family].fit(
                self._train_frame, self._numerical, self._categorical
            )
        return self._imputers[family]

    def _key(
        self,
        family: _Family,
        test_frame: pd.DataFrame,
        cells: pd.DataFrame,
        baselines: Mapping[str, float | str],
        draw: tuple[int, int] | None,
    ) -> str:
        scored = cells[["row", "column", "kind", "actual"]].sort_values(["row", "column"])
        digest = hashlib.sha256()
        digest.update(_environment_digest(family))
        digest.update(json.dumps([self._numerical, self._categorical, draw]).encode())
        digest.update(json.dumps(sorted((str(k), repr(v)) for k, v in baselines.items())).encode())
        for frame in (self._train_frame, test_frame, scored.astype(str).reset_index(drop=True)):
            digest.update(_frame_digest(frame))
        return digest.hexdigest()


def _order(cells: pd.DataFrame) -> NDArray[np.int64]:
    """The cells by row, then column: the key ignores the order they come in, so an entry's fills
    are kept in this one."""
    return np.lexsort((cells["column"].astype(str).to_numpy(dtype=str), cells["row"].to_numpy(dtype=int)))


def _store(path: Path, scores: ImputationScores, cells: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metrics": scores.metrics,
        "per_column": {name: scores.per_column[name].tolist() for name in _PER_COLUMN},
        "distribution": scores.distribution,
        "fills": {name: values[_order(cells)].tolist() for name, values in scores.fills.items()},
    }
    # Written aside and renamed, so a concurrent reader never sees half a file.
    partial = path.with_suffix(f".{os.getpid()}.tmp")
    partial.write_text(json.dumps(payload))
    os.replace(partial, path)


def _load(path: Path, cells: pd.DataFrame) -> ImputationScores:
    payload = json.loads(path.read_text())
    per_column = pd.DataFrame(payload["per_column"], columns=_PER_COLUMN)
    fills: dict[str, NDArray[np.object_]] = {}
    for name, ordered in payload["fills"].items():
        fills[name] = np.empty(len(cells), dtype=object)
        fills[name][_order(cells)] = ordered
    return ImputationScores(
        metrics=dict(payload["metrics"]),
        per_column=per_column,
        fills=fills,
        distribution=dict(payload["distribution"]),
    )

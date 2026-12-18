"""E236's reading script (scripts/explore/e236_read.py) on synthetic frames and a fabricated run tree; no real data."""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.experiments.report_common import table_of  # noqa: E402
from scripts.explore import e236_read  # noqa: E402

# sha256 of read(1|2|3) on the tree below, rendered by the reader at 6dfa114, before Block 4, E237 and the addendum
# were added (2026-12-18): Blocks 1-3 were read once and their output must not move.
PINNED = {
    "b1": "213bf10159e5f906873afa9ba8ebc31b9cdbefe538b571ae5e1d9ae19de080f9",
    "b2": "c27890fdb98bf75e2797b8af21dd202d7a1bd9dda2d09d44f7db3168b3315c92",
    "b3": "109e65b9e1d4a12d9305ad429eac62dbadb1d46d5184d61d0e03053752b16d26",
    "b3open": "206ce6639e1e180713daf43c6f3ce1022be1ca95b755c97f930827c8ca88ff79",
}


def test_selftest() -> None:
    e236_read.selftest()


def test_blocks_1_to_3_unchanged(tmp_path: Path) -> None:
    m = e236_read
    root, offline = tmp_path, tmp_path / "e236-offline"
    tables = ("wdbc", "segment", "texture", "diabetes", "wall-robot-navigation", "climate-model-simulation-crashes",
              "tic-tac-toe", "cmc")
    spec1: e236_read.Spec = (m.BLOCKS[1][0], tables, ("20nan", "40nan"))
    for variant in [f"{t}_{level}" for t in tables for level in spec1[2]]:
        for seed in m.SEEDS:
            m._fake_run(root, "e236-b1-v2", variant, seed, 0.70, ledgers=variant == "wdbc_20nan")
            if (variant, seed) != ("wdbc_40nan", 7003):
                m._fake_run(root, "e236-b1-v1", variant, seed, 0.70 if variant == "texture_20nan" else 0.75,
                            ledgers=variant == "wdbc_20nan")
            m._fake_offline(offline / "tabpfn", variant, seed, "tabpfn", 0.72,
                            0.01 if (variant, seed) == ("cmc_20nan", 7002) else 0.0, mean_mode=variant != "diabetes_40nan")
            if m.numerical_only(table_of(variant)):
                m._fake_offline(offline / "remasker", variant, seed, "remasker", 0.9)
    (root / "e236-b1-v1" / "progress.log").write_text("x FAILED wdbc_40nan_s7003\n")
    texts = {"b1": m.read(1, root, offline, spec=spec1)[0]}
    for block, block_tables, levels in ((2, ("pendigits", "letter"), ("20nan", "60nan")),
                                        (3, ("vehicle", "biodeg"), m.BLOCKS[3][2])):
        spec: e236_read.Spec = (m.BLOCKS[block][0], block_tables, levels)
        for variant in (f"{t}_{level}" for t in block_tables for level in levels):
            for seed in m.SEEDS:
                for arm, experiment in spec[0].items():
                    quality = {"v2": 0.7, "B2": 0.72, "v1+row": 0.74}.get(arm, 0.76) + seed / 1e5
                    m._fake_run(root, experiment, variant, seed, quality)
                if block == 2 or variant == "vehicle_marf_60nan":
                    m._fake_offline(offline / "tabpfn", variant, seed, "tabpfn", 0.76)
        texts[f"b{block}"] = m.read(block, root, offline, offline_closed=True, spec=spec)[0]
    texts["b3open"] = m.read(3, root, offline, spec=(m.BLOCKS[3][0], ("vehicle", "biodeg"), m.BLOCKS[3][2]))[0]
    assert {k: hashlib.sha256(t.encode()).hexdigest() for k, t in texts.items()} == PINNED

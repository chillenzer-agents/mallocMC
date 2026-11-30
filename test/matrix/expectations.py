"""Read and write the checked-in policy-matrix expectation table.

Format: one tab-separated row per cell, ``cell<TAB>allowed-outcome``.
``allowed-outcome`` is either ``compile`` or one or more controlled diagnostic
ids from ``diagnostics.py`` separated by ``|``.  A multi-id row is used while
the tree can legitimately be in either state (for example while a behaviour PR
is still open).  Most rows have one or two ids; four cells currently need three
because the page-size and alignment PRs interact.  There are no wildcards.
Blank lines and lines starting with ``#`` are ignored, so the file can carry a
short header.

Every generated cell must appear exactly once.  Duplicate, missing and unknown
rows are hard errors; callers pass the authoritative cell list to
``check_coverage``.
"""
from __future__ import annotations

import os

from diagnostics import COMPILE, DIAGNOSTICS


def parse_allowed(text: str, where: str) -> list[str]:
    outcomes = text.split("|")
    if not outcomes or any(not outcome for outcome in outcomes):
        raise ValueError(f"{where}: empty allowed outcome")
    if len(set(outcomes)) != len(outcomes):
        raise ValueError(f"{where}: duplicate allowed outcome in {text!r}")
    for outcome in outcomes:
        if outcome != COMPILE and outcome not in DIAGNOSTICS:
            raise ValueError(f"{where}: unknown outcome id {outcome!r}")
    return outcomes


def read_expectations(path: str) -> dict[str, list[str]]:
    table: dict[str, list[str]] = {}
    if not os.path.exists(path):
        return table
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line or line.lstrip().startswith("#"):
                continue
            if "\t" not in line:
                raise ValueError(f"{path}:{lineno}: expected 'cell<TAB>allowed-outcome'")
            cell, allowed_text = line.split("\t", 1)
            cell = cell.strip()
            if not cell:
                raise ValueError(f"{path}:{lineno}: empty cell")
            if cell in table:
                raise ValueError(f"{path}:{lineno}: duplicate cell {cell!r}")
            table[cell] = parse_allowed(allowed_text.strip(), f"{path}:{lineno}")
    return table


def write_expectations(path: str, rows: dict[str, str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Policy-matrix expectations: one row per cell, cell<TAB>allowed-outcome.\n")
        f.write("# allowed-outcome is `compile` or a controlled diagnostic id from diagnostics.py,\n")
        f.write("# or several ids separated by `|` while the tree can legitimately be in either state.\n")
        f.write("# No wildcards. Every cell appears exactly once.\n")
        f.write("# Any PR that changes a cell's outcome updates this file in the same PR.\n")
        for cell in sorted(rows):
            f.write(f"{cell}\t{rows[cell]}\n")


def check_coverage(table: dict[str, list[str]], cells: list[str], path: str) -> None:
    table_cells = set(table)
    cell_set = set(cells)
    missing = sorted(cell_set - table_cells)
    extra = sorted(table_cells - cell_set)
    if missing or extra:
        problems = []
        if missing:
            problems.append(f"missing rows: {missing}")
        if extra:
            problems.append(f"unknown rows: {extra}")
        raise ValueError(f"{path}: " + "; ".join(problems))

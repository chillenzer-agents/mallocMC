"""Read and write the checked-in policy-matrix expectation table.

Format: one tab-separated row per cell, ``cell<TAB>outcome``.  ``outcome`` is
exactly one of ``compile`` or a controlled diagnostic id from
``diagnostics.py``.  There is no multi-outcome syntax and there are no
wildcards: the table records the single outcome the current tree produces.

A PR that changes a cell's outcome regenerates this table in the same PR; the
diff is the review artefact.  Blank lines and lines starting with ``#`` are
ignored, so the file can carry a short header.
"""
from __future__ import annotations

import os

from diagnostics import COMPILE, DIAGNOSTICS


def parse_outcome(text: str, where: str) -> str:
    outcome = text.strip()
    if not outcome:
        raise ValueError(f"{where}: empty outcome")
    if "|" in outcome:
        raise ValueError(f"{where}: multi-outcome syntax is not allowed: {outcome!r}")
    if outcome != COMPILE and outcome not in DIAGNOSTICS:
        raise ValueError(f"{where}: unknown outcome id {outcome!r}")
    return outcome


def read_expectations(path: str) -> dict[str, str]:
    table: dict[str, str] = {}
    if not os.path.exists(path):
        return table
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line or line.lstrip().startswith("#"):
                continue
            if "\t" not in line:
                raise ValueError(f"{path}:{lineno}: expected 'cell<TAB>outcome'")
            cell, outcome_text = line.split("\t", 1)
            cell = cell.strip()
            if not cell:
                raise ValueError(f"{path}:{lineno}: empty cell")
            if cell in table:
                raise ValueError(f"{path}:{lineno}: duplicate cell {cell!r}")
            table[cell] = parse_outcome(outcome_text, f"{path}:{lineno}")
    return table


def format_expectations(rows: dict[str, str]) -> str:
    lines = [
        "# Policy-matrix expectations: one row per cell, cell<TAB>outcome.",
        "# outcome is `compile` or a controlled diagnostic id from diagnostics.py.",
        "# No multi-outcome syntax, no wildcards. Every cell appears exactly once.",
        "# A PR that changes a cell's outcome regenerates this table in the same PR;",
        "# the diff is the review artefact.",
    ]
    lines += [f"{cell}\t{rows[cell]}" for cell in sorted(rows)]
    return "\n".join(lines) + "\n"


def write_expectations(path: str, rows: dict[str, str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(format_expectations(rows))


def check_coverage(table: dict[str, str], cells: list[str], path: str) -> None:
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

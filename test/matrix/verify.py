#!/usr/bin/env python3
"""Compile the generated policy-matrix cells and enforce expectations.tsv.

The table is the single source of truth: each cell lists its allowed outcome(s),
either ``compile`` or one or more controlled diagnostic ids (see
``diagnostics.py``).  A row with several ids is used while the tree can
legitimately be in either state; the driver prints which one it observed.

Check mode (the default, used by CI) never writes the table.  ``--update``
rewrites it from the current tree and is refused under CI so a green build
cannot silently self-heal.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diagnostics import COMPILE, DIAGNOSTIC_LABELS, DIAGNOSTICS  # noqa: E402
from expectations import check_coverage, read_expectations, write_expectations  # noqa: E402

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def first_error(output: str) -> str:
    for line in output.splitlines():
        if "error:" in line or "static assertion failed" in line:
            return ANSI.sub("", line).strip()
    lines = output.strip().splitlines()
    return ANSI.sub("", lines[0]).strip() if lines else "<no compiler output>"


def diagnostic_matches(output: str, keys: list[str]) -> list[str]:
    return [key for key in keys if key != COMPILE and any(re.search(p, output) for p in DIAGNOSTICS[key])]


def compile_cell(cell: str, args: argparse.Namespace) -> tuple[int, str, float]:
    source = os.path.join(args.cells, cell + ".cpp")
    obj = os.path.join(args.objects, cell + ".o")
    command = [args.cxx, f"-std={args.std}", "-fdiagnostics-color=never", "-c", source, "-o", obj]
    command += [f"-I{path}" for path in args.include]
    command += [f"-D{define}" for define in args.define]
    command += args.flag
    started = time.monotonic()
    result = subprocess.run(command, capture_output=True, text=True)
    return result.returncode, result.stdout + result.stderr, time.monotonic() - started


def check_cell(row: dict[str, object], args: argparse.Namespace) -> dict[str, object]:
    cell = row["cell"]
    allowed = row["allowed"]
    returncode, output, elapsed = compile_cell(cell, args)
    verdict = "pass"
    observed = None
    detail = ""
    if returncode == 0:
        if COMPILE in allowed:
            observed = COMPILE
        else:
            verdict = "unexpected-pass"
            detail = f"allowed {allowed} but the cell compiled"
    else:
        matches = diagnostic_matches(output, allowed)
        if matches:
            observed = matches[0]
        else:
            verdict = "wrong-diagnostic"
            detail = f"allowed {allowed}, got: {first_error(output)}"
    return {"row": row, "verdict": verdict, "observed": observed, "detail": detail, "seconds": elapsed}


def update_cell(cell: str, args: argparse.Namespace) -> dict[str, object]:
    returncode, output, elapsed = compile_cell(cell, args)
    if returncode == 0:
        return {"cell": cell, "observed": COMPILE, "error": None, "seconds": elapsed}
    matches = diagnostic_matches(output, list(DIAGNOSTICS))
    if len(matches) == 1:
        return {"cell": cell, "observed": matches[0], "error": None, "seconds": elapsed}
    if not matches:
        return {
            "cell": cell,
            "observed": None,
            "error": f"no controlled diagnostic matched: {first_error(output)}",
            "seconds": elapsed,
        }
    return {
        "cell": cell,
        "observed": None,
        "error": f"ambiguous, matched several diagnostics {matches}: {first_error(output)}",
        "seconds": elapsed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", required=True)
    parser.add_argument("--std", default="c++20")
    parser.add_argument("--include", action="append", default=[])
    parser.add_argument("--define", action="append", default=[])
    parser.add_argument("--flag", action="append", default=[])
    parser.add_argument("--cells", required=True, help="directory with the generated .cpp files")
    parser.add_argument("--cells-list", required=True, help="cells.txt with the authoritative cell list")
    parser.add_argument("--expectations", required=True, help="checked-in expectations.tsv")
    parser.add_argument("--objects", required=True)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--all", action="store_true", help="also check compile-only cells (they are normally built by CMake)")
    parser.add_argument("--update", action="store_true", help="rewrite expectations.tsv from this tree")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.update and (os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS")):
        print("error: --update is not allowed in CI; run it locally and commit expectations.tsv", file=sys.stderr)
        return 2

    with open(args.cells_list, encoding="utf-8") as f:
        cells = [line.strip() for line in f if line.strip()]
    if len(cells) != len(set(cells)):
        print(f"error: duplicate cells in {args.cells_list}", file=sys.stderr)
        return 2

    os.makedirs(args.objects, exist_ok=True)
    started = time.monotonic()

    if args.update:
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            results = list(pool.map(lambda cell: update_cell(cell, args), cells))
        elapsed = time.monotonic() - started
        errors = [result for result in results if result["error"]]
        if errors:
            for result in errors:
                print(f"UPDATE FAIL {result['cell']}: {result['error']}")
            print("expectations.tsv was not written", file=sys.stderr)
            return 1
        old_table = read_expectations(args.expectations)
        new_table = {result["cell"]: result["observed"] for result in results}
        changed = [cell for cell, outcome in new_table.items() if cell in old_table and outcome not in old_table[cell]]
        write_expectations(args.expectations, new_table)
        print(
            f"updated {args.expectations}: {len(new_table)} rows, "
            f"{len(changed)} behaviour changes, {elapsed:.1f} s; review the git diff"
        )
        for cell in sorted(changed):
            print(f"CHANGED {cell}: {old_table[cell]} -> {new_table[cell]}")
        return 0

    table = read_expectations(args.expectations)
    check_coverage(table, cells, args.expectations)
    rows = [{"cell": cell, "allowed": table[cell]} for cell in cells]
    compile_only = [row for row in rows if row["allowed"] == [COMPILE]]
    rows_to_check = rows if args.all else [row for row in rows if row["allowed"] != [COMPILE]]

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        results = list(pool.map(lambda row: check_cell(row, args), rows_to_check))
    elapsed = time.monotonic() - started

    failures = [result for result in results if result["verdict"] != "pass"]
    for result in results:
        row = result["row"]
        if result["observed"] is not None and (len(row["allowed"]) > 1 or args.verbose):
            label = "compiled" if result["observed"] == COMPILE else DIAGNOSTIC_LABELS[result["observed"]]
            print(f"observed {row['cell']}: {label}")
        if result["verdict"] != "pass":
            print(
                f"MATRIX FAIL [{result['verdict']}] {row['cell']} "
                f"(allowed={','.join(row['allowed'])})"
            )
            print(f"    {result['detail']}")
        elif args.verbose:
            print(f"ok {row['cell']} ({','.join(row['allowed'])})")

    print(
        f"policy matrix: {len(cells)} cells, {len(compile_only)} compile-only (built as executables), "
        f"checked {len(rows_to_check)}, {len(failures)} mismatches, "
        f"{elapsed:.1f} s with {max(1, args.jobs)} jobs"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

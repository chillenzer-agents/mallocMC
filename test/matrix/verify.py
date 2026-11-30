#!/usr/bin/env python3
"""Compile the generated policy-matrix cells and enforce expectations.tsv.

The table is the single source of truth: every cell has exactly one expected
outcome, either ``compile`` or one controlled diagnostic id (see
``diagnostics.py``).  Check mode (the default, used by CI) never writes the
table.  ``--update`` rewrites it from the current tree and is refused under CI
so a green build cannot silently self-heal.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diagnostics import (  # noqa: E402
    COMPILE,
    DIAGNOSTIC_LABELS,
    DIAGNOSTICS,
    diagnostic_matches,
    normalize_output,
)
from expectations import check_coverage, read_expectations, write_expectations  # noqa: E402


def first_error(output: str) -> str:
    text = normalize_output(output)
    marker = text.find("error:")
    return text[marker : marker + 300] if marker >= 0 else text[:300]


def compile_source(source: str, obj: str, args: argparse.Namespace) -> tuple[int, str, float]:
    command = [args.cxx, f"-std={args.std}", "-fdiagnostics-color=never", "-c", source, "-o", obj]
    command += [f"-I{path}" for path in args.include]
    command += [f"-D{define}" for define in args.define]
    command += args.flag
    started = time.monotonic()
    result = subprocess.run(command, capture_output=True, text=True)
    return result.returncode, result.stdout + result.stderr, time.monotonic() - started


def compile_cell(cell: str, args: argparse.Namespace) -> tuple[int, str, float]:
    source = os.path.join(args.cells, cell + ".cpp")
    obj = os.path.join(args.objects, cell + ".o")
    return compile_source(source, obj, args)


def run_self_check(args: argparse.Namespace) -> bool:
    fixture = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "wrong-cuda-set-limits.cpp")
    obj = os.path.join(args.objects, "self-check-wrong-cuda-set-limits.o")
    returncode, output, _ = compile_source(fixture, obj, args)
    if returncode == 0:
        print("SELF-CHECK FAIL: the mistyped-policy fixture compiled")
        return False
    normalized = normalize_output(output)
    if "'CudaSetLimitz'" not in normalized:
        print(f"SELF-CHECK FAIL: fixture did not reach the mistyped token: {first_error(output)}")
        return False
    if diagnostic_matches(output, ["cuda-set-limits-absent"]):
        print(f"SELF-CHECK FAIL: wrong-diagnostic fixture matched cuda-set-limits-absent: {first_error(output)}")
        return False
    print(
        "SELF-CHECK wrong-diagnostic fixture: cuda-set-limits-absent did not match "
        "(verdict would be wrong-diagnostic)"
    )
    return True


def check_cell(row: dict[str, str], args: argparse.Namespace) -> dict[str, object]:
    cell = row["cell"]
    expected = row["outcome"]
    returncode, output, elapsed = compile_cell(cell, args)
    verdict = "pass"
    observed = None
    detail = ""
    if returncode == 0:
        if expected == COMPILE:
            observed = COMPILE
        else:
            verdict = "unexpected-pass"
            detail = f"expected {expected} but the cell compiled"
    elif expected == COMPILE:
        verdict = "unexpected-fail"
        detail = first_error(output)
    elif diagnostic_matches(output, [expected]):
        observed = expected
    else:
        verdict = "wrong-diagnostic"
        detail = f"expected {expected}, got: {first_error(output)}"
    return {"row": row, "verdict": verdict, "observed": observed, "detail": detail, "seconds": elapsed}


def update_cell(cell: str, args: argparse.Namespace) -> dict[str, object]:
    returncode, output, elapsed = compile_cell(cell, args)
    if returncode == 0:
        return {"cell": cell, "outcome": COMPILE, "error": None, "seconds": elapsed}
    matches = diagnostic_matches(output, list(DIAGNOSTICS))
    if len(matches) == 1:
        return {"cell": cell, "outcome": matches[0], "error": None, "seconds": elapsed}
    if not matches:
        return {
            "cell": cell,
            "outcome": None,
            "error": f"no controlled diagnostic matched: {first_error(output)}",
            "seconds": elapsed,
        }
    return {
        "cell": cell,
        "outcome": None,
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
    parser.add_argument("--all", action="store_true", help="also check compile-only cells (normally built by CMake)")
    parser.add_argument("--update", action="store_true", help="rewrite expectations.tsv from this tree")
    args = parser.parse_args()

    if args.update and (os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS")):
        print("error: --update is not allowed in CI; run it locally and commit expectations.tsv", file=sys.stderr)
        return 2

    with open(args.cells_list, encoding="utf-8") as f:
        cells = [line.strip() for line in f if line.strip()]
    if len(cells) != len(set(cells)):
        print(f"MATRIX FAIL [cells] duplicate cells in {args.cells_list}", file=sys.stderr)
        return 2

    os.makedirs(args.objects, exist_ok=True)
    started = time.monotonic()

    try:
        self_check_ok = run_self_check(args)
    except OSError as error:
        print(f"SELF-CHECK FAIL: {error}")
        return 1
    if not self_check_ok:
        return 1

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
        try:
            old_table = read_expectations(args.expectations)
        except ValueError as error:
            print(f"note: ignoring existing table: {error}", file=sys.stderr)
            old_table = {}
        new_table = {result["cell"]: result["outcome"] for result in results}
        changed = [cell for cell, outcome in new_table.items() if old_table.get(cell) != outcome]
        write_expectations(args.expectations, new_table)
        print(f"updated {args.expectations}: {len(new_table)} rows, {len(changed)} changes, {elapsed:.1f} s")
        for cell in sorted(changed):
            print(f"CHANGED {cell}: {old_table.get(cell, '<missing>')} -> {new_table[cell]}")
        print("review the git diff: the table change is the review artefact")
        return 0

    try:
        table = read_expectations(args.expectations)
        check_coverage(table, cells, args.expectations)
    except ValueError as error:
        print(f"MATRIX FAIL [table] {error}", file=sys.stderr)
        return 2

    rows = [{"cell": cell, "outcome": table[cell]} for cell in cells]
    compile_only = [row for row in rows if row["outcome"] == COMPILE]
    rows_to_check = rows if args.all else [row for row in rows if row["outcome"] != COMPILE]

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        results = list(pool.map(lambda row: check_cell(row, args), rows_to_check))
    elapsed = time.monotonic() - started

    failures = [result for result in results if result["verdict"] != "pass"]
    for result in results:
        row = result["row"]
        if result["observed"] is not None:
            label = "compiled" if result["observed"] == COMPILE else DIAGNOSTIC_LABELS[result["observed"]]
            print(f"observed {row['cell']}: {label}")
        if result["verdict"] != "pass":
            print(f"MATRIX FAIL [{result['verdict']}] {row['cell']} (expected={row['outcome']})")
            print(f"    {result['detail']}")

    print(
        f"policy matrix: {len(cells)} cells, {len(compile_only)} compile-only (built as executables), "
        f"checked {len(rows_to_check)}, {len(failures)} mismatches, "
        f"{elapsed:.1f} s with {max(1, args.jobs)} jobs"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

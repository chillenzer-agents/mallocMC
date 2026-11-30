#!/usr/bin/env python3
"""Compile every generated cell and enforce its expected outcome.

For an ``expected=compile`` cell the compiler must succeed.  For an
``expected=fail`` cell the compiler must fail *and* the diagnostic must match
the recorded key (see ``DIAGNOSTICS`` in generate.py).  ``pending-on-pr2`` cells
may either compile or fail with the page-size assert; ``pending-on-pr2-diagnostic``
cells must fail with one of their two recorded diagnostics (never compile).
Anything else is a matrix failure, so a newly accepted invalid combination or a
newly rejected valid one cannot slip through.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate import DIAGNOSTIC_LABELS, DIAGNOSTICS  # noqa: E402

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def first_error(output: str) -> str:
    for line in output.splitlines():
        if "error:" in line or "static assertion failed" in line:
            return ANSI.sub("", line).strip()
    lines = output.strip().splitlines()
    return ANSI.sub("", lines[0]).strip() if lines else "<no compiler output>"


def diagnostic_match(output: str, keys: list[str]) -> str | None:
    for key in keys:
        if any(re.search(pattern, output) for pattern in DIAGNOSTICS[key]):
            return key
    return None


def compile_cell(row: dict[str, str], args: argparse.Namespace) -> dict[str, object]:
    source = os.path.join(args.cells, row["cell"] + ".cpp")
    obj = os.path.join(args.objects, row["cell"] + ".o")
    command = [args.cxx, f"-std={args.std}", "-fdiagnostics-color=never", "-c", source, "-o", obj]
    command += [f"-I{path}" for path in args.include]
    command += [f"-D{define}" for define in args.define]
    command += args.flag
    start = time.monotonic()
    result = subprocess.run(command, capture_output=True, text=True)
    elapsed = time.monotonic() - start
    output = result.stdout + result.stderr
    expected = row["expected"]

    verdict = "pass"
    observed = None
    detail = ""
    if expected == "compile":
        if result.returncode != 0:
            verdict = "unexpected-fail"
            detail = first_error(output)
        else:
            observed = "compiled"
    elif expected == "fail":
        key = row["diagnostic"]
        if result.returncode == 0:
            verdict = "unexpected-pass"
            detail = f"expected failure ({key}) but the cell compiled"
        else:
            matched = diagnostic_match(output, [key])
            if matched is None:
                verdict = "wrong-diagnostic"
                detail = f"expected diagnostic {key!r}, got: {first_error(output)}"
            else:
                observed = DIAGNOSTIC_LABELS[matched]
    elif expected in ("pending-on-pr2", "pending-on-pr2-diagnostic"):
        keys = row["diagnostic"].split(",")
        if result.returncode == 0:
            if expected == "pending-on-pr2":
                observed = "compiled"
            else:
                verdict = "unexpected-pass"
                detail = f"expected one of {keys!r} but the cell compiled"
        else:
            matched = diagnostic_match(output, keys)
            if matched is None:
                verdict = "wrong-diagnostic"
                detail = f"expected one of {keys!r}, got: {first_error(output)}"
            else:
                observed = DIAGNOSTIC_LABELS[matched]
    else:
        verdict = "wrong-expectation"
        detail = f"unknown expected category {expected!r}"

    return {"row": row, "verdict": verdict, "observed": observed, "detail": detail, "seconds": elapsed}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", required=True)
    parser.add_argument("--std", default="c++20")
    parser.add_argument("--include", action="append", default=[])
    parser.add_argument("--define", action="append", default=[])
    parser.add_argument("--flag", action="append", default=[])
    parser.add_argument("--cells", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--objects", required=True)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument(
        "--only",
        action="append",
        choices=("all", "compile", "fail", "pending-on-pr2", "pending-on-pr2-diagnostic"),
        default=None,
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.objects, exist_ok=True)
    with open(args.manifest, newline="", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    if not args.only or "all" in args.only:
        rows = all_rows
    else:
        rows = [row for row in all_rows if row["expected"] in args.only]

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        results = list(pool.map(lambda row: compile_cell(row, args), rows))
    elapsed = time.monotonic() - started

    failures = [result for result in results if result["verdict"] != "pass"]
    total = len(all_rows)
    counts = {
        category: sum(1 for row in all_rows if row["expected"] == category)
        for category in ("compile", "fail", "pending-on-pr2", "pending-on-pr2-diagnostic")
    }
    pending = counts["pending-on-pr2"] + counts["pending-on-pr2-diagnostic"]

    for result in results:
        row = result["row"]
        if row["expected"].startswith("pending-on-pr2") and result["observed"] is not None:
            print(f"{row['expected']} {row['cell']}: {result['observed']}")
        if result["verdict"] != "pass":
            print(
                f"MATRIX FAIL [{result['verdict']}] {row['cell']} "
                f"(expected={row['expected']}, diagnostic={row['diagnostic'] or '-'})"
            )
            print(f"    {result['detail']}")
        elif args.verbose:
            print(f"ok {row['cell']} ({row['expected']})")

    checked = args.only if args.only else ["all"]
    print(
        f"policy matrix: {total} cells "
        f"({counts['compile']} expected to compile, {counts['fail']} expected to fail, "
        f"{pending} pending on PR #2), checked {len(rows)} ({','.join(checked)}), "
        f"{len(failures)} mismatches, {elapsed:.1f} s with {max(1, args.jobs)} jobs"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

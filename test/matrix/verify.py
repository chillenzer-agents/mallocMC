#!/usr/bin/env python3
"""Compile every generated cell and enforce its expected outcome.

For an ``expected=compile`` cell the compiler must succeed.  For an
``expected=fail`` cell the compiler must fail *and* the diagnostic must match
the recorded key (see ``DIAGNOSTICS`` in generate.py).  Anything else is a
matrix failure, so a newly accepted invalid combination or a newly rejected
valid one cannot slip through.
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
from generate import DIAGNOSTICS  # noqa: E402

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def first_error(output: str) -> str:
    for line in output.splitlines():
        if "error:" in line or "static assertion failed" in line:
            return ANSI.sub("", line).strip()
    lines = output.strip().splitlines()
    return ANSI.sub("", lines[0]).strip() if lines else "<no compiler output>"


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
    detail = ""
    if expected == "compile":
        if result.returncode != 0:
            verdict = "unexpected-fail"
            detail = first_error(output)
    else:
        key = row["diagnostic"]
        if result.returncode == 0:
            verdict = "unexpected-pass"
            detail = f"expected failure ({key}) but the cell compiled"
        elif not any(re.search(pattern, output) for pattern in DIAGNOSTICS[key]):
            verdict = "wrong-diagnostic"
            detail = f"expected diagnostic {key!r}, got: {first_error(output)}"

    return {"row": row, "verdict": verdict, "detail": detail, "seconds": elapsed}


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
    parser.add_argument("--only", choices=("all", "compile", "fail"), default="all")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.objects, exist_ok=True)
    with open(args.manifest, newline="", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    rows = [row for row in all_rows if args.only == "all" or row["expected"] == args.only]

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        results = list(pool.map(lambda row: compile_cell(row, args), rows))
    elapsed = time.monotonic() - started

    failures = [result for result in results if result["verdict"] != "pass"]
    total = len(all_rows)
    expected_failures = sum(1 for row in all_rows if row["expected"] == "fail")

    for result in results:
        if result["verdict"] != "pass":
            row = result["row"]
            print(
                f"MATRIX FAIL [{result['verdict']}] {row['cell']} "
                f"(expected={row['expected']}, diagnostic={row['diagnostic'] or '-'})"
            )
            print(f"    {result['detail']}")
        elif args.verbose:
            row = result["row"]
            print(f"ok {row['cell']} ({row['expected']})")

    print(
        f"policy matrix: {total} cells "
        f"({total - expected_failures} expected to compile, {expected_failures} expected to fail), "
        f"checked {len(rows)} ({args.only}), {len(failures)} mismatches, "
        f"{elapsed:.1f} s with {max(1, args.jobs)} jobs"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

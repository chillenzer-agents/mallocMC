"""Controlled diagnostic ids for the policy matrix.

An expected failure in ``expectations.tsv`` may only name one of these ids.
Matching is intentionally narrow: only ``error:`` lines count, the
``path:line:col:`` prefix is stripped, quotes are normalised, and each message
fragment must match *anchored* at the start of the diagnostic text.  A match in
a ``note:``/``warning:`` line, across two lines, or in the middle of a longer
identifier therefore does not satisfy an expectation.
"""
from __future__ import annotations

import re

COMPILE = "compile"

ANSI = re.compile(r"\x1b\[[0-9;]*m")
ERROR_MARKER = re.compile(r"(?:fatal )?error:")
NON_ERROR_KIND = re.compile(r"(?:^|:\s*)(?:note|warning):")
INCLUDED = "In file included"
QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})

DIAGNOSTICS = {
    "cuda-set-limits-absent": [
        r"'CudaSetLimits' (?:is not a member|has not been declared)",
        r"no member named 'CudaSetLimits'",
        r"'CudaSetLimits' in namespace .* does not name a type",
    ],
    "gallatin-cuda-only": [
        r"static assertion failed: The GallatinCuda creation policy is only available on CUDA",
    ],
    "flatterscatter-needs-properties": [
        r"no type named 'Properties' in",
        r"'Properties' is not a member",
        r"'Properties' is not a type",
    ],
    # Fixture-only: the Scatter+XMallocSIMD page-size constraint is present on
    # this base and is exercised by fixtures/scatter-pagesize-mismatch.cpp.  It
    # deliberately has no expectations.tsv row (it is not part of the grid).
    "scatter-pagesize-mismatch": [
        r"static assertion failed: Pagesize must be the same when combining Scatter and XMallocSIMD",
    ],
}

# The fixture for each id contains this fragment in a note line and behind an
# unrelated prefix on an error line.  The strict matcher must reject both; a
# loose (whole-output or unanchored) matcher would accept them.
SELF_CHECK_TRIGGERS = {
    "cuda-set-limits-absent": "'CudaSetLimits' is not a member",
    "gallatin-cuda-only": "static assertion failed: The GallatinCuda creation policy is only available on CUDA",
    "flatterscatter-needs-properties": "no type named 'Properties' in",
    "scatter-pagesize-mismatch": "static assertion failed: Pagesize must be the same when combining Scatter and XMallocSIMD",
}

DIAGNOSTIC_LABELS = {
    "cuda-set-limits-absent": "CudaSetLimits absent",
    "gallatin-cuda-only": "Gallatin CUDA-only assert",
    "flatterscatter-needs-properties": "Alignment::Noop Properties error",
    "scatter-pagesize-mismatch": "Scatter page-size assert",
}


def error_messages(output: str) -> list[str]:
    """Return the anchored message text of each ``error:`` line."""
    messages = []
    for line in output.splitlines():
        line = ANSI.sub("", line)
        if INCLUDED in line or NON_ERROR_KIND.search(line):
            continue
        marker = ERROR_MARKER.search(line)
        if not marker:
            continue
        remainder = line[marker.end() :].strip().translate(QUOTES)
        messages.append(re.sub(r"\s+", " ", remainder))
    return messages


def diagnostic_matches(output: str, keys: list[str]) -> list[str]:
    messages = error_messages(output)
    matches = []
    for key in keys:
        if key == COMPILE:
            continue
        if any(re.match(pattern, message) for message in messages for pattern in DIAGNOSTICS[key]):
            matches.append(key)
    return matches

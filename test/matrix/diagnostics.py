"""Controlled diagnostic ids for the policy matrix.

An expected failure in ``expectations.tsv`` may only name one of these ids.
Each id maps to one or more regexes.  Matching is done on output with the
``path:line:col:`` prefix removed and quotes normalised, and the regexes anchor
the identifier so a path such as ``.../CudaSetLimits.hpp`` or a mistyped token
such as ``CudaSetLimitz`` cannot satisfy them.
"""
from __future__ import annotations

import re

COMPILE = "compile"

ANSI = re.compile(r"\x1b\[[0-9;]*m")
DIAGNOSTIC_PREFIX = re.compile(r"^.*?:[0-9]+:[0-9]+:\s*")
QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})

DIAGNOSTICS = {
    # reservePoolPolicies/CudaSetLimits.hpp is guarded by
    # ALPAKA_ACC_GPU_CUDA_ENABLED, so the type does not exist off CUDA today.
    "cuda-set-limits-absent": [
        r"'CudaSetLimits' (?:is not a member|has not been declared)",
        r"no member named 'CudaSetLimits'",
        r"'CudaSetLimits' in namespace .* does not name a type",
    ],
    # The non-CUDA stub introduced by the policy-diagnostics PR.
    "cuda-set-limits-stub": [
        r"static assertion failed: .*CudaSetLimits requires a CUDA build",
    ],
    # GallatinCuda::initHeap rejects every non-CUDA accelerator tag.
    "gallatin-cuda-only": [
        r"static assertion failed: The GallatinCuda creation policy is only available on CUDA",
    ],
    # FlatterScatter's AccessBlock reads AlignmentPolicy::Properties; the Noop
    # alignment policy does not provide it today.
    "flatterscatter-needs-properties": [
        r"no type named 'Properties' in",
        r"'Properties' is not a member",
        r"'Properties' is not a type",
    ],
    # Added together with FlatterScatter + XMallocSIMD support.
    "flatterscatter-pagesize-mismatch": [
        r"static assertion failed: Pagesize must be the same when combining FlatterScatter and XMallocSIMD",
    ],
    # OldMalloc cannot recover the base of XMallocSIMD's interior pointers.
    "oldmalloc-xmallocsimd": [
        r"static assertion failed: OldMalloc cannot map coalesced sub-pointers",
    ],
}

DIAGNOSTIC_LABELS = {
    "cuda-set-limits-absent": "CudaSetLimits absent",
    "cuda-set-limits-stub": "CudaSetLimits requires-CUDA assert",
    "gallatin-cuda-only": "Gallatin CUDA-only assert",
    "flatterscatter-needs-properties": "Alignment::Noop Properties error",
    "flatterscatter-pagesize-mismatch": "page-size assert",
    "oldmalloc-xmallocsimd": "OldMalloc/XMallocSIMD assert",
}


def normalize_output(output: str) -> str:
    """Strip paths and ANSI escapes and normalise quotes/whitespace for matching."""
    lines = []
    for line in output.splitlines():
        line = ANSI.sub("", line)
        marker = re.search(r"(?:fatal )?error:", line)
        if marker:
            line = line[marker.start() :]
        else:
            line = DIAGNOSTIC_PREFIX.sub("", line, count=1)
        lines.append(line.translate(QUOTES))
    return re.sub(r"\s+", " ", "\n".join(lines))


def diagnostic_matches(output: str, keys: list[str]) -> list[str]:
    text = normalize_output(output)
    return [key for key in keys if key != COMPILE and any(re.search(p, text) for p in DIAGNOSTICS[key])]

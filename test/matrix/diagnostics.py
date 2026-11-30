"""Controlled diagnostic ids for the policy matrix.

An expected failure in ``expectations.tsv`` may only name one of these ids.
Each id maps to one or more regexes that are tolerant of compiler wording and
ASCII/Unicode quotes, but match the library's own diagnostic text.
"""
from __future__ import annotations

COMPILE = "compile"

DIAGNOSTICS = {
    # reservePoolPolicies/CudaSetLimits.hpp is guarded by
    # ALPAKA_ACC_GPU_CUDA_ENABLED, so the type does not exist off CUDA today.
    "cuda-set-limits-absent": [
        r"CudaSetLimits.*(?:is not a member|no member|has not been declared|undeclared)",
        r"(?:is not a member|no member|has not been declared|undeclared).*CudaSetLimits",
    ],
    # The non-CUDA stub introduced by the policy-diagnostics PR.
    "cuda-set-limits-stub": [
        r"CudaSetLimits requires a CUDA build",
    ],
    # GallatinCuda::initHeap rejects every non-CUDA accelerator tag.
    "gallatin-cuda-only": [
        r"GallatinCuda creation policy is only available on CUDA",
        r"only available on CUDA architectures",
    ],
    # FlatterScatter's AccessBlock reads AlignmentPolicy::Properties; the Noop
    # alignment policy does not provide it today.
    "flatterscatter-needs-properties": [
        r"no type named .*Properties",
        r"Properties.*(?:is not a member|is not a type|not found|has not been declared)",
    ],
    # Added together with FlatterScatter + XMallocSIMD support.
    "flatterscatter-pagesize-mismatch": [
        r"Pagesize must be the same when combining FlatterScatter and XMallocSIMD",
    ],
    # OldMalloc cannot recover the base of XMallocSIMD's interior pointers.
    "oldmalloc-xmallocsimd": [
        r"OldMalloc cannot map coalesced sub-pointers",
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

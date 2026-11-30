#!/usr/bin/env python3
"""Generate one translation unit per mallocMC policy combination.

The matrix covers every combination of the policy axes that the allocator is
templated on, plus the matched FlatterScatter profile.  Each cell only needs to
compile: it defines the ``mallocMC::Allocator`` type, instantiates its
constructor (which instantiates the creation policy's ``initHeap``) and touches
the resulting allocator handle.  Anything that cannot be built is a real
policy-combination defect, so no runtime is required.

The expected outcome of every cell is explicit and lives in this file, not in
"whatever the compiler happens to accept".  ``verify.py`` is handed the
generated manifest and fails the target when a cell does not match its
expectation, including the diagnostic for expected failures.
"""
from __future__ import annotations

import argparse
import csv
import os


CREATIONS = [
    ("Scatter", "mallocMC::CreationPolicies::Scatter<>"),
    ("FlatterScatter", "mallocMC::CreationPolicies::FlatterScatter<>"),
    ("OldMalloc", "mallocMC::CreationPolicies::OldMalloc"),
    ("GallatinCuda", "mallocMC::CreationPolicies::GallatinCuda<>"),
]

# The default FlatterScatter page size (128 KiB) differs from XMallocSIMD's
# (4096 B).  This profile matches them so that the combination is meaningful.
MATCHED_CREATION = (
    "FlatterScatter.Matched",
    "mallocMC::CreationPolicies::FlatterScatter<"
    "mallocMC::CreationPolicies::FlatterScatterAlloc::DefaultHeapConfig<1024U * 1024U, 4096U, 2U>>",
)

DISTRIBUTIONS = [
    ("Noop", "mallocMC::DistributionPolicies::Noop"),
    ("XMallocSIMD", "mallocMC::DistributionPolicies::XMallocSIMD<>"),
]

OOMS = [
    ("ReturnNull", "mallocMC::OOMPolicies::ReturnNull"),
    ("BadAllocException", "mallocMC::OOMPolicies::BadAllocException"),
]

POOLS = [
    ("AlpakaBuf", "mallocMC::ReservePoolPolicies::AlpakaBuf<Acc>"),
    ("CudaSetLimits", "mallocMC::ReservePoolPolicies::CudaSetLimits"),
    ("Noop", "mallocMC::ReservePoolPolicies::Noop"),
]

ALIGNMENTS = [
    ("Shrink", "mallocMC::AlignmentPolicies::Shrink<>"),
    ("Noop", "mallocMC::AlignmentPolicies::Noop"),
]

# PENDING-ON-PR2 (base-dependency guard).
#
# PR #2 (feature/flatterscatter-xmalloc) adds a page-size static_assert for
# FlatterScatter<> + XMallocSIMD<>.  Before it lands these cells compile even
# though the page sizes differ; afterwards they fail with the page-size assert.
# These four cells are therefore allowed to take exactly one of those two
# outcomes today.  When PR #2 is merged, flipping the two pending returns below
# to `return "fail", "<key>"` is a two-line change; the categories can then be
# deleted.
PENDING_ON_PR2 = {
    "FlatterScatter.XMallocSIMD.ReturnNull.AlpakaBuf.Shrink",
    "FlatterScatter.XMallocSIMD.ReturnNull.Noop.Shrink",
    "FlatterScatter.XMallocSIMD.BadAllocException.AlpakaBuf.Shrink",
    "FlatterScatter.XMallocSIMD.BadAllocException.Noop.Shrink",
}

# The same base dependency also changes *which* error four other cells report:
# today Alignment::Noop is rejected first; once the Allocator base class carries
# the page-size assert, that assert is reported first instead.  They must still
# fail either way, so this category allows exactly those two diagnostics (never
# a successful compile).
PENDING_ON_PR2_DIAGNOSTIC = {
    "FlatterScatter.XMallocSIMD.ReturnNull.AlpakaBuf.Noop",
    "FlatterScatter.XMallocSIMD.ReturnNull.Noop.Noop",
    "FlatterScatter.XMallocSIMD.BadAllocException.AlpakaBuf.Noop",
    "FlatterScatter.XMallocSIMD.BadAllocException.Noop.Noop",
}

DIAGNOSTICS = {
    # reservePoolPolicies/CudaSetLimits.hpp is entirely guarded by
    # ALPAKA_ACC_GPU_CUDA_ENABLED, so the type does not exist off CUDA.
    "cuda-set-limits-absent": [
        r"CudaSetLimits.*(?:is not a member|no member|has not been declared|undeclared)",
        r"(?:is not a member|no member|has not been declared|undeclared).*CudaSetLimits",
    ],
    # GallatinCuda::initHeap has a static_assert that rejects every non-CUDA tag.
    "gallatin-cuda-only": [
        r"GallatinCuda creation policy is only available on CUDA",
        r"only available on CUDA architectures",
    ],
    # FlatterScatter's AccessBlock reads AlignmentPolicy::Properties, which the
    # Noop alignment policy does not provide.
    "flatterscatter-needs-properties": [
        r"no type named .*Properties",
        r"Properties.*(?:is not a member|is not a type|not found|has not been declared)",
    ],
    # Added by PR #2; these cells are pending until it lands.
    "flatterscatter-pagesize": [
        r"Pagesize must be the same when combining FlatterScatter and XMallocSIMD",
    ],
}

DIAGNOSTIC_LABELS = {
    "cuda-set-limits-absent": "CudaSetLimits absent",
    "gallatin-cuda-only": "Gallatin CUDA-only assert",
    "flatterscatter-needs-properties": "Alignment::Noop Properties error",
    "flatterscatter-pagesize": "page-size assert",
}


def expectation(cell: str, creation: str, pool: str, alignment: str, on_cuda: bool) -> tuple[str, str]:
    """Return ``(outcome, diagnostic-key)`` for one cell.

    Order matters: a Gallatin cell with CudaSetLimits already dies on the absent
    type before its own static_assert is reached, and the PR-#2 diagnostic cells
    must be classified before the generic Alignment::Noop rule.
    """
    if not on_cuda and pool == "CudaSetLimits":
        return "fail", "cuda-set-limits-absent"
    if not on_cuda and creation == "GallatinCuda":
        return "fail", "gallatin-cuda-only"
    if cell in PENDING_ON_PR2_DIAGNOSTIC:
        return "pending-on-pr2-diagnostic", "flatterscatter-needs-properties,flatterscatter-pagesize"
    if cell in PENDING_ON_PR2:
        return "pending-on-pr2", "flatterscatter-pagesize"
    if creation.startswith("FlatterScatter") and alignment == "Noop":
        return "fail", "flatterscatter-needs-properties"
    return "compile", ""


HEADER = """\
// GENERATED by test/matrix/generate.py -- do not edit by hand.
// cell: @CELL@
#include <mallocMC/allocator.hpp>
#include <mallocMC/creationPolicies/OldMalloc.hpp>
#include <mallocMC/creationPolicies/Scatter.hpp>
#include <mallocMC/creationPolicies/FlatterScatter.hpp>
#include <mallocMC/creationPolicies/GallatinCuda.hpp>
#include <mallocMC/distributionPolicies/Noop.hpp>
#include <mallocMC/distributionPolicies/XMallocSIMD.hpp>
#include <mallocMC/oOMPolicies/ReturnNull.hpp>
#include <mallocMC/oOMPolicies/BadAllocException.hpp>
#include <mallocMC/reservePoolPolicies/AlpakaBuf.hpp>
#include <mallocMC/reservePoolPolicies/CudaSetLimits.hpp>
#include <mallocMC/reservePoolPolicies/Noop.hpp>
#include <mallocMC/alignmentPolicies/Shrink.hpp>
#include <mallocMC/alignmentPolicies/Noop.hpp>

#include <alpaka/alpaka.hpp>

#include <cstddef>

namespace
{
    using Dim = alpaka::DimInt<1>;
    using Idx = std::uint32_t;
    using Acc = alpaka::AccCpuSerial<Dim, Idx>;

    using Allocator = mallocMC::Allocator<
        alpaka::AccToTag<Acc>,
        @CREATION@,
        @DISTRIBUTION@,
        @OOM@,
        @POOL@,
        @ALIGNMENT@>;

    // A non-template function is compiled unconditionally.  Constructing the
    // allocator here instantiates the constructor and the creation policy's
    // initHeap(), and the handle makes sure the allocator handle type is
    // complete -- exactly the parts that the policy combinations touch.
    void instantiate(alpaka::Dev<Acc> const& dev, alpaka::Queue<Acc, alpaka::Blocking>& queue)
    {
        Allocator allocator{dev, queue, std::size_t{256} * 1024 * 1024};
        auto handle = allocator.getAllocatorHandle();
        (void) handle;
    }
} // namespace

int main()
{
    // ODR-use the function so the allocator instantiation above cannot be
    // discarded before its template bodies are checked.
    auto* instantiatePointer = &instantiate;
    (void) instantiatePointer;
    return 0;
}
"""


def render(cell: str, creation: str, distribution: str, oom: str, pool: str, alignment: str) -> str:
    text = HEADER
    for key, value in (
        ("@CELL@", cell),
        ("@CREATION@", creation),
        ("@DISTRIBUTION@", distribution),
        ("@OOM@", oom),
        ("@POOL@", pool),
        ("@ALIGNMENT@", alignment),
    ):
        text = text.replace(key, value)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="output directory (cells/ + manifest.csv)")
    parser.add_argument("--on-cuda", action="store_true", help="expect CUDA-only policies to be available")
    args = parser.parse_args()

    cells_dir = os.path.join(args.out, "cells")
    os.makedirs(cells_dir, exist_ok=True)
    for name in os.listdir(cells_dir):
        if name.endswith(".cpp"):
            os.remove(os.path.join(cells_dir, name))

    rows = []

    def add(
        creation_name,
        creation_type,
        distribution_name,
        distribution_type,
        oom_name,
        oom_type,
        pool_name,
        pool_type,
        alignment_name,
        alignment_type,
    ):
        cell = f"{creation_name}.{distribution_name}.{oom_name}.{pool_name}.{alignment_name}"
        outcome, diagnostic = expectation(cell, creation_name, pool_name, alignment_name, args.on_cuda)
        with open(os.path.join(cells_dir, cell + ".cpp"), "w", encoding="utf-8") as f:
            f.write(render(cell, creation_type, distribution_type, oom_type, pool_type, alignment_type))
        rows.append(
            {
                "cell": cell,
                "creation": creation_name,
                "distribution": distribution_name,
                "oom": oom_name,
                "pool": pool_name,
                "alignment": alignment_name,
                "expected": outcome,
                "diagnostic": diagnostic,
            }
        )

    for creation_name, creation_type in CREATIONS:
        for distribution_name, distribution_type in DISTRIBUTIONS:
            for oom_name, oom_type in OOMS:
                for pool_name, pool_type in POOLS:
                    for alignment_name, alignment_type in ALIGNMENTS:
                        add(
                            creation_name,
                            creation_type,
                            distribution_name,
                            distribution_type,
                            oom_name,
                            oom_type,
                            pool_name,
                            pool_type,
                            alignment_name,
                            alignment_type,
                        )

    # The matched profile is only meaningful with XMallocSIMD.
    matched_name, matched_type = MATCHED_CREATION
    xmalloc_name, xmalloc_type = DISTRIBUTIONS[1]
    for oom_name, oom_type in OOMS:
        for pool_name, pool_type in POOLS:
            for alignment_name, alignment_type in ALIGNMENTS:
                add(
                    matched_name,
                    matched_type,
                    xmalloc_name,
                    xmalloc_type,
                    oom_name,
                    oom_type,
                    pool_name,
                    pool_type,
                    alignment_name,
                    alignment_type,
                )

    def check_pending(expected: str, names: set[str]) -> None:
        actual = {row["cell"] for row in rows if row["expected"] == expected}
        if actual != names:
            raise SystemExit(f"{expected} must match exactly {sorted(names)}; generated {sorted(actual)}")

    check_pending("pending-on-pr2", PENDING_ON_PR2)
    check_pending("pending-on-pr2-diagnostic", PENDING_ON_PR2_DIAGNOSTIC)

    with open(os.path.join(args.out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # CMake consumes these lists: expected compiles become real targets (so a
    # rejected valid combination breaks the build), expected failures are
    # checked by verify.py (so an accepted invalid combination breaks it too).
    # Pending cells are compiled by verify.py, never as build targets, because
    # their outcome is allowed to change when PR #2 lands.
    cell_lists = (
        ("MATRIX_COMPILE_CELLS", ("compile",)),
        ("MATRIX_FAIL_CELLS", ("fail",)),
        ("MATRIX_PENDING_CELLS", ("pending-on-pr2", "pending-on-pr2-diagnostic")),
    )
    with open(os.path.join(args.out, "cells.cmake"), "w", encoding="utf-8") as f:
        for variable, outcomes in cell_lists:
            f.write(f"set({variable}\n")
            for row in rows:
                if row["expected"] in outcomes:
                    f.write(f'  "{row["cell"]}"\n')
            f.write(")\n\n")

    compiles = sum(1 for row in rows if row["expected"] == "compile")
    fails = sum(1 for row in rows if row["expected"] == "fail")
    pending = len(rows) - compiles - fails
    print(
        f"generated {len(rows)} cells ({compiles} expected to compile, "
        f"{fails} expected to fail, {pending} pending on PR #2) in {cells_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

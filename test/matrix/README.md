# Policy-combination compile matrix

`mallocMC_BUILD_POLICY_MATRIX=ON` generates one translation unit per policy
combination (108 cells: 96 naive plus 12 matched FlatterScatter cells). Each TU
defines `mallocMC::Allocator<...>`, instantiates its constructor/`initHeap`, and
instantiates the device allocator's `malloc`/`free` path so the distribution
axis is compiled too. The matrix is CPU-serial only.

## Expectations are data, not a policy

`expectations.tsv` has exactly one row per cell: `cell<TAB>outcome`. `outcome`
is either `compile` or one controlled diagnostic id from `diagnostics.py`.
There is no multi-outcome syntax and there are no wildcards.

A PR that changes a cell's outcome regenerates this table in the same PR; the
diff is the review artefact. A codified regression is a review failure, not a
tool failure. `policyMatrixUpdate` prints the proposed diff and writes nothing;
`policyMatrixUpdateForce` writes it. `verify.py --update` refuses to run when
`CI` or `GITHUB_ACTIONS` is set, and `policyMatrix` never passes it, so a green
build cannot silently self-heal.

## Trust boundary

The 44 cells whose outcome is `compile` are the primary gate. The expected-fail
rows only assert the recorded diagnostic. Of those rows, 36 fail before
reaching their own policy code because the `CudaSetLimits` pool type is
unavailable off CUDA, and 16 Gallatin cells fail on availability. "108 cells" is
a cell count, not 108 independent policy paths.

## Matching and self-checks

Only `error:` lines are considered. `note:`/`warning:` lines and `In file
included` are dropped, the `path:line:col:` prefix is stripped, quotes are
normalised, and each message fragment must match anchored at the start of the
diagnostic. A match in a note line, across two lines, or in the middle of a
longer identifier therefore cannot satisfy an expectation.

Every id has a synthetic trap fixture in `fixtures/diagnostics/<id>.txt`; each
contains the trigger both in a `note:` line and behind an unrelated prefix on
an `error:` line. The self-checks reject all of them on every run, so loosening
a regex or re-admitting note lines fails the build. `fixtures/CudaSetLimits-typo.cpp`
adds a compiled mistyped-token trap.

`fixtures/scatter-pagesize-mismatch.cpp` deliberately uses
`Scatter<pagesize 8192>` with `XMallocSIMD<>` (4096) to exercise the
Scatter/XMallocSIMD page-size assert, which every grid cell otherwise misses.
It is a fixture, not a grid cell; relaxing that assert makes it an unexpected
pass.

## Diagnostic ids

Table ids: `cuda-set-limits-absent`, `gallatin-cuda-only`,
`flatterscatter-needs-properties`. Fixture-only: `scatter-pagesize-mismatch`
(the constraint is on this base and is exercised by the mismatch fixture).

Ids for constraints that arrive with other PRs are deliberately absent here and
must be re-added with the PR that introduces them: `cuda-set-limits-stub`
(policy-diagnostics PR), `flatterscatter-pagesize-mismatch`
(FlatterScatter/XMallocSIMD PR), and `oldmalloc-xmallocsimd`
(policy-contracts PR).

## Coverage limits

Gallatin coverage is 16 of 24 `GallatinCuda` cells: the 8
`GallatinCuda x CudaSetLimits` cells fail earlier on the absent pool and do not
reach the Gallatin guard. Gallatin is also exempt from device-path
instantiation because its device path is CUDA-only; those cells exercise the
`initHeap` guard instead. All other creation policies instantiate the
distribution path.

## Backends and flags

The table and cells assume `alpaka::AccCpuSerial`. Enabling CUDA, HIP, OMP,
TBB, or SYCL together with `mallocMC_BUILD_POLICY_MATRIX` is a CMake
`FATAL_ERROR`. Alpaka's plain `INTERFACE_COMPILE_OPTIONS` are forwarded to the
shelled-out check cells so they match the executable targets.

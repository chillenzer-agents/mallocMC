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
diff is the review artefact. The gate is blind to nothing: an unexpected pass,
an unexpected failure, or a wrong diagnostic all fail CI. Consequently a PR
that changes a cell without updating the table fails CI; that is intended.

Regenerate with:

```
cmake --build <build> --target policyMatrixUpdate
```

`verify.py --update` rewrites the table from the current tree. It refuses to run
when `CI` or `GITHUB_ACTIONS` is set, and the `policyMatrix` target never passes
`--update`, so a green build cannot silently self-heal. Review the resulting
`git diff` before committing it.

## Matching and coverage limits

Diagnostics are matched after stripping the `path:line:col:` prefix and
normalising quotes, with anchored identifiers. The source path often contains a
policy name (`CudaSetLimits.hpp`), so matching the raw output would be a
false-positive trap. A fixture with a deliberately mistyped `CudaSetLimitsExtra`
token checks this on every run.

Gallatin coverage is 16 of 24 `GallatinCuda` cells: the 8
`GallatinCuda x CudaSetLimits` cells fail earlier on the absent/stub pool and do
not reach the Gallatin guard. Gallatin is also exempt from the device-path
instantiation because its device path is CUDA-only; those cells exercise the
`initHeap` guard instead. All other creation policies instantiate the
distribution path.

## Backends and flags

The table and cells assume `alpaka::AccCpuSerial`. Enabling CUDA, HIP, OMP,
TBB, or SYCL together with `mallocMC_BUILD_POLICY_MATRIX` is a CMake
`FATAL_ERROR`. Alpaka's plain `INTERFACE_COMPILE_OPTIONS` are forwarded to the
shelled-out check cells so they match the executable targets.

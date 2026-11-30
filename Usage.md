Usage
=====

Step 1: include
---------------

There is one header file that will include *all* necessary files:

```c++
#include <mallocMC/mallocMC.hpp>
```

The examples below assume that `Acc` is your alpaka accelerator type. For a
CPU build you can use, for instance,

```c++
using Acc = alpaka::AccCpuSerial<alpaka::DimInt<1>, std::size_t>;
```

Step 2a: choose policies
-----------------------

Each instance of a policy based allocator is composed through 5 **policies**.
Each policy is expressed as a **policy class**.

Currently, there are the following policy classes available:

|Policy                 | Policy Classes (implementations) | description |
|-------                |----------------------------------| ----------- |
|**CreationPolicies**   | Scatter`<conf1,conf2>`           | A scattered allocation to tradeoff fragmentation for allocation time, as proposed in [ScatterAlloc](http://ieeexplore.ieee.org/xpl/articleDetails.jsp?arnumber=6339604). `Scatter` takes exactly two template parameters: `conf1` configures the heap layout and `conf2` determines the hashing parameters. The alignment policy is not one of them; `Allocator` supplies it and injects it through `Scatter::AlignmentAwarePolicy`. |
|                       | FlatterScatter`<conf1,conf2,conf3>` | Another scattered allocation algorithm similar in spirit to `Scatter` but with a flatter hierarchy and stronger concurrency invariants. `conf1` configures the heap layout and `conf2` the hashing parameters. The class does declare a third template parameter, but `Allocator` rebinds it through `FlatterScatter::AlignmentAwarePolicy`, so a value passed there is silently ignored; the effective alignment policy always comes from `Allocator`. |
|                       | OldMalloc                        | Device-side malloc/new and free/delete syscalls as implemented on the given device. |
|                       | GallatinCuda`<bytes_per_segment,smallest_slice,largest_slice>` | CUDA-only prototype allocator built on the Gallatin library that manages its own device memory. Defaults are 16 MiB segments with 16 B smallest and 4096 B largest slices. Use it with `ReservePoolPolicies::Noop`. |
|**DistributionPolicies** | XMallocSIMD`<conf>`            | SIMD optimization for warp-wide allocation on NVIDIA CUDA and AMD HIP accelerators, as proposed by [XMalloc](http://ieeexplore.ieee.org/xpl/articleDetails.jsp?arnumber=5577907). `conf` is used to determine the pagesize. Compatible with *Scatter* and *FlatterScatter* (their page sizes must match `conf`'s). On GPU backends it hands out interior sub-pointers, so it is **not** compatible with *OldMalloc* or *GallatinCuda*; on CPU backends coalescing is inactive, so the combination is harmless there. |
|                       | Noop                             | no workload distribution at all |
|**OOMPolicies**        | ReturnNull                       | pointers will be *nullptr*, if the request could not be fulfilled |
|                       | BadAllocException                | throws a `std::bad_alloc` exception on accelerators that support exceptions. On NVIDIA CUDA and AMD HIP this policy cannot throw: it compiles to `assert(false)` and, in release builds (`NDEBUG`), the assertion is compiled out and it silently degrades to `ReturnNull`. See `include/mallocMC/oOMPolicies/BadAllocException.hpp`. |
|**ReservePoolPolicies** | AlpakaBuf`<Acc>`                | Allocate a fixed-size buffer in an `alpaka`-provided container. |
|                       | CudaSetLimits                    | call to `CudaSetLimits` to increase the available Heap (e.g. when using *OldMalloc*). NVIDIA CUDA only. |
|                       | Noop                             | no pool at all; use this for policies that manage their own memory (e.g. *OldMalloc*, *GallatinCuda*) |
|**AlignmentPolicies**  | Shrink`<conf>`                   | shrinks the pool so that the starting pointer is well aligned, applies padding to requested memory chunks. `conf` is used to determine the alignment|
|                       | Noop                             | no alignment at all |

The policies are not freely interchangeable within a column. `Scatter` and
`FlatterScatter` allocate from a caller-provided pool, so they must be paired
with a pool-providing reserve policy such as `AlpakaBuf<Acc>` (the only one
shipped); using `Noop` there leaves the pool null and the allocator unusable.
`Noop` is the reserve policy for creation policies that manage their own
memory (`OldMalloc`, `GallatinCuda`), while `CudaSetLimits` is only for
`OldMalloc` on CUDA — `GallatinCuda` already manages the CUDA malloc-heap limit
itself. `AlignmentPolicies::Noop` performs no alignment at all — it neither
aligns the pool nor pads requests — so it provides no alignment guarantee,
whereas `Shrink<>` does both.

The user has to choose one of each policy that will form a useful allocator
(see [here](Usage.md#step-2c-combine-policies)). The policies live in the
namespaces `mallocMC::CreationPolicies`, `mallocMC::DistributionPolicies`,
`mallocMC::OOMPolicies`, `mallocMC::ReservePoolPolicies` and
`mallocMC::AlignmentPolicies` (note the plural).

Step 2b: configure policies
---------------------------

Some of those policies are templates that can be configured through a
configuration struct. The default struct can be accessed through
```PolicyNamespace::PolicyClass<>::Properties```, which allows to
inherit a struct to modify some of its parameters before passing it
to the policy class:

```c++
// configure the AlignmentPolicy "Shrink"
struct ShrinkConfig : mallocMC::AlignmentPolicies::Shrink<>::Properties {
  static constexpr auto dataAlignment = 16;
};
```

Step 2c: combine policies
-------------------------

After configuring the chosen policies, they can be used as template
parameters to create the desired allocator type. The first template parameter
of `mallocMC::Allocator` is an alpaka accelerator **tag**, obtained with
`alpaka::AccToTag<Acc>`:

```c++
using namespace mallocMC;

using Allocator1 = mallocMC::Allocator<
  alpaka::AccToTag<Acc>,
  CreationPolicies::OldMalloc,
  DistributionPolicies::Noop,
  OOMPolicies::ReturnNull,
  ReservePoolPolicies::Noop,        // on NVIDIA CUDA use ReservePoolPolicies::CudaSetLimits
  AlignmentPolicies::Noop
>;
```

`Allocator1` will resemble the behaviour of classical device-side allocation known
from NVIDIA CUDA since compute capability sm_20. To get a more novel allocator, one
could create the following alias instead:

```c++
using namespace mallocMC;

using ScatterAllocator = mallocMC::Allocator<
  alpaka::AccToTag<Acc>,
  CreationPolicies::Scatter<>,
  DistributionPolicies::XMallocSIMD<>,
  OOMPolicies::ReturnNull,
  ReservePoolPolicies::AlpakaBuf<Acc>,
  AlignmentPolicies::Shrink<ShrinkConfig>
>;
```

Notice, how the policy classes `Scatter` and `XMallocSIMD` are instantiated without
template arguments to use the default configuration. `Shrink` however uses the
configuration struct defined above.

`FlatterScatter` and `XMallocSIMD` are only compatible if their page sizes
agree, and this is enforced by a `static_assert`. The defaults do **not**
agree: `FlatterScatter<>` uses 128 KiB pages, whereas `XMallocSIMD<>` uses
4096 B pages. A working combination therefore configures the heap explicitly:

```c++
using FlatterScatterHeapConfig =
  mallocMC::CreationPolicies::FlatterScatterAlloc::DefaultHeapConfig<1024U * 1024U, 4096U, 2U>;

using FlatterScatterAllocator = mallocMC::Allocator<
  alpaka::AccToTag<Acc>,
  mallocMC::CreationPolicies::FlatterScatter<FlatterScatterHeapConfig>,
  mallocMC::DistributionPolicies::XMallocSIMD<>,
  mallocMC::OOMPolicies::ReturnNull,
  mallocMC::ReservePoolPolicies::AlpakaBuf<Acc>,
  mallocMC::AlignmentPolicies::Shrink<ShrinkConfig>
>;
```

`FlatterScatter` requires an alignment policy that provides
`Properties::dataAlignment`; `Shrink<>` satisfies this.

### Coalescing with `XMallocSIMD`

`XMallocSIMD` is the only distribution policy that changes the meaning of an
allocation:

- Within a warp it coalesces the requests of several lanes into a single chunk.
  One lane allocates the summed size (plus a 16-byte header), and every
  participating lane receives a pointer *inside* that chunk. The chunk base
  itself is never handed out. Only requests smaller than `pagesize / warpSize`
  participate in coalescing; requests of that size or larger are handled
  individually.
- Freeing is all-or-nothing. Every participating lane must call `free` on the
  pointer its own `malloc` returned; the underlying chunk is released only when
  the last participant frees. If one participant never frees, the whole chunk
  leaks.
- Pass to `free` exactly the pointer that `malloc` returned for that lane. Do
  not free the chunk base, a pointer belonging to another lane, or an adjusted
  pointer.
- Coalescing is implemented only in device code (`MALLOCMC_DEVICE_COMPILE`).
  On CPU accelerators it is disabled and every request is served individually;
  this is the expected degenerate case.

Because the chunk base is never handed out, `XMallocSIMD` requires a creation
policy that can recover it from the interior pointer when freeing. `Scatter`
and `FlatterScatter` can. `OldMalloc` cannot: its `destroy` calls `::free` on
the interior pointer itself (`OldMalloc.hpp:64-68`), and `GallatinCuda`'s
`destroy` likewise hands the interior pointer straight to `heap->free`. On GPU
backends, do not combine `OldMalloc` or `GallatinCuda` with `XMallocSIMD`. On
CPU backends coalescing is inactive, so no interior pointers are produced.

Step 3: instantiate allocator
-----------------------------

To use the defined allocator type, create an instance with the device, a queue
and the desired heap size:

```c++
ScatterAllocator sa(dev, queue, 3U * 1024U * 1024U * 1024U); // heap size of 3GiB
```

The allocator constructor takes `(dev, queue, heapSize)`. `heapSize` defaults
to 8 MiB, which is far too small for `Scatter<>` and for `FlatterScatter<>`
with its default 128 MiB access blocks (see the table below), so pass an
explicit size. The allocator object offers the following methods

| Name | description |
|---------------------- |-------------------------|
| getAllocatorHandle()   | Acquire a handle from the allocator that can be used in kernels to allocate memory on device. |
| getAvailableSlots(dev, queue, slotSize)   | Determines number of allocatable slots of a certain size on the host. This only works, if the chosen CreationPolicy supports it (can be found through `mallocMC::Traits<ScatterAllocator>::providesAvailableSlots`) |

One should note that on a running system with multiple threads manipulating
memory the information provided by `getAvailableSlots` is stale the moment it's
acquired and so relying on this information to be accurate is not recommended.
It is supposed to be used in initialisation/finalisation phases without dynamic
memory allocations or in tests.

### Minimum heap sizes

The scatter-based creation policies carve the pool into access blocks and
metadata, so a too-small heap makes the initialisation divide by zero (or leave
zero access blocks). Request at least:

| Creation policy (default config) | Minimum heap | Why |
|----------------------------------|--------------|-----|
| `Scatter<>`                      | 2,153,906,176 B (≈2.006 GiB) | `Scatter::initDeviceFunction` computes `numblocks = memorysize / accessblocksize` and then divides by `numblocks`. With the shipped defaults (`accessblocksize = 2 GiB`, `pagesize = 4096 B`, `regionsize = 16`, `sizeof(PTE) = 12 B`) the smallest heap with `numblocks >= 1` is `32768 * (16 * (12 + 4096) + 4) B`. A 512 MiB heap yields `numblocks == 0`. |
| `FlatterScatter<>`               | 134,217,728 B (128 MiB) | `Heap::numBlocks(heapSize)` is `heapSize / accessblocksize`; the default `accessblocksize` is 128 MiB, so a smaller heap holds zero access blocks. |
| `OldMalloc`                      | 0 B with `ReservePoolPolicies::Noop` | `OldMalloc::initHeap` is empty and `Noop` reserves nothing, so the constructor size is ignored; allocation uses the device `::malloc`. With `CudaSetLimits` the constructor argument instead becomes the CUDA `cudaLimitMallocHeapSize`, so pass the desired device malloc-heap size rather than 0. |

The reserve-pool and alignment policies can shave a few bytes off the requested
size (e.g. `Shrink` trims the pool for alignment), so add a small margin when
you target a minimum. The numbers above are the exact creation-policy limits;
`OldMalloc` with `CudaSetLimits` is the exception described in its row.

Step 4: use dynamic memory allocation in a kernel
-------------------------------------------------

A handle to the allocator object must be passed to each kernel. The handle type is defined as an internal type of the allocator. Inside the kernel, this handle can be used to request memory.

The handle offers the following methods:

| Name | description |
|---------------------- |-------------------------|
| malloc(acc, size_t) | Allocates memory on the accelerator and returns a `void*`. |
| free(acc, void*)     | Frees memory on the accelerator. |
| getAvailableSlots(acc, slotSize)   | Determines number of allocatable slots of a certain size. This only works, if the chosen CreationPolicy supports it (can be found through `mallocMC::Traits<ScatterAllocator>::providesAvailableSlots`).|

The comments on `getAvailableSlots` from above hold all the same.
A simplistic example would look like this:

```c++
#include <alpaka/alpaka.hpp>
#include <mallocMC/mallocMC.hpp>

#include <cstddef>

using Dim = alpaka::DimInt<1>;
using Idx = std::size_t;
using Acc = alpaka::AccCpuSerial<Dim, Idx>; // replace with your accelerator

using ScatterAllocator = mallocMC::Allocator<
    alpaka::AccToTag<Acc>,
    mallocMC::CreationPolicies::Scatter<>,
    mallocMC::DistributionPolicies::XMallocSIMD<>,
    mallocMC::OOMPolicies::ReturnNull,
    mallocMC::ReservePoolPolicies::AlpakaBuf<Acc>,
    mallocMC::AlignmentPolicies::Shrink<>>;

struct ExampleKernel
{
    ALPAKA_FN_ACC void operator()(Acc const& acc, ScatterAllocator::AllocatorHandle sah) const
    {
        int* a = static_cast<int*>(sah.malloc(acc, sizeof(int) * 42U));
        // ... use *a ...
        sah.free(acc, a);
    }
};

auto main() -> int
{
    auto const platform = alpaka::Platform<Acc>{};
    auto const dev = alpaka::getDevByIdx(platform, 0);
    auto queue = alpaka::Queue<Acc, alpaka::Blocking>{dev};

    // Default Scatter<> needs at least 2,153,906,176 B of heap (see the table above).
    ScatterAllocator sa(dev, queue, 3U * 1024U * 1024U * 1024U);

    auto const workDiv = alpaka::WorkDivMembers<Dim, Idx>{Idx{1}, Idx{1}, Idx{1}};
    alpaka::enqueue(
        queue,
        alpaka::createTaskKernel<Acc>(workDiv, ExampleKernel{}, sa.getAllocatorHandle()));
    return 0;
}
```

For more usage examples, have a look at the [examples](examples).

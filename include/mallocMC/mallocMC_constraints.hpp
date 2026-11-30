/*
  mallocMC: Memory Allocator for Many Core Architectures.
  https://www.hzdr.de/crp

  Copyright 2014-2024 Institute of Radiation Physics,
                 Helmholtz-Zentrum Dresden - Rossendorf

  Author(s):  Carlchristian Eckert - c.eckert ( at ) hzdr.de
              Julian Lenz - j.lenz ( at ) hzdr.de

  Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files (the "Software"), to deal
  in the Software without restriction, including without limitation the rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in
  all copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
  THE SOFTWARE.
*/

#pragma once

#include "creationPolicies/GallatinCuda.hpp"
#include "creationPolicies/OldMalloc.hpp"
#include "creationPolicies/Scatter.hpp"
#include "distributionPolicies/Noop.hpp"
#include "distributionPolicies/XMallocSIMD.hpp"
#include "oOMPolicies/BadAllocException.hpp"
#include "reservePoolPolicies/Noop.hpp"

#include <type_traits>

namespace mallocMC
{
    /** The default PolicyCheckers (do always succeed)
     */
    template<typename Policy1>
    class PolicyCheck1
    {
    };

    template<typename Policy1, typename Policy2>
    class PolicyCheck2
    {
    };

    template<typename Policy1, typename Policy2, typename Policy3>
    class PolicyCheck3
    {
    };

    template<typename Policy1, typename Policy2, typename Policy3, typename Policy4>
    class PolicyCheck4
    {
    };

    template<typename Policy1, typename Policy2, typename Policy3, typename Policy4, typename Policy5>
    class PolicyCheck5
    {
    };

    /** Enforces constraints on policies or combinations of polices
     *
     * Uses template specialization of PolicyChecker
     */
    template<
        typename T_CreationPolicy,
        typename T_DistributionPolicy,
        typename T_OOMPolicy,
        typename T_GetHeapPolicy,
        typename T_AlignmentPolicy>

    class PolicyConstraints
        : PolicyCheck2<T_CreationPolicy, T_DistributionPolicy>
        , PolicyCheck3<T_CreationPolicy, T_DistributionPolicy, T_GetHeapPolicy>
        , PolicyCheck4<T_CreationPolicy, T_DistributionPolicy, T_OOMPolicy, T_GetHeapPolicy>
    {
    };

    /** Scatter and XMallocSIMD need the same pagesize!
     *
     * This constraint ensures that if the CreationPolicy "Scatter" and the
     * DistributionPolicy "XMallocSIMD" are selected, they are configured to use
     * the same value for their "pagesize"-parameter.
     */
    template<typename x, typename y, typename z>
    class PolicyCheck2<typename CreationPolicies::Scatter<x, y>, typename DistributionPolicies::XMallocSIMD<z>>
    {
        static_assert(x::pagesize == z::pagesize, "Pagesize must be the same when combining Scatter and XMallocSIMD");
    };

    /** OldMalloc cannot free the interior pointers XMallocSIMD distributes
     *
     * On CUDA/HIP device code XMallocSIMD::create returns
     * warp_res[warpid] + myoffset, an interior pointer into a coalesced chunk
     * with an offset of at least 16 bytes. DeviceAllocator::free forwards
     * exactly that pointer to
     * CreationPolicy::AlignmentAwarePolicy<Alignment>::destroy, and
     * OldMalloc::destroy is an unconditional ::free(mem), which cannot recover
     * the chunk base. Host builds do not coalesce and return the base pointer,
     * but the combination is rejected unconditionally because the same
     * allocator type may be compiled for a GPU backend.
     */
    template<typename T_Config>
    class PolicyCheck2<CreationPolicies::OldMalloc, DistributionPolicies::XMallocSIMD<T_Config>>
    {
        static_assert(
            !std::is_same_v<T_Config, T_Config>,
            "XMallocSIMD distributes interior sub-pointers on CUDA/HIP device code, and OldMalloc::destroy cannot "
            "recover the chunk base from them. The combination is rejected unconditionally because the same allocator "
            "type may be compiled for a GPU backend, where the free would be invalid. "
            "Use Scatter or FlatterScatter as CreationPolicy with XMallocSIMD.");
    };

    /** GallatinCuda only supports Noop reserve pool and Noop distribution
     *
     * GallatinCuda performs its own pool management (the equivalent of
     * cudaLimitMallocHeapSize) and implements its own distribution, so it does
     * not compose with any other reserve pool or distribution policy. This
     * specialization is only instantiated when GallatinCuda is actually
     * selected, so it does not affect builds that do not use Gallatin.
     */
    template<
        size_t T_BytesPerSegment,
        size_t T_SmallestSlice,
        size_t T_LargestSlice,
        typename T_DistributionPolicy,
        typename T_ReservePoolPolicy>
    class PolicyCheck3<
        CreationPolicies::GallatinCuda<T_BytesPerSegment, T_SmallestSlice, T_LargestSlice>,
        T_DistributionPolicy,
        T_ReservePoolPolicy>
    {
        // Mirror the availability gate of GallatinCudaImpl::initHeap
        // (creationPolicies/GallatinCuda.hpp:133-136), which accepts only
        // alpaka::TagGpuCudaRt. On non-CUDA builds that assert must remain the
        // one that fires, so do not mask it with a B3 diagnostic. PolicyCheck3
        // has no accelerator type, so ALPAKA_ACC_GPU_CUDA_ENABLED is the
        // preprocessor proxy for the CUDA accelerator being selected.
#ifdef ALPAKA_ACC_GPU_CUDA_ENABLED
        static_assert(
            std::is_same_v<T_DistributionPolicy, DistributionPolicies::Noop>,
            "GallatinCuda does its own distribution and only supports DistributionPolicies::Noop; select Noop "
            "instead of the configured distribution policy.");
        static_assert(
            std::is_same_v<T_ReservePoolPolicy, ReservePoolPolicies::Noop>,
            "GallatinCuda ignores the reserve pool and manages its own memory; a non-Noop pool would only waste "
            "device memory. Select ReservePoolPolicies::Noop instead.");
#endif
    };

    /** BadAllocException cannot throw on CUDA/HIP
     *
     * Under ALPAKA_LANG_CUDA or ALPAKA_COMP_HIP, BadAllocException::handleOOM
     * compiles to assert(false) and then falls through to return mem. With
     * NDEBUG this silently degrades to ReturnNull without any diagnostic, so
     * the policy is rejected on these backends.
     */
    template<typename T_CreationPolicy, typename T_DistributionPolicy, typename T_ReservePoolPolicy>
    class PolicyCheck4<T_CreationPolicy, T_DistributionPolicy, OOMPolicies::BadAllocException, T_ReservePoolPolicy>
    {
#if ALPAKA_LANG_CUDA || ALPAKA_COMP_HIP
        static_assert(
            !std::is_same_v<T_CreationPolicy, T_CreationPolicy>,
            "BadAllocException cannot throw on CUDA/HIP: handleOOM degrades to assert(false) under NDEBUG and then "
            "returns the allocation without a diagnostic. Use OOMPolicies::ReturnNull on this backend.");
#endif
    };

} // namespace mallocMC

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

#include "creationPolicies/Scatter.hpp"
#include "distributionPolicies/XMallocSIMD.hpp"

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

    // --- PR #9: coalesced XMallocSIMD chunk headers require 4-byte-aligned chunk bases. ---
    // XMallocSIMD::distribute stores the participant counter with a bare `uint32_t` write at the chunk base.
    // Scatter and FlatterScatter derive that base from the padded request size, so every value returned by
    // AlignmentPolicy::applyPadding must be a multiple of 4. We test the function that actually pads, not a parallel
    // property: Shrink's effective alignment can be overridden with -DMALLOCMC_AP_SHRINK_DATAALIGNMENT (which does not
    // change Properties::dataAlignment), so only applyPadding can decide whether the store is safe. The residue test
    // is sufficient for a policy that rounds requests up to a power-of-two alignment (the in-tree Shrink): every
    // request then lands on a multiple of 4 iff residues 0..3 do. It is not a general proof: a policy that returns,
    // say, 5 for n=5 would pass, and alignPool is not inspected here. Extend this trait if a policy decouples padding
    // from rounding. External policies in this combination must also provide a constexpr applyPadding.
    namespace CreationPolicies
    {
        template<typename, typename, typename>
        struct FlatterScatter;
    } // namespace CreationPolicies

    namespace detail
    {
        template<typename T>
        struct IsScatterOrFlatterScatter
        {
            static constexpr bool value = false;
        };

        template<typename T_Config, typename T_Hashing>
        struct IsScatterOrFlatterScatter<CreationPolicies::Scatter<T_Config, T_Hashing>>
        {
            static constexpr bool value = true;
        };

        template<typename T_HeapConfig, typename T_HashConfig, typename T_FlatterScatterAlignment>
        struct IsScatterOrFlatterScatter<
            CreationPolicies::FlatterScatter<T_HeapConfig, T_HashConfig, T_FlatterScatterAlignment>>
        {
            static constexpr bool value = true;
        };

        template<typename T>
        struct IsXMallocSIMD
        {
            static constexpr bool value = false;
        };

        template<typename T_Config>
        struct IsXMallocSIMD<DistributionPolicies::XMallocSIMD<T_Config>>
        {
            static constexpr bool value = true;
        };

        template<typename T_CreationPolicy, typename T_DistributionPolicy, typename T_AlignmentPolicy>
        consteval bool xmallocSIMDChunkBaseIsAligned()
        {
            if constexpr(
                IsScatterOrFlatterScatter<T_CreationPolicy>::value && IsXMallocSIMD<T_DistributionPolicy>::value)
                return T_AlignmentPolicy::applyPadding(0U) % 4U == 0U && T_AlignmentPolicy::applyPadding(1U) % 4U == 0U
                       && T_AlignmentPolicy::applyPadding(2U) % 4U == 0U
                       && T_AlignmentPolicy::applyPadding(3U) % 4U == 0U;
            else
                return true;
        }
    } // namespace detail

    // --- end PR #9 block ---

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

    class PolicyConstraints : PolicyCheck2<T_CreationPolicy, T_DistributionPolicy>
    {
        // --- PR #9 constraint: keep this block separate from the policy checks above (PR #7 edits them). ---
        static_assert(
            detail::xmallocSIMDChunkBaseIsAligned<T_CreationPolicy, T_DistributionPolicy, T_AlignmentPolicy>(),
            "XMallocSIMD writes a 4-byte participant counter at the chunk base, but the selected alignment policy "
            "does not guarantee 4-byte padding granularity; the chunk base would not be 4-byte aligned and that "
            "device store is undefined behaviour. Use an alignment policy that pads to at least 4 bytes "
            "(AlignmentPolicies::Shrink does when its effective dataAlignment is at least 4).");
        // --- end PR #9 constraint ---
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

} // namespace mallocMC

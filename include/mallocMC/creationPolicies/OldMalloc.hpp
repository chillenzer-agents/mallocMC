/*
  mallocMC: Memory Allocator for Many Core Architectures.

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

#include "OldMalloc.hpp"

#include <alpaka/core/Common.hpp>

#include <cstdint>

#ifndef NDEBUG
#    include <cstdio>
#endif

namespace mallocMC
{
    namespace CreationPolicies
    {
        /**
         * @brief classic malloc/free behaviour known from CUDA
         *
         * This CreationPolicy implements the classic device-side malloc and
         * free system calls that is offered by CUDA-capable accelerator of
         * compute capability 2.0 and higher
         */
        class OldMalloc
        {
            using uint32 = std::uint32_t;

        public:
            template<typename T_AlignmentPolicy>
            using AlignmentAwarePolicy = OldMalloc;

            static constexpr auto providesAvailableSlots = false;

            template<typename AlpakaAcc>
            ALPAKA_FN_ACC auto create([[maybe_unused]] AlpakaAcc const& acc, uint32 bytes) const -> void*
            {
                return ::malloc(static_cast<size_t>(bytes));
            }

            template<typename AlpakaAcc>
            ALPAKA_FN_ACC void destroy(AlpakaAcc const& /*acc*/, void* mem) const
            {
                ::free(mem);
            }

            ALPAKA_FN_ACC auto isOOM(void* p, size_t s) const -> bool
            {
                return s != 0 && (p == nullptr);
            }

            /**
             * @brief OldMalloc does not use an externally provided memory pool.
             *
             * Allocations are served by the device runtime's `::malloc`/`::free`, so the buffer that a
             * ReservePoolPolicy such as `AlpakaBuf` allocates here is never touched. This is a deliberate no-op kept
             * for interface compatibility, not a missing implementation. Combining OldMalloc with a pool-allocating
             * ReservePoolPolicy therefore wastes that memory until the allocator is destroyed.
             */
            template<typename AlpakaAcc, typename AlpakaDevice, typename AlpakaQueue, typename T_DeviceAllocator>
            static void initHeap(
                [[maybe_unused]] AlpakaDevice& dev,
                [[maybe_unused]] AlpakaQueue& queue,
                [[maybe_unused]] T_DeviceAllocator* heap,
                [[maybe_unused]] void* pool,
                [[maybe_unused]] size_t memsize)
            {
#ifndef NDEBUG
                if(pool != nullptr && memsize != 0)
                {
                    std::fprintf(
                        stderr,
                        "mallocMC: CreationPolicies::OldMalloc ignores the %zu-byte pool supplied by the "
                        "ReservePoolPolicy; device allocations use the runtime heap via ::malloc.\n",
                        memsize);
                }
#endif
            }

            static auto classname() -> std::string
            {
                return "OldMalloc";
            }
        };

    } // namespace CreationPolicies
} // namespace mallocMC

/*
  mallocMC: Memory Allocator for Many Core Architectures.

  Copyright 2024 Helmholtz-Zentrum Dresden - Rossendorf

  Author(s):  Julian Johannes Lenz, Rene Widera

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

#include "mallocMC/creationPolicies/FlatterScatter/AccessBlock.hpp"

#include "mallocMC/creationPolicies/FlatterScatter/BitField.hpp"
#include "mallocMC/creationPolicies/FlatterScatter/PageInterpretation.hpp"
#include "mallocMC/mallocMC_utils.hpp"
#include "mallocMC/span.hpp"
#include "mocks.hpp"

#include <alpaka/acc/AccCpuSerial.hpp>
#include <alpaka/core/Common.hpp>
#include <alpaka/dev/Traits.hpp>
#include <alpaka/dim/DimIntegralConst.hpp>
#include <alpaka/example/ExampleDefaultAcc.hpp>
#include <alpaka/kernel/Traits.hpp>
#include <alpaka/platform/PlatformCpu.hpp>
#include <alpaka/platform/Traits.hpp>
#include <alpaka/queue/Properties.hpp>
#include <alpaka/queue/Traits.hpp>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

using mallocMC::span;

template<typename T_HeapConfig, typename T_AlignmentPolicy>
struct TestableAccessBlock
    : mallocMC::CreationPolicies::FlatterScatterAlloc::AccessBlock<T_HeapConfig, T_AlignmentPolicy>
{
public:
    explicit TestableAccessBlock(auto const& acc)
        : mallocMC::CreationPolicies::FlatterScatterAlloc::AccessBlock<T_HeapConfig, T_AlignmentPolicy>(acc) {};
    using mallocMC::CreationPolicies::FlatterScatterAlloc::AccessBlock<T_HeapConfig, T_AlignmentPolicy>::blockSize;
    using mallocMC::CreationPolicies::FlatterScatterAlloc::AccessBlock<T_HeapConfig, T_AlignmentPolicy>::pageSize;
    using mallocMC::CreationPolicies::FlatterScatterAlloc::AccessBlock<T_HeapConfig, T_AlignmentPolicy>::wasteFactor;
    using mallocMC::CreationPolicies::FlatterScatterAlloc::AccessBlock<T_HeapConfig, T_AlignmentPolicy>::
        resetfreedpages;
    using mallocMC::CreationPolicies::FlatterScatterAlloc::AccessBlock<T_HeapConfig, T_AlignmentPolicy>::
        chunkSizeOfPage;
    using mallocMC::CreationPolicies::FlatterScatterAlloc::AccessBlock<T_HeapConfig, T_AlignmentPolicy>::
        fillingLevelOfPage;
};

using mallocMC::CreationPolicies::FlatterScatterAlloc::BitMaskStorageType;
using mallocMC::CreationPolicies::FlatterScatterAlloc::PageInterpretation;

constexpr uint32_t const pageTableEntrySize = 8U;
constexpr uint32_t const pageSize1 = 1024U;
constexpr uint32_t const pageSize2 = 4096U;

using AccessBlocks = std::tuple<
    TestableAccessBlock<HeapConfig<1U * (pageSize1 + pageTableEntrySize), pageSize1>, AlignmentPolicy>,
    TestableAccessBlock<HeapConfig<4U * (pageSize1 + pageTableEntrySize), pageSize1>, AlignmentPolicy>,
    TestableAccessBlock<HeapConfig<4U * (pageSize1 + pageTableEntrySize) + 100U, pageSize1>, AlignmentPolicy>,
    TestableAccessBlock<HeapConfig<3U * (pageSize2 + pageTableEntrySize) + 100U, pageSize2>, AlignmentPolicy>>;

template<typename T_HeapConfig, typename T_AlignmentPolicy>
auto fillWith(TestableAccessBlock<T_HeapConfig, T_AlignmentPolicy>& accessBlock, uint32_t const chunkSize)
    -> std::vector<void*>
{
    std::vector<void*> pointers(accessBlock.getAvailableSlots(accSerial, chunkSize));
    std::generate(
        std::begin(pointers),
        std::end(pointers),
        [&accessBlock, chunkSize]()
        {
            void* pointer = accessBlock.create(accSerial, chunkSize);
            REQUIRE(pointer != nullptr);
            return pointer;
        });
    return pointers;
}

template<uint32_t T_blockSize, uint32_t T_pageSize, uint32_t T_wasteFactor, uint32_t T_allowedToWasteNumBytes>
struct SelectivelyWastedHeapConfig : HeapConfig<T_blockSize, T_pageSize, T_wasteFactor>
{
    ALPAKA_FN_INLINE ALPAKA_FN_ACC constexpr static auto isInAllowedRange(
        auto const& /*acc*/,
        uint32_t const chunkSize,
        uint32_t const numBytes)
    {
        auto currentWasteFactor = (numBytes == T_allowedToWasteNumBytes) ? T_wasteFactor : 1U;
        return (chunkSize >= numBytes && chunkSize <= currentWasteFactor * numBytes);
    }
};

TEMPLATE_LIST_TEST_CASE("AccessBlock", "", AccessBlocks)
{
    using AccessBlock = TestType;
    constexpr auto const blockSize = AccessBlock::blockSize;
    constexpr auto const pageSize = AccessBlock::pageSize;

    AccessBlock accessBlock{accSerial};

    SECTION("knows its number of pages.")
    {
        // The overhead from the metadata is small enough that this just happens to round down to the correct values.
        // If you choose weird numbers, it might no longer.
        CHECK(accessBlock.numPages() == blockSize / pageSize);
    }

    SECTION("knows its available slots.")
    {
        uint32_t const chunkSize = GENERATE(1U, 2U, 32U, 57U, 1024U);
        // This is not exactly true. It is only true because the largest chunk size we chose above is exactly the size
        // of one page. In general, this number would be fractional for larger than page size chunks but I don't want
        // to bother right now:
        uint32_t slotsPerPage = chunkSize < pageSize ? PageInterpretation<pageSize>::numChunks(chunkSize) : 1U;

        uint32_t numOccupied = GENERATE(0U, 1U, 10U);
        uint32_t actualNumOccupied = numOccupied;
        for(uint32_t i = 0; i < numOccupied; ++i)
        {
            if(accessBlock.create(accSerial, chunkSize) == nullptr)
            {
                actualNumOccupied--;
            }
        }

        auto totalSlots = accessBlock.numPages() * slotsPerPage;
        if(totalSlots > actualNumOccupied)
        {
            CHECK(accessBlock.getAvailableSlots(accSerial, chunkSize) == totalSlots - actualNumOccupied);
        }
        else
        {
            CHECK(accessBlock.getAvailableSlots(accSerial, chunkSize) == 0U);
        }
    }

    constexpr uint32_t const chunkSize = 32U;

    SECTION("creates")
    {
        SECTION("no nullptr if memory is available.")
        {
            // This is not a particularly hard thing to do because any uninitialised pointer that could be returned is
            // most likely not exactly the nullptr. We just leave this in as it currently doesn't hurt anybody to keep
            // it.
            CHECK(accessBlock.create(accSerial, chunkSize) != nullptr);
        }

        SECTION("memory that can be written to and read from.")
        {
            uint32_t const arbitraryValue = 42;
            auto* ptr = static_cast<uint32_t*>(accessBlock.create(accSerial, chunkSize));
            REQUIRE(ptr != nullptr);
            *ptr = arbitraryValue;
            CHECK(*ptr == arbitraryValue);
        }

        SECTION("second memory somewhere else.")
        {
            CHECK(accessBlock.create(accSerial, chunkSize) != accessBlock.create(accSerial, chunkSize));
        }

        SECTION("memory of different chunk size in different pages.")
        {
            constexpr uint32_t const chunkSize2 = 512U;
            REQUIRE(chunkSize != chunkSize2);
            // To be precise, the second call will actually return a nullptr if there is only a single page (which is
            // one of the test cases at the time of writing). But that technically passes this test, too.

            CHECK(
                accessBlock.pageIndex(accessBlock.create(accSerial, chunkSize))
                != accessBlock.pageIndex(accessBlock.create(accSerial, chunkSize2)));
        }

        SECTION("nullptr if there's no page with fitting chunk size")
        {
            // This requests one chunk of a different chunk size for each page. As a new page is required each time,
            // all pages have a chunk size set at the end. And none of those is `chunkSize`.
            for(uint32_t index = 0; index < accessBlock.numPages(); ++index)
            {
                auto const differentChunkSize = chunkSize + 1U + index;
                REQUIRE(chunkSize != differentChunkSize);
                accessBlock.create(accSerial, differentChunkSize);
            }

            CHECK(accessBlock.create(accSerial, chunkSize) == nullptr);
        }

        SECTION("nullptr if all pages have full filling level.")
        {
            fillWith(accessBlock, chunkSize);
            CHECK(accessBlock.create(accSerial, chunkSize) == nullptr);
        }

        SECTION("last remaining chunk.")
        {
            auto pointers = fillWith(accessBlock, chunkSize);
            uint32_t const index = GENERATE(0U, 1U, 42U);
            void* pointer = pointers[std::min(index, static_cast<uint32_t>(pointers.size()) - 1)];
            accessBlock.destroy(accSerial, pointer);
            CHECK(accessBlock.create(accSerial, chunkSize) == pointer);
        }

        SECTION("memory larger than page size.")
        {
            if(accessBlock.numPages() >= 2U)
            {
                CHECK(accessBlock.isValid(accSerial, accessBlock.create(accSerial, 2U * pageSize)));
            }
        }

        SECTION("nullptr if chunkSize is larger than total available memory in pages.")
        {
            // larger than the available memory but in some cases smaller than the block size even after subtracting
            // the space for the page table:
            uint32_t const excessiveChunkSize = accessBlock.numPages() * pageSize + 1U;
            CHECK(accessBlock.create(accSerial, excessiveChunkSize) == nullptr);
        }

        SECTION("in the correct place for larger than page size.")
        {
            // we want to allocate 2 pages:
            if(accessBlock.numPages() > 1U)
            {
                auto pointers = fillWith(accessBlock, pageSize);
                std::sort(std::begin(pointers), std::end(pointers));

                // Now, we free two contiguous chunks such that there is one deterministic spot wherefrom our request
                // can be served.
                uint32_t index = GENERATE(0U, 1U, 5U);
                index = std::min(index, static_cast<uint32_t>(pointers.size()) - 2U);
                accessBlock.destroy(accSerial, pointers[index]);
                accessBlock.destroy(accSerial, pointers[index + 1]);

                // Must be exactly where we free'd the pages:
                CHECK(
                    accessBlock.pageIndex(accessBlock.create(accSerial, 2U * pageSize))
                    == static_cast<int32_t>(index));
            }
        }

        SECTION("a pointer and knows it's valid afterwards.")
        {
            void* pointer = accessBlock.create(accSerial, chunkSize);
            CHECK(accessBlock.isValid(accSerial, pointer));
        }

        SECTION("the last pointer in page and its allocation does not reach into the bit field.")
        {
            auto slots = accessBlock.getAvailableSlots(accSerial, chunkSize);
            // Find the last allocation on the first page:
            auto pointers = fillWith(accessBlock, chunkSize);
            std::sort(std::begin(pointers), std::end(pointers));
            auto lastOfPage0 = pointers[slots / accessBlock.numPages() - 1];

            // Free the first bit of the bit field by destroying the first allocation in the first page:
            accessBlock.destroy(accSerial, pointers[0]);
            REQUIRE(not accessBlock.isValid(accSerial, pointers[0]));

            // Write all ones to the last of the first page: If there is an overlap between the region of the last
            // chunk and the bit field, our recently free'd first chunk will have its bit set by this operation.
            char* begin = reinterpret_cast<char*>(lastOfPage0);
            auto* end = begin + chunkSize;
            std::fill(begin, end, 255U);

            // Now, we try to allocate one more chunk. It must be the one we free'd before.
            CHECK(accessBlock.create(accSerial, chunkSize) == pointers[0]);
            REQUIRE(accessBlock.isValid(accSerial, pointers[0]));
        }

        SECTION("and writes something very close to page size.")
        {
            // This is a regression test. The original version of the code started to use multi-page mode when numBytes
            // >= pageSize. That is too late because if we're not in multi-page mode, we need to leave some space for
            // the bit mask. Thus, the following test would corrupt the bit mask, if we were to allocate this in
            // chunked mode.

#if (!defined(NDEBUG) && !ALPAKA_LANG_CUDA && !ALPAKA_LANG_HIP)
            REQUIRE(sizeof(BitMaskStorageType<>) > 1U);
            auto localChunkSize = pageSize - 1U;
            auto slots = accessBlock.getAvailableSlots(accSerial, localChunkSize);
            auto pointer = accessBlock.create(accSerial, localChunkSize);
            REQUIRE(slots == accessBlock.getAvailableSlots(accSerial, localChunkSize) + 1);
            memset(pointer, 0, localChunkSize);
            CHECK_NOTHROW(accessBlock.destroy(accSerial, pointer));
#else
            SUCCEED("This bug actually never had any observable behaviour in NDEBUG mode because the corrupted bit "
                    "mask is never read again.");
#endif // NDEBUG
        }

        SECTION("with waste factor")
        {
            constexpr uint32_t const wastefactor = 3U;
            TestableAccessBlock<HeapConfig<blockSize, pageSize, wastefactor>, AlignmentPolicy> wastedAccessBlock{
                accSerial};
            auto pointers = fillWith(wastedAccessBlock, chunkSize);

            auto smallerChunkSize = chunkSize / (wastefactor - 1U);
            REQUIRE(smallerChunkSize < chunkSize);

            wastedAccessBlock.destroy(accSerial, pointers[0]);

            // Some consistency checks: Interpreting as an access block without waste factor, we'll surely have no
            // available memory for this chunk size.
            REQUIRE(
                reinterpret_cast<AccessBlock*>(&wastedAccessBlock)->getAvailableSlots(accSerial, smallerChunkSize)
                == 0U);
            REQUIRE(
                reinterpret_cast<AccessBlock*>(&wastedAccessBlock)->create(accSerial, smallerChunkSize) == nullptr);

            SECTION("knows its available slots.")
            {
                CHECK(wastedAccessBlock.getAvailableSlots(accSerial, smallerChunkSize) == 1U);
            }

            SECTION("creates a smaller chunk size.")
            {
                CHECK(wastedAccessBlock.create(accSerial, smallerChunkSize) == pointers[0]);
            }

            SECTION("fails to create too many smaller chunks.")
            {
                CHECK(wastedAccessBlock.create(accSerial, smallerChunkSize) == pointers[0]);
                CHECK(wastedAccessBlock.create(accSerial, smallerChunkSize) == nullptr);
            }

            SECTION("is not misled by mixing above and below multi-page threshold.")
            {
                auto const aboveMultiPageThreshold = pageSize - 2 * sizeof(BitMaskStorageType<>);
                auto const belowMultiPageThreshold = aboveMultiPageThreshold / (wastefactor - 1U);
                for(auto const pointer : pointers)
                {
                    // free one page we want to operate on
                    if(wastedAccessBlock.isValid(accSerial, pointer) and wastedAccessBlock.pageIndex(pointer) == 0U)
                    {
                        wastedAccessBlock.destroy(accSerial, pointer);
                    }
                }
                REQUIRE(wastedAccessBlock.getAvailableSlots(accSerial, belowMultiPageThreshold) == 2U);
                REQUIRE(wastedAccessBlock.getAvailableSlots(accSerial, aboveMultiPageThreshold) == 1U);

                // This allocates in multi-page mode.
                CHECK(wastedAccessBlock.pageIndex(wastedAccessBlock.create(accSerial, aboveMultiPageThreshold)) == 0U);
                // This tries to allocate in chunked mode but the waste factor would allow to create on the just
                // allocated page. This is, of course, forbidden.
                CHECK(wastedAccessBlock.create(accSerial, aboveMultiPageThreshold) == nullptr);
            }
        }

        SECTION("with waste function")
        {
            constexpr uint32_t const wastefactor = 3U;
            constexpr uint32_t const selectedNumBytes = mallocMC::ceilingDivision(chunkSize, wastefactor);
            TestableAccessBlock<
                SelectivelyWastedHeapConfig<blockSize, pageSize, wastefactor, selectedNumBytes>,
                AlignmentPolicy>
                wastedAccessBlock{accSerial};
            auto pointers = fillWith(wastedAccessBlock, chunkSize);

            auto notSelectedNumBytes = chunkSize / (wastefactor - 1U);

            // Okay, so we want a scenario where both selectedNumBytes and notSelectedNumBytes are within the range of
            // the waste factor but only for selectedNumBytes we'll actually get a waste-factor-like behaviour.
            REQUIRE(selectedNumBytes < chunkSize);
            REQUIRE(selectedNumBytes * wastefactor >= chunkSize);
            REQUIRE(selectedNumBytes < notSelectedNumBytes);
            REQUIRE(notSelectedNumBytes < chunkSize);

            wastedAccessBlock.destroy(accSerial, pointers[0]);

            // Some consistency checks: Interpreting as an access block without waste factor, we'll surely have no
            // available memory for these chunk sizes.
            REQUIRE(
                reinterpret_cast<AccessBlock*>(&wastedAccessBlock)->getAvailableSlots(accSerial, notSelectedNumBytes)
                == 0U);
            REQUIRE(
                reinterpret_cast<AccessBlock*>(&wastedAccessBlock)->getAvailableSlots(accSerial, selectedNumBytes)
                == 0U);
            REQUIRE(
                reinterpret_cast<AccessBlock*>(&wastedAccessBlock)->create(accSerial, selectedNumBytes) == nullptr);
            REQUIRE(
                reinterpret_cast<AccessBlock*>(&wastedAccessBlock)->create(accSerial, notSelectedNumBytes) == nullptr);

            SECTION("knows its available slots.")
            {
                CHECK(wastedAccessBlock.getAvailableSlots(accSerial, selectedNumBytes) == 1U);
                CHECK(wastedAccessBlock.getAvailableSlots(accSerial, notSelectedNumBytes) == 0U);
            }

            SECTION("creates a smaller chunk size.")
            {
                CHECK(wastedAccessBlock.create(accSerial, notSelectedNumBytes) == nullptr);
                CHECK(wastedAccessBlock.create(accSerial, selectedNumBytes) == pointers[0]);
            }

            SECTION("fails to create too many smaller chunks.")
            {
                CHECK(wastedAccessBlock.create(accSerial, notSelectedNumBytes) == nullptr);
                CHECK(wastedAccessBlock.create(accSerial, notSelectedNumBytes) == nullptr);
                CHECK(wastedAccessBlock.create(accSerial, selectedNumBytes) == pointers[0]);
                CHECK(wastedAccessBlock.create(accSerial, selectedNumBytes) == nullptr);
            }
        }
    }

    SECTION("destroys")
    {
        void* pointer = accessBlock.create(accSerial, chunkSize);
        REQUIRE(accessBlock.isValid(accSerial, pointer));

        SECTION("a pointer thereby invalidating it.")
        {
            accessBlock.destroy(accSerial, pointer);
            CHECK(not accessBlock.isValid(accSerial, pointer));
        }

        SECTION("the whole page if last pointer is destroyed.")
        {
            REQUIRE(chunkSize != pageSize);
            REQUIRE(accessBlock.getAvailableSlots(accSerial, pageSize) == accessBlock.numPages() - 1);
            accessBlock.destroy(accSerial, pointer);
            CHECK(accessBlock.getAvailableSlots(accSerial, pageSize) == accessBlock.numPages());
        }

        SECTION("not the whole page if there still exists a valid pointer.")
        {
            REQUIRE(chunkSize != pageSize);
            auto unOccupiedPages = accessBlock.numPages();
            void* newPointer{nullptr};
            // We can't be sure which page is used for any allocation, so we allocate again and again until we have hit
            // a page that already has an allocation:
            while(accessBlock.getAvailableSlots(accSerial, pageSize) != unOccupiedPages)
            {
                unOccupiedPages = accessBlock.getAvailableSlots(accSerial, pageSize);
                newPointer = accessBlock.create(accSerial, chunkSize);
            }
            accessBlock.destroy(accSerial, newPointer);
            CHECK(accessBlock.getAvailableSlots(accSerial, pageSize) == unOccupiedPages);
        }

        SECTION("one slot without touching the others.")
        {
            // this won't be touched:
            accessBlock.create(accSerial, chunkSize);
            auto originalSlots = accessBlock.getAvailableSlots(accSerial, chunkSize);
            accessBlock.destroy(accSerial, pointer);
            CHECK(accessBlock.getAvailableSlots(accSerial, chunkSize) == originalSlots + 1U);
        }

        SECTION("no invalid pointer but throws instead.")
        {
#if (!defined(NDEBUG) && !ALPAKA_LANG_CUDA && !ALPAKA_LANG_HIP)
            pointer = nullptr;
            CHECK_THROWS(
                accessBlock.destroy(accSerial, pointer),
                std::runtime_error{"Attempted to destroy an invalid pointer!"});
#endif // NDEBUG
        }

        SECTION("pointer for larger than page size")
        {
            if(accessBlock.numPages() > 1U)
            {
                accessBlock.destroy(accSerial, pointer);
                REQUIRE(accessBlock.getAvailableSlots(accSerial, pageSize) == accessBlock.numPages());

                pointer = accessBlock.create(accSerial, 2U * pageSize);
                REQUIRE(accessBlock.getAvailableSlots(accSerial, pageSize) == accessBlock.numPages() - 2);
                REQUIRE(accessBlock.isValid(accSerial, pointer));

                accessBlock.destroy(accSerial, pointer);

                SECTION("thereby invalidating it.")
                {
                    CHECK(not accessBlock.isValid(accSerial, pointer));
                }

                SECTION("thereby freeing up their pages.")
                {
                    CHECK(accessBlock.getAvailableSlots(accSerial, pageSize) == accessBlock.numPages());
                }
            }
        }

        SECTION("and doesn't reset the page.")
        {
            auto& unresettingAccessBlock = *reinterpret_cast<
                TestableAccessBlock<HeapConfig<blockSize, pageSize, 1U, /*resetfreedpages=*/false>, AlignmentPolicy>*>(
                &accessBlock);
            auto const differentChunkSize = GENERATE(17, 2048);
            REQUIRE(differentChunkSize != chunkSize);
            auto const slots = unresettingAccessBlock.getAvailableSlots(accSerial, differentChunkSize);

            unresettingAccessBlock.destroy(accSerial, pointer);
            CHECK(unresettingAccessBlock.getAvailableSlots(accSerial, differentChunkSize) == slots);
        }

        SECTION("and always resets the page for larger than page size.")
        {
            auto& unresettingAccessBlock = *reinterpret_cast<
                TestableAccessBlock<HeapConfig<blockSize, pageSize, 1U, /*resetfreedpages=*/false>, AlignmentPolicy>*>(
                &accessBlock);
            auto const differentChunkSize = GENERATE(17, 2048);
            auto const slots = unresettingAccessBlock.getAvailableSlots(accSerial, differentChunkSize);
            auto* largePointer = accessBlock.create(accSerial, pageSize);
            if(largePointer != nullptr)
            {
                REQUIRE(differentChunkSize != chunkSize);

                unresettingAccessBlock.destroy(accSerial, largePointer);
                CHECK(unresettingAccessBlock.getAvailableSlots(accSerial, differentChunkSize) == slots);
            }
        }
    }

    SECTION("creates no allocation for zero bytes and leaves the metadata untouched.")
    {
        // XMallocSIMD asks non-participating threads for zero bytes. That must be a no-op.
        auto const slots = accessBlock.getAvailableSlots(accSerial, chunkSize);
        CHECK(accessBlock.create(accSerial, 0U) == nullptr);
        CHECK(accessBlock.getAvailableSlots(accSerial, chunkSize) == slots);

        // It must not disturb an already used block either.
        void* const pointer = accessBlock.create(accSerial, chunkSize);
        REQUIRE(pointer != nullptr);
        auto const slotsAfterAllocation = accessBlock.getAvailableSlots(accSerial, chunkSize);
        CHECK(accessBlock.create(accSerial, 0U) == nullptr);
        CHECK(accessBlock.getAvailableSlots(accSerial, chunkSize) == slotsAfterAllocation);
        CHECK(accessBlock.isValid(accSerial, pointer));
    }

    SECTION("frees a coalesced chunk only when its last participant leaves.")
    {
        // This exercises the destroy protocol by manually writing the participant counter into the first four
        // bytes of the allocation, as XMallocSIMD would. The 32-byte participant requests are not XMalloc-realisable
        // for every fixture page size (32 < pageSize / 64 fails once pageSize is 1024), so this test does not claim
        // XMallocSIMD would coalesce these exact sizes. `totalSize < pageSize / 2` keeps the chunk in chunked mode.
        constexpr uint32_t const bytesPerParticipant = 32U;
        constexpr uint32_t const totalSize = 16U + 2U * bytesPerParticipant;
        constexpr uint32_t const numParticipants = 2U;
        REQUIRE(totalSize < pageSize / 2U);

        auto const initialSlots = accessBlock.getAvailableSlots(accSerial, totalSize);

        auto* const base = static_cast<char*>(accessBlock.create(accSerial, totalSize));
        REQUIRE(base != nullptr);
        REQUIRE(accessBlock.isValid(accSerial, base));
        *reinterpret_cast<uint32_t*>(base) = numParticipants;

        auto const slotsWhileAllocated = accessBlock.getAvailableSlots(accSerial, totalSize);

        auto* const firstSubPointer = base + 16U;
        auto* const lastSubPointer = firstSubPointer + bytesPerParticipant;

        SECTION("in allocation order.")
        {
            accessBlock.destroy(accSerial, firstSubPointer);
            // The chunk must still be allocated because one participant is left.
            CHECK(accessBlock.isValid(accSerial, base));
            CHECK(accessBlock.getAvailableSlots(accSerial, totalSize) == slotsWhileAllocated);

            accessBlock.destroy(accSerial, lastSubPointer);
            CHECK(not accessBlock.isValid(accSerial, base));
            CHECK(accessBlock.getAvailableSlots(accSerial, totalSize) == initialSlots);
            CHECK(accessBlock.create(accSerial, totalSize) == base);
        }

        SECTION("in reverse order.")
        {
            accessBlock.destroy(accSerial, lastSubPointer);
            CHECK(accessBlock.isValid(accSerial, base));
            CHECK(accessBlock.getAvailableSlots(accSerial, totalSize) == slotsWhileAllocated);

            accessBlock.destroy(accSerial, firstSubPointer);
            CHECK(not accessBlock.isValid(accSerial, base));
            CHECK(accessBlock.getAvailableSlots(accSerial, totalSize) == initialSlots);
            CHECK(accessBlock.create(accSerial, totalSize) == base);
        }
    }

    SECTION("frees coalesced sub-pointers of a single-page multi-page allocation.")
    {
        // A coalesced request may exceed the multi-page threshold while still fitting onto a single page. create()
        // then places the chunk at offset 0 of the page and records chunkSize == totalSize. XMallocSIMD keeps every
        // coalesced request strictly below one page, so this is the only multi-page case it can produce. The
        // participant sizes here are not XMalloc-realistic; this only exercises the code path.
        auto const totalSize = pageSize - 128U;
        auto const bytesPerParticipant = (totalSize - 16U) / 2U;
        REQUIRE(totalSize > pageSize / 2U);
        REQUIRE(totalSize < pageSize);
        REQUIRE(16U + 2U * bytesPerParticipant == totalSize);

        auto const initialSlots = accessBlock.getAvailableSlots(accSerial, totalSize);
        auto* const base = static_cast<char*>(accessBlock.create(accSerial, totalSize));
        REQUIRE(base != nullptr);
        REQUIRE(accessBlock.getAvailableSlots(accSerial, totalSize) == initialSlots - 1U);

        *reinterpret_cast<uint32_t*>(base) = 2U;
        auto* const firstSubPointer = base + 16U;
        auto* const secondSubPointer = firstSubPointer + bytesPerParticipant;

        // A non-last free must not release the page.
        accessBlock.destroy(accSerial, firstSubPointer);
        CHECK(accessBlock.getAvailableSlots(accSerial, totalSize) == initialSlots - 1U);

        accessBlock.destroy(accSerial, secondSubPointer);
        CHECK(accessBlock.getAvailableSlots(accSerial, totalSize) == initialSlots);
        CHECK(accessBlock.create(accSerial, totalSize) == base);
    }

    SECTION("rejects an interior page of a live multi-page allocation and keeps the metadata unchanged.")
    {
        // Regression for the multi-page free path. `destroy` used to accept *any* page-aligned pointer, so
        // `destroy(base + pageSize)` on a live two-page allocation released the still-used second page and the page
        // after it, underflowed the latter's filling level and leaked the first page. The fix marks continuation
        // pages in the page table and rejects pointers that do not belong to the allocation's first page.
        if(accessBlock.numPages() >= 2U)
        {
            constexpr uint32_t numPagesNeeded = 2U;
            constexpr uint32_t continuationPageFlag = 0x8000'0000U;

            auto const initialSlots = accessBlock.getAvailableSlots(accSerial, numPagesNeeded * pageSize);
            auto* const base = static_cast<char*>(accessBlock.create(accSerial, numPagesNeeded * pageSize));
            REQUIRE(base != nullptr);
            auto const firstPage = static_cast<uint32_t>(accessBlock.pageIndex(base));
            REQUIRE(firstPage + numPagesNeeded <= accessBlock.numPages());

            // Expected metadata after creation: the start page stores the plain allocation size, the continuation
            // page stores the same size with the continuation marker set, and both pages are locked at `pageSize`.
            std::vector<uint32_t> chunkSizesBefore(accessBlock.numPages());
            std::vector<uint32_t> fillingLevelsBefore(accessBlock.numPages());
            for(uint32_t i = 0U; i < accessBlock.numPages(); ++i)
            {
                chunkSizesBefore[i] = accessBlock.chunkSizeOfPage(i);
                fillingLevelsBefore[i] = accessBlock.fillingLevelOfPage(i);
            }
            CHECK(chunkSizesBefore[firstPage] == numPagesNeeded * pageSize);
            CHECK(chunkSizesBefore[firstPage + 1U] == (numPagesNeeded * pageSize | continuationPageFlag));
            CHECK(fillingLevelsBefore[firstPage] == pageSize);
            CHECK(fillingLevelsBefore[firstPage + 1U] == pageSize);

            // Only trigger the invalid free when the allocation is not flush against the end of the access block.
            // The old implementation releases a full page window starting at the interior page and would run out of
            // bounds otherwise. This keeps the regression reproducible (as a failed assertion) even on the old code.
            if(firstPage + numPagesNeeded < accessBlock.numPages())
            {
                // The invalid free of the page-aligned start of the second page must be ignored.
                accessBlock.destroy(accSerial, base + pageSize);

                CHECK(accessBlock.isValid(accSerial, base));
                for(uint32_t i = 0U; i < accessBlock.numPages(); ++i)
                {
                    CHECK(accessBlock.chunkSizeOfPage(i) == chunkSizesBefore[i]);
                    CHECK(accessBlock.fillingLevelOfPage(i) == fillingLevelsBefore[i]);
                }
            }

            // The allocation is still fully usable and the legitimate free of its first page restores the block.
            CHECK(accessBlock.getAvailableSlots(accSerial, numPagesNeeded * pageSize) == initialSlots - 1U);
            accessBlock.destroy(accSerial, base);
            CHECK(not accessBlock.isValid(accSerial, base));
            CHECK(accessBlock.getAvailableSlots(accSerial, numPagesNeeded * pageSize) == initialSlots);
        }
    }

    SECTION("clears the continuation marker when releasing a multi-page allocation without resetting pages.")
    {
        // `resetfreedpages == false` only keeps the bit field of a released *chunked* page. Multi-page pages are
        // always cleaned up when released (see destroyOverMultiplePages), so a continuation marker must never
        // survive its allocation. Otherwise a page reused later could be mistaken for the continuation of a
        // different allocation (leaking it or, worse, freeing the wrong span). This is A1's own invariant and is
        // independent of the stale-free hardening that is deliberately not provided.
        if(accessBlock.numPages() >= 2U)
        {
            constexpr uint32_t numPagesNeeded = 2U;
            constexpr uint32_t continuationPageFlag = 0x8000'0000U;
            using UnresettingAccessBlock
                = TestableAccessBlock<HeapConfig<blockSize, pageSize, 1U, /*resetfreedpages=*/false>, AlignmentPolicy>;
            static_assert(not UnresettingAccessBlock::resetfreedpages);
            auto& unresettingAccessBlock = *reinterpret_cast<UnresettingAccessBlock*>(&accessBlock);

            auto* const base = static_cast<char*>(unresettingAccessBlock.create(accSerial, numPagesNeeded * pageSize));
            REQUIRE(base != nullptr);
            auto const firstPage = static_cast<uint32_t>(unresettingAccessBlock.pageIndex(base));
            REQUIRE(firstPage + numPagesNeeded <= unresettingAccessBlock.numPages());
            REQUIRE(
                unresettingAccessBlock.chunkSizeOfPage(firstPage + 1U)
                == (numPagesNeeded * pageSize | continuationPageFlag));

            unresettingAccessBlock.destroy(accSerial, base);

            // Expected: every page of the allocation, including the flagged continuation page, is fully released.
            for(uint32_t i = firstPage; i < firstPage + numPagesNeeded; ++i)
            {
                CHECK(unresettingAccessBlock.chunkSizeOfPage(i) == 0U);
                CHECK(unresettingAccessBlock.fillingLevelOfPage(i) == 0U);
            }

            // A fresh allocation may reuse those pages and installs its own marker; no stale marker interferes.
            auto* const reused
                = static_cast<char*>(unresettingAccessBlock.create(accSerial, numPagesNeeded * pageSize));
            REQUIRE(reused != nullptr);
            auto const reusedFirstPage = static_cast<uint32_t>(unresettingAccessBlock.pageIndex(reused));
            REQUIRE(reusedFirstPage + numPagesNeeded <= unresettingAccessBlock.numPages());
            CHECK(unresettingAccessBlock.chunkSizeOfPage(reusedFirstPage) == numPagesNeeded * pageSize);
            CHECK(
                unresettingAccessBlock.chunkSizeOfPage(reusedFirstPage + 1U)
                == (numPagesNeeded * pageSize | continuationPageFlag));

            unresettingAccessBlock.destroy(accSerial, reused);
        }
    }
}

TEST_CASE("AccessBlock (Regression)")
{
    SECTION("Mutable lambda")
    {
        // We had reason to believe that the read-in chunk size in `thisPageIsSuitable` might not have been propagated
        // up to `createChunk` correctly. This would have led to the page being interpreted as having the wrong chunk
        // size in cases with a waste factor. The following scenario excludes this:
        //
        // Assume that we have one page with a chunk size such that it contains exactly one bit mask full of chunks and
        // fill this with allocations. We write ones to every bit in those allocations, so every single bit on this
        // page is set to one (because the mask is also completely filled).
        //
        // Now, we deallocate the pointer to the very first chunk. This unsets exactly one bit, namely the first of the
        // bit mask. Next, we request one allocation with a slightly smaller chunk size such that we would need one
        // more bit from a second bit mask and fill this allocation with zeros.
        //
        // The CORRECT behaviour is as follows:
        // - For the smaller allocation, the page still gets interpreted with the larger chunk size such that it
        // correctly interprets itself to have only a single bit mask.
        // - Looking for a free chunk, it therefore finds the first bit to be unset and (re-)allocates the first chunk
        // for the slightly smaller chunk size.
        // - There is no overlap of allocations and all writes are independent. We expect all allocations of the larger
        // chunk size to contain only set bits and the allocation with the smaller chunk size to only contain unset
        // bits.
        // - The pointer for the smaller-size allocation points to the same location as the freed pointer.
        //
        // The suspected WRONG behaviour could have been as follows:
        // - For the smaller allocation, the page gets wrongly interpreted with the SMALLER chunk size such that it
        // wrongly assumes itself to host two bit masks.
        // - Looking for a free chunk, the "first bit mask"" is completely set because it is actually the data region
        // of the last chunk and we have set all bits in there. But what is considered as the "second bit mask" (but is
        // actually the first and only one) has a free bit in the first position (which is the only allowed bit in that
        // mask). Hence, the allocation takes place near the end of the page in the last chunk.
        // - This allocation overlaps with a previous allocation and the original data get corrupted when we write our
        // zeros.
        //
        // The wrong behaviour was not actually observed but excluded during debugging via this test.

        using namespace mallocMC::CreationPolicies::FlatterScatterAlloc;

        // For this to fail we would need a waste factor:
        constexpr uint32_t wastefactor = 2U;

        // Fits exactly onto one bit mask:
        constexpr uint32_t numChunksOneMask = BitMaskSize;
        // Needs a second bit mask:
        constexpr uint32_t numChunksTwoMasks = BitMaskSize + 1;

        // It was a bit of fiddling around to get these to do exactly what we want.
        constexpr uint32_t chunkSizeTwoMasks = 2 * numChunksOneMask;
        constexpr uint32_t chunkSizeOneMask = chunkSizeTwoMasks + (sizeof(BitMask) - 1);

        // This data Size is suited to fit both numbers of chunks:
        constexpr uint32_t dataSize = numChunksOneMask * chunkSizeOneMask * AlignmentPolicy::Properties::dataAlignment;

        // Don't forget to add some room for the bit mask:
        constexpr uint32_t pageSize = dataSize + sizeof(BitMask);

        // And the page table, also don't forget the page table.
        using AccessBlock
            = TestableAccessBlock<HeapConfig<(pageSize + pageTableEntrySize), pageSize, wastefactor>, AlignmentPolicy>;

        AccessBlock accessBlock{accSerial};

        REQUIRE(accessBlock.getAvailableSlots(accSerial, chunkSizeOneMask) == numChunksOneMask);
        REQUIRE(accessBlock.getAvailableSlots(accSerial, chunkSizeTwoMasks) == numChunksTwoMasks);

        auto pointers = fillWith(accessBlock, chunkSizeOneMask);

        // Fill all memory with ones.
        for(void* pointer : pointers)
        {
            auto mem = span(static_cast<unsigned char*>(pointer), chunkSizeOneMask);
            for(auto& byte : mem)
            {
                byte = std::numeric_limits<unsigned char>::max();
            }
        }

        // Free up the pointer to the first chunk.
        std::ranges::sort(pointers);
        auto freedPointer = pointers[0];
        accessBlock.destroy(accSerial, freedPointer);

        void* pointerTwoMasks = accessBlock.create(accSerial, chunkSizeTwoMasks);
        for(auto& c : span(static_cast<unsigned char*>(pointerTwoMasks), chunkSizeTwoMasks))
        {
            c = 0U;
        }

        // Check for corrupted memory. We might have written zeros here:
        for(void* pointer : pointers)
        {
            if(pointer != freedPointer)
            {
                auto mem = span(static_cast<unsigned char*>(pointer), chunkSizeOneMask);
                CHECK(std::all_of(
                    mem.begin(),
                    mem.end(),
                    [](auto const val)
                    { return val == std::numeric_limits<std::remove_cv_t<decltype(val)>>::max(); }));
            }
        }

        auto mem = span(static_cast<unsigned char*>(pointerTwoMasks), chunkSizeTwoMasks);
        CHECK(std::all_of(mem.begin(), mem.end(), [](auto const val) { return val == 0U; }));

        // Now, we want to be really explicit:
        CHECK(pointerTwoMasks == freedPointer);

        // This is a general check but should pass even in case of failure of the previous because only the filling
        // level is considered here:
        CHECK(accessBlock.getAvailableSlots(accSerial, AlignmentPolicy::Properties::dataAlignment) == 0U);
        CHECK(accessBlock.getAvailableSlots(accSerial, chunkSizeOneMask) == 0U);
        CHECK(accessBlock.getAvailableSlots(accSerial, chunkSizeTwoMasks) == 0U);
    }
}

// Deliberate Scatter<->XMallocSIMD page-size mismatch.  This is a fixture, not
// one of the 108 grid cells: every grid cell uses Scatter's default 4096-byte
// page size and therefore never exercises the constraint.  A relaxed
// mallocMC_constraints.hpp makes this fixture compile, which verify.py reports
// as an unexpected pass.
#include <alpaka/alpaka.hpp>

#include <mallocMC/alignmentPolicies/Shrink.hpp>
#include <mallocMC/allocator.hpp>
#include <mallocMC/creationPolicies/Scatter.hpp>
#include <mallocMC/distributionPolicies/XMallocSIMD.hpp>
#include <mallocMC/oOMPolicies/ReturnNull.hpp>
#include <mallocMC/reservePoolPolicies/AlpakaBuf.hpp>

#include <cstdint>

namespace
{
    using Dim = alpaka::DimInt<1>;
    using Idx = std::uint32_t;
    using Acc = alpaka::AccCpuSerial<Dim, Idx>;

    struct MismatchScatterConfig
    {
        static constexpr std::uint32_t pagesize = 8192U;
        static constexpr std::uint32_t accessblocksize = 1024U * 1024U;
        static constexpr std::uint32_t regionsize = 16U;
        static constexpr std::uint32_t wastefactor = 2U;
        static constexpr bool resetfreedpages = false;
    };

    using Allocator = mallocMC::Allocator<
        alpaka::AccToTag<Acc>,
        mallocMC::CreationPolicies::Scatter<MismatchScatterConfig>,
        mallocMC::DistributionPolicies::XMallocSIMD<>,
        mallocMC::OOMPolicies::ReturnNull,
        mallocMC::ReservePoolPolicies::AlpakaBuf<Acc>,
        mallocMC::AlignmentPolicies::Shrink<>>;

    // Force the Allocator (and therefore its PolicyConstraints base) to be
    // instantiated; a bare alias would not trigger the static_assert.
    void instantiate(Acc const& acc, alpaka::Dev<Acc> const& dev, alpaka::Queue<Acc, alpaka::Blocking>& queue)
    {
        Allocator allocator{dev, queue, std::size_t{256} * 1024 * 1024};
        auto handle = allocator.getAllocatorHandle();
        auto* pointer = handle.malloc<Acc>(acc, std::size_t{1});
        handle.free<Acc>(acc, pointer);
    }
} // namespace

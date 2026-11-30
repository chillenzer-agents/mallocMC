// Deliberately misspelled policy token, used by verify.py's self-check.
// The cuda-set-limits-absent matcher must NOT accept this diagnostic, even
// though the source path contains "cuda-set-limits".
#include <alpaka/alpaka.hpp>

#include <mallocMC/alignmentPolicies/Shrink.hpp>
#include <mallocMC/allocator.hpp>
#include <mallocMC/creationPolicies/FlatterScatter.hpp>
#include <mallocMC/distributionPolicies/Noop.hpp>
#include <mallocMC/oOMPolicies/ReturnNull.hpp>
#include <mallocMC/reservePoolPolicies/AlpakaBuf.hpp>

#include <cstdint>

namespace
{
    using Dim = alpaka::DimInt<1>;
    using Idx = std::uint32_t;
    using Acc = alpaka::AccCpuSerial<Dim, Idx>;

    using Allocator = mallocMC::Allocator<
        alpaka::AccToTag<Acc>,
        mallocMC::CreationPolicies::FlatterScatter<>,
        mallocMC::DistributionPolicies::Noop,
        mallocMC::OOMPolicies::ReturnNull,
        mallocMC::ReservePoolPolicies::CudaSetLimitz, // typo on purpose
        mallocMC::AlignmentPolicies::Shrink<>>;
} // namespace

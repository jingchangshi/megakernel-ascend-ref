#pragma once
#include <cstdint>
#include "atrt/atrt.h"

namespace mk::operators {

struct GroupedMatmulOpArgs {
    uint64_t M, N, K;
    uint64_t TN;
    // numGroups is used only by the tiling function, not read by the kernel.
    // Placed after TN to match kernel's args layout: args_ptr[0]=M, [1]=N, [2]=K, [3]=TN.
    uint64_t numGroups;
};

} // namespace mk::operators

MK_DECLARE_OP(tiled_grouped_matmul_up_gate, 1);
MK_DECLARE_OP(tiled_grouped_matmul_down, 1);

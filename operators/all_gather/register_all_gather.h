#pragma once
#include "atrt/atrt.h"
#include "tiling/allgather_tiling.h"

namespace mk::operators {

struct AllGatherOpArgs {
    AllGatherTilingData tilingData;
};

} // namespace mk::operators

MK_DECLARE_OP(all_gather, 1);

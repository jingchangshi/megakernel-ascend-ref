#pragma once
#include <cstdint>
#include "atrt/atrt.h"

namespace mk::operators {

struct MatmulOpArgs {
    uint64_t M, N, K; // the shape of io tensor
    uint64_t TM, TN; // the shape of o tile
};

void registerMatmulOp();

} // namespace mk::operators

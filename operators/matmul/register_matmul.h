#pragma once
#include <cstdint>
#include "atrt/atrt.h"

namespace mk::operators {

struct MatmulOpArgs: mk::TileOpArgsBase {
    void *A, *B, *C;
    uint64_t M, N, K;
    uint64_t TM, TN;
};

void register_matmul_op();

} // namespace mk::operators

#pragma once
#include <cstdint>
#include "atrt/atrt.h"

namespace mk::operators {

struct MatmulOpArgs {
    uint64_t M, N, K; // the shape of io tensor
    uint64_t TM, TN; // the shape of o tile
};

mk::SchemaBuilder defineMatmulSchema();
std::vector<mk::TileSize> MatmulTilingFunc(const OpTilingContext &ctx, MatmulOpArgs &tilingData);

} // namespace mk::operators

MK_DECLARE_OP(Matmul, 1);
#pragma once
#include "register_matmul.h"

namespace mk::operators {

mk::SchemaBuilder defineBenchMatmulSchema();
std::vector<mk::TileSize> BenchMatmulTilingFunc(const OpTilingContext &ctx, MatmulOpArgs &tilingData);

mk::SchemaBuilder defineBenchMatmulFullSchema();
std::vector<mk::TileSize> BenchMatmulFullTilingFunc(const OpTilingContext &ctx, MatmulOpArgs &tilingData);

} // namespace mk::operators

MK_DECLARE_OP(BenchMatmul, 1);
MK_DECLARE_OP(BenchMatmulFull, 1);

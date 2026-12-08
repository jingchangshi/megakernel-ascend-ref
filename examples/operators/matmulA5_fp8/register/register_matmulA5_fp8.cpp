#include "register_matmulA5_fp8.h"

#include <algorithm>

extern "C" {__attribute__((weak)) void *__dso_handle = nullptr;}

namespace mk::operators {

static mk::SchemaBuilder defineMatmulSchema() {
    using namespace mk;
    auto op = schemaBuilder("MatmulA5_fp8").inputs("A", "B", "scaleA", "scaleB").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 0) * dim("B", 3)}).dtype(DType::F32);
    op.coarse();
    op.inlineSync();
    return op;
}

static std::vector<mk::TileSize> MatmulTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[0] * ctx.inputs[1].shape[3];
    tilingData.K = ctx.inputs[1].shape[1] * ctx.inputs[1].shape[2];
    tilingData.batchCount = 1;

    int64_t TM = static_cast<int64_t>(std::min<uint64_t>(16, tilingData.M));
    int64_t TN = 64; // N tile width matching L1TileShape<16, 64, 2048>
    tilingData.TM = static_cast<uint64_t>(TM);
    tilingData.TN = static_cast<uint64_t>(TN);

    int64_t coreLoops =
        static_cast<int64_t>(((tilingData.M + 15) / 16) * ((tilingData.N + 63) / 64));
    int64_t tileCount = ctx.attrs.get<int64_t>("tile_count", 0);
    int64_t dispatched = (tileCount > 0) ? std::min(coreLoops, tileCount) : coreLoops;
    return {mk::repeatedTile(
        "C",
        std::vector<int64_t>{static_cast<int64_t>(tilingData.M), static_cast<int64_t>(tilingData.N)},
        dispatched)};
}

} // namespace mk::operators

MK_DEFINE_OP(matmulA5_fp8,
    mk::operators::MatmulOpArgs,
    mk::operators::defineMatmulSchema,
    mk::operators::MatmulTilingFunc,
    {
        "tiled_matmulA5_fp8",
        "matmulA5_fp8",
        "./operators/matmulA5_fp8/kernel/matmulA5_fp8.cpp",
        MK_KernelType::CUBE,
    }
);

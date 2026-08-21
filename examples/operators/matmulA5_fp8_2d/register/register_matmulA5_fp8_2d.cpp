#include "register_matmulA5_fp8_2d.h"

#include <algorithm>

extern "C" {__attribute__((weak)) void *__dso_handle = nullptr;}

namespace mk::operators {

static mk::SchemaBuilder defineMatmulFP8TransBSchema() {
    using namespace mk;
    auto op = schemaBuilder("Ascend950_fp8_mx_matmul").inputs("A", "B", "scaleA", "scaleB").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 0)}).dtype(DType::BF16);
    op.coarse();
    // todo, due to reshape
    // op.outputTile("C")
    //     .tileDims("m", "n")
    //     .reads("A", {axismap::dim("m"), axismap::all()})
    //     .reads("B", {axismap::dim("n"), axismap::all()});
    return op;
}

static std::vector<mk::TileSize> MatmulFP8TransBTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[0];
    tilingData.K = ctx.inputs[1].shape[1];

    // Cap tile sizes to dimension sizes (single-tile case for the default
    // 256×256 example), matching the L1TileShape 256×256 used by the kernel.
    tilingData.TM = std::min<uint64_t>(256, tilingData.M);
    tilingData.TN = std::min<uint64_t>(256, tilingData.N);

    std::vector<int64_t> sizes = {static_cast<int64_t>(tilingData.TM), static_cast<int64_t>(tilingData.TN)};
    return {{"C", sizes}};
}

} // namespace mk::operators

MK_DEFINE_OP(matmulA5_fp8_transB,
    mk::operators::MatmulOpArgs,
    mk::operators::defineMatmulFP8TransBSchema,
    mk::operators::MatmulFP8TransBTilingFunc,
    {
        "tiled_matmulA5_fp8_transB_matmul",
        "matmulA5_fp8_2d",
        "./operators/matmulA5_fp8_2d/kernel/matmulA5_fp8_2d.cpp",
        MK_KernelType::CUBE,
    }
);

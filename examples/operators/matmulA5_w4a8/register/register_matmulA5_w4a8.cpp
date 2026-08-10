#include "register_matmulA5_w4a8.h"

#include <algorithm>

extern "C" {__attribute__((weak)) void *__dso_handle = nullptr;}

namespace mk::operators {

static mk::SchemaBuilder defineMatmulSchema() {
    using namespace mk;
    auto op = schemaBuilder("MatmulA5_w4a8").inputs("A", "B", "scaleA", "scaleB").outputs("C");
    // 2D output [M, N] BF16
    // A=[M,K] FP8, B=[N/16,K/32,16,32] 4D NZ or [N,K/2] 2D packed, C=[M,N] BF16
    // For 2D B=[N,K/2]: N = dim("B",0).
    // For 4D NZ B=[N/16,K/32,16,32]: N = dim("B",0) * dim("B",2).
    op.output("C").dtype(DType::BF16).shape({dim("A", 0), dim("B", 1) * dim("B", 2)});
    op.outputTile("C")
        .tileDims("m", "n")
        .reads("A", {axismap::dim("m"), axismap::all()})
        .reads("B", {axismap::dim("n"), axismap::all(), axismap::all(), axismap::all()});
    return op;
}

static std::vector<mk::TileSize> MatmulTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    // M from activation A=[M,K]
    tilingData.M = ctx.inputs[0].shape[0];
    // N, K from weight B: 4D NZ [N/16,K/32,16,32] or 2D packed [N,K/2]
    if (ctx.inputs[1].shape.size() == 4) {
        tilingData.N = ctx.inputs[1].shape[0] * ctx.inputs[1].shape[2];
        tilingData.K = ctx.inputs[1].shape[1] * ctx.inputs[1].shape[3];
        //mk_err("ctx.inputs[1] shape[%d %d %d %d]\n", ctx.inputs[1].shape[0],ctx.inputs[1].shape[1],ctx.inputs[1].shape[2],ctx.inputs[1].shape[3]);
        //mk_err("tilingData.N:%d tilingData.K:%d\n",tilingData.N, tilingData.K);
    } else {
        tilingData.N = ctx.inputs[1].shape[0];
        tilingData.K = ctx.inputs[0].shape[1];
    }
    tilingData.batchCount = 1;

    std::vector<int64_t> sizes = {static_cast<int64_t>(128),
                                  static_cast<int64_t>(128)};
    return {{"C", sizes}};
}

} // namespace mk::operators

MK_DEFINE_OP(matmulA5_w4a8,
    mk::operators::MatmulOpArgs,
    mk::operators::defineMatmulSchema,
    mk::operators::MatmulTilingFunc,
    {
        "tiled_matmulA5_w4a8",
        "matmulA5_w4a8",
        "./operators/matmulA5_w4a8/kernel/matmulA5_w4a8.cpp",
        MK_KernelType::MIX,
    }
);

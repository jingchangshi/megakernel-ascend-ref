#include "register_matmulA5_fp8.h"

#include <algorithm>

extern "C" {__attribute__((weak)) void *__dso_handle = nullptr;}

namespace mk::operators {

static mk::SchemaBuilder defineMatmulSchema() {
    using namespace mk;
    auto op = schemaBuilder("MatmulA5_fp8").inputs("A", "B", "scaleA", "scaleB").outputs("C");
    op.output("C")
    .dtype(DType::BF16)
    .like(op.input("A")).shape({dim("A", 0), dim("A", 1), dim("B", 1)});
    // op.coarse();
    op.outputTile("C")
        .tileDims("b", "m", "n")
        .reads("A", {axismap::dim("b"), axismap::dim("m"), axismap::all()})
        .reads("B", {axismap::dim("b"), axismap::dim("n"), axismap::all()});
    return op;
}

static std::vector<mk::TileSize> MatmulTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[1];
    tilingData.N = ctx.inputs[1].shape[1];
    tilingData.K = ctx.inputs[1].shape[2];
    tilingData.batchCount = ctx.inputs[0].shape[0];

    // DefaultTilingStrategy(tilingData.M,tilingData.N,tilingData.K, 256, 256, 128, tilingData.TM,tilingData.TN);
    std::vector<int64_t> sizes = {static_cast<int64_t>(tilingData.batchCount),
                                  static_cast<int64_t>(tilingData.M), 
                                  static_cast<int64_t>(tilingData.N)};

    std::cout<<"mnk!!!!!! is:"<<tilingData.M<<tilingData.N<<tilingData.K<<tilingData.batchCount<<std::endl;
    return {{"C", sizes}};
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

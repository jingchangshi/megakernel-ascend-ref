#include "register_matmul_mxfp8.h"

namespace mk::operators {
/**
 * A: format:ND, shape:(m, k)
 * B: format:NZ, shape:(n / 32, k / 16, 16, 32)
 * dequantScaleA: format:ND, shape:(m, k / 32)
 * dequantScaleB: format:ND, shape:(n, k / 32)
**/
mk::SchemaBuilder defineMatmulMxfp8Schema() {
    using namespace mk;
    auto op = schemaBuilder("matmul_mxfp8").inputs("A", "B", "dequantScaleA", "dequantScaleB").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 0) * dim("B", 3)}).dtype(DType::F32);
    op.coarse();
    return op;
}

std::vector<mk::TileSize> MatmulMxfp8TilingFunc(
    const OpTilingContext &ctx,
    MatmulQuantOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[0] * ctx.inputs[1].shape[3];
    tilingData.K = ctx.inputs[1].shape[1] * ctx.inputs[1].shape[2];
    tilingData.TM = tilingData.M;
    tilingData.TN = 128;
    std::vector<int64_t> sizes = {static_cast<int64_t>(tilingData.TM), static_cast<int64_t>(tilingData.TN)};
    return {{"C", sizes}};
}
} // namespace mk::operators

MK_DEFINE_OP(matmul_mxfp8,
    mk::operators::MatmulQuantOpArgs,
    mk::operators::defineMatmulMxfp8Schema,
    mk::operators::MatmulMxfp8TilingFunc,
    {
        "matmul_mxfp8",
        "matmul_mxfp8",
        "./operators/matmul_quant/kernel/matmul_mxfp8.cpp",
        mk::TileOpTypeCube,
    }
);
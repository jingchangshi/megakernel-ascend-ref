#include "register_matmul.h"

#include "atrt/atrt.h"

extern "C" {__attribute__((weak)) void *__dso_handle = nullptr;}

namespace mk::operators {

mk::SchemaBuilder defineMatmulSchema() {
    using namespace mk;
    auto op = schemaBuilder("Matmul").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 1)});
    // op.coarse();
    op.outputTile("C")
        .tileDims("m", "n")
        .reads("A", {axismap::dim("m"), axismap::all()})
        .reads("B", {axismap::all(), axismap::dim("n")});
    return op;
}

std::vector<mk::TileSize> MatmulTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[1];
    tilingData.K = ctx.inputs[1].shape[0];
    tilingData.TM = 32;
    tilingData.TN = 32;
    std::vector<int64_t> sizes = {tilingData.TM, tilingData.TN};

    return {{"C", sizes}};
}

} // namespace mk::operators

#ifndef ENABLE_MK_DEFINE_OP
MK_DEFINE_OP(Matmul,
    mk::operators::MatmulOpArgs,
    mk::operators::defineMatmulSchema,
    mk::operators::MatmulTilingFunc,
    {
        "tiled_matmul",
        "matmul",
        "./operators/matmul/kernel/matmul.cpp",
        mk::TileOpTypeCube,
    }
);
#endif
#include "register_matmul_transpose.h"

#include "blade.h"

namespace mk::operators {

mk::SchemaBuilder defineMatmulTransposeSchema() {
    using namespace mk;
    auto op = schemaBuilder("tiled_matmul_transpose").inputs("A", "B").outputs("Y");
    op.output("Y")
         .like(op.input("A"))
         .shape({dim("A", 0), dim("A", 1), dim("B", 2)});
    // Use coarse() for up_gate: init_routing output is 2D flat, so exact tile
    // dependency tracking via axismap is not applicable. Framework falls back to
    // conservative dependencies (consumer op depends on all producer tiles).
    op.outputTile("Y")
        .tileDims("e", "m", "h")
        .reads("A", {axismap::all(), axismap::all(), axismap::all()})
        .reads("B", {axismap::all(), axismap::all(), axismap::all()});
    return op;
}

std::vector<mk::TileSize> MatmulTransposeTilingFunc(
    const OpTilingContext &ctx,
    MatmulTransposeOpArgs &opArgs) {
    // X (inputs[0]) can be  3D [M, B, K] .

        // 2D X: [totalRows, K] ¡ª M is total rows, K from W
    opArgs.M = ctx.inputs[0].shape[0];
    opArgs.K = static_cast<uint64_t>(ctx.inputs[0].shape[2]);
    opArgs.N = static_cast<uint64_t>(ctx.inputs[1].shape[2]);
    opArgs.numBatchs = static_cast<uint64_t>(ctx.inputs[1].shape[0]);

    auto outputShape = ctx.outputs[0].shape;
    return {mk::TileSize{"Y", std::vector<int64_t>{static_cast<int64_t>(opArgs.M), 
                                                   static_cast<int64_t>(opArgs.numBatchs), 
                                                   static_cast<int64_t>(opArgs.N)}}};
}

MK_DEFINE_OP(tiled_matmul_transpose,
    mk::operators::MatmulTransposeOpArgs,
    mk::operators::defineMatmulTransposeSchema,
    mk::operators::MatmulTransposeTilingFunc,
    {
        "tiled_matmul_transpose", "matmul_transpose", "./operators/matmul_transpose/kernel/matmul_transpose.cpp", mk::TileOpTypeCube,
    }
);

}
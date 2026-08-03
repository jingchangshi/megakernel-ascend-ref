#include "register_grouped_matmul_w4a8.h"

#include "blade.h"

namespace mk::operators {

mk::SchemaBuilder defineGroupedMatmulUpGateSchema() {
    using namespace mk;
    auto op = schemaBuilder("tiled_grouped_matmul_w4a8").inputs("X", "W", "groupList", "scaleA", "scaleB").outputs("Y");
    op.output("Y")
         .like(op.input("X"))
         .shape({dim("W", 0), dim("X", 0), dim("W", 1)});
    // Use coarse() for up_gate: init_routing output is 2D flat, so exact tile
    // dependency tracking via axismap is not applicable. Framework falls back to
    // conservative dependencies (consumer op depends on all producer tiles).
    op.outputTile("Y")
        .tileDims("e", "m", "h")
        .reads("X", {axismap::all(), axismap::all()})
        .reads("W", {axismap::all(), axismap::all(), axismap::all(), axismap::all(), axismap::all()});
    return op;
}

std::vector<mk::TileSize> GroupedMatmulTilingFunc(
    const OpTilingContext &ctx,
    GroupedMatmulOpArgs &opArgs) {
    // X (inputs[0]) can be 2D [M, K] (up_gate: flat tokens from init_routing)
    // or 3D [numExperts, M, K] (down: from swiglu output).
    // In both cases, the kernel reads/writes data in 2D flat layout indexed by groupList.
    // The 3D schema shape controls tile count and buffer allocation, not memory layout.
    const size_t xRank = ctx.inputs[0].shape.size();
    if (xRank == 2) {
        // 2D X: [totalRows, K] ¡ª M is total rows, K from W
        opArgs.M = ctx.inputs[0].shape[0];
        opArgs.K = static_cast<uint64_t>(ctx.inputs[1].shape[2]);
    } else {
        // 3D X: [numExperts, totalRows, K] ¡ª M is total rows (dim1)
        opArgs.M = ctx.inputs[0].shape[1];
        opArgs.K = static_cast<uint64_t>(ctx.inputs[0].shape[2]);
    }
    opArgs.N = static_cast<uint64_t>(ctx.inputs[1].shape[1]);
    opArgs.numGroups = static_cast<uint64_t>(ctx.inputs[1].shape[0]);

    auto outputShape = ctx.outputs[0].shape;
    return {mk::TileSize{"Y", std::vector<int64_t>{1, outputShape[1], static_cast<int64_t>(opArgs.N)}}};
}

MK_DEFINE_OP(tiled_grouped_matmul_w4a8,
    mk::operators::GroupedMatmulOpArgs,
    mk::operators::defineGroupedMatmulUpGateSchema,
    mk::operators::GroupedMatmulTilingFunc,
    {
        "tiled_grouped_matmul_w4a8", "grouped_matmul_w4a8", "./operators/grouped_matmul_w4a8/kernel/grouped_matmul_w4a8.cpp", mk::TileOpTypeMix,
    }
);

}
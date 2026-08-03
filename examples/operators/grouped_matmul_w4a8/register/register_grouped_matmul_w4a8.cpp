#include "register_grouped_matmul_w4a8.h"

#include "blade.h"

namespace mk::operators {

mk::SchemaBuilder defineGroupedMatmulUpGateSchema() {
    using namespace mk;
    auto op = schemaBuilder("tiled_grouped_matmul_w4a8").inputs("X", "W", "groupList", "scaleA", "scaleB").outputs("Y");
    op.output("Y")
         .like(op.input("X"))
         .shape({dim("X", 0), dim("W", 2) * dim("W", 3)});
    // Use coarse() for up_gate: init_routing output is 2D flat, so exact tile
    // dependency tracking via axismap is not applicable. Framework falls back to
    // conservative dependencies (consumer op depends on all producer tiles).
    op.outputTile("Y")
        .tileDims("em", "h")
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
        // 2D X: [totalRows, K] — M is total rows, K from W
        opArgs.M = ctx.inputs[0].shape[0];
        opArgs.K = static_cast<uint64_t>(ctx.inputs[1].shape[2]);
        opArgs.N = static_cast<uint64_t>(ctx.inputs[1].shape[1]);
    } else if (xRank == 3) {
        // 3D X: [numExperts, totalRows, K] — M is total rows (dim1)
        opArgs.M = ctx.inputs[0].shape[1];
        opArgs.K = static_cast<uint64_t>(ctx.inputs[0].shape[2]);
        opArgs.N = static_cast<uint64_t>(ctx.inputs[1].shape[1]);
    } else {
        opArgs.M = ctx.inputs[0].shape[0] / ctx.inputs[1].shape[0];
        opArgs.K = static_cast<uint64_t>(ctx.inputs[1].shape[1] * ctx.inputs[1].shape[4]);
        opArgs.N = static_cast<uint64_t>(ctx.inputs[1].shape[2] * ctx.inputs[1].shape[3]);
    }
    
    opArgs.numGroups = static_cast<uint64_t>(ctx.inputs[1].shape[0]);

    auto outputShape = ctx.outputs[0].shape;

    return {mk::repeatedTile("Y", {opArgs.M, static_cast<int64_t>(opArgs.N)}, ctx.inputs[1].shape[0])};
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
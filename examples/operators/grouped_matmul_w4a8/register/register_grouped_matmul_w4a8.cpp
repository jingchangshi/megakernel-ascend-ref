#include "register_grouped_matmul_w4a8.h"

#include "blade.h"
#include <algorithm>
#include <stdexcept>

namespace mk::operators {

mk::SchemaBuilder defineGroupedMatmulUpGateSchema() {
    using namespace mk;
    auto op = schemaBuilder("tiled_grouped_matmul_gateup_w4a8").inputs("X", "W", "groupList", "scaleA", "scaleB", "active_experts", "expert_depend").outputs("Y", "expert");
    op.output("Y")
         .like(op.input("X"))
         .dtype(DType::BF16)
         .shape({dim("X", 0), dim("W", 2) * dim("W", 3)});
    op.output("expert")
         .like(op.input("groupList"))
         .shape({dim("groupList", 0)});
    op.outputTile("Y")
        .tileDims("em", "h")
        .reads("groupList", {axismap::all()})
        .reads("active_experts", {axismap::all()})
        .reads("W", {axismap::all(), axismap::all(), axismap::all(), axismap::all(), axismap::all()});
    op.outputTile("expert")
        .tileDims("e")
        .reads("expert_depend", {axismap::dim("e")});
    op.skipPreDispatch();
    return op;
}

mk::SchemaBuilder defineGroupedMatmulDownSchema() {
    using namespace mk;
    auto op = schemaBuilder("tiled_grouped_matmul_down_w4a8").inputs("X", "W", "groupList", "scaleA", "scaleB", "active_experts", "expert_depend").outputs("Y", "expert");
    op.output("Y")
         .like(op.input("X"))
         .dtype(DType::BF16)
         .shape({dim("X", 0), dim("W", 2) * dim("W", 3)});
    op.output("expert")
         .like(op.input("groupList"))
         .shape({dim("groupList", 0)});
    // Use coarse() for up_gate: init_routing output is 2D flat, so exact tile
    // dependency tracking via axismap is not applicable. Framework falls back to
    // conservative dependencies (consumer op depends on all producer tiles).
    op.outputTile("Y")
        .tileDims("em", "h")
        //.reads("X", {axismap::all(), axismap::all()})
        .reads("active_experts", {axismap::all()})
        .reads("W", {axismap::all(), axismap::all(), axismap::all(), axismap::all(), axismap::all()});
    op.outputTile("expert")
        .tileDims("e")
        .reads("expert_depend", {axismap::dim("e")});
    return op;
}

std::vector<mk::TileSize> GroupedMatmulTilingFunc(
    const OpTilingContext &ctx,
    GroupedMatmulOpArgs &opArgs) {
    
    int64_t totalM = ctx.inputs[0].shape[0];
    int64_t numGroups = ctx.inputs[1].shape[0];
    // One logical tile per possible AICore lane. At runtime active experts
    // are striped over these lanes instead of assigning a fixed expert count.
    int64_t expertTileCount = ctx.attrs.get<int64_t>("expert_tile_count", 32);
    if (numGroups <= 0 || expertTileCount <= 0) {
        throw std::invalid_argument("numGroups and expert_tile_count must be positive");
    }
    expertTileCount = std::min(expertTileCount, numGroups);

    opArgs.M = static_cast<uint64_t>(totalM); 
    opArgs.K = static_cast<uint64_t>(ctx.inputs[1].shape[1] * ctx.inputs[1].shape[4]);
    opArgs.N = static_cast<uint64_t>(ctx.inputs[1].shape[2] * ctx.inputs[1].shape[3]);
    opArgs.numGroups = static_cast<uint64_t>(numGroups);
    opArgs.expertTileCount = static_cast<uint64_t>(expertTileCount);
    std::vector<int64_t> expertSplits(
        static_cast<size_t>(expertTileCount), numGroups / expertTileCount);
    for (int64_t i = 0; i < numGroups % expertTileCount; ++i) ++expertSplits[i];

    return {mk::repeatedTile("Y", {totalM, static_cast<int64_t>(opArgs.N)}, expertTileCount),
        mk::TileSize{"expert", std::vector<std::vector<int64_t>>{expertSplits}}
    };
}

MK_DEFINE_OP(tiled_grouped_matmul_gateup_w4a8,
    mk::operators::GroupedMatmulOpArgs,
    mk::operators::defineGroupedMatmulUpGateSchema,
    mk::operators::GroupedMatmulTilingFunc,
    {
        "tiled_grouped_matmul_w4a8", "grouped_matmul_w4a8", "./operators/grouped_matmul_w4a8/kernel/grouped_matmul_w4a8.cpp", mk::TileOpTypeMix,
    }
);

MK_DEFINE_OP(tiled_grouped_matmul_down_w4a8,
    mk::operators::GroupedMatmulOpArgs,
    mk::operators::defineGroupedMatmulDownSchema,
    mk::operators::GroupedMatmulTilingFunc,
    {
        "tiled_grouped_matmul_w4a8", "grouped_matmul_w4a8", "./operators/grouped_matmul_w4a8/kernel/grouped_matmul_w4a8.cpp", mk::TileOpTypeMix,
    }
);
}

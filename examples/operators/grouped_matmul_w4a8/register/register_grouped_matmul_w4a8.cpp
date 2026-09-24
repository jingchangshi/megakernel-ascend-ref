#include "register_grouped_matmul_w4a8.h"

#include "blade.h"
#include <algorithm>
#include <cstddef>
#include <stdexcept>

SwigluGroupQuantTilingData DoOpTiling(
    int64_t row, int64_t col, int64_t hasWeight, float clampLimit,
    int64_t ubSize, int64_t quantMode, int64_t coreNum, int64_t numGroups);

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
    op.inlineSync();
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
    op.inlineSync();
    return op;
}

mk::SchemaBuilder defineGroupedMatmulGateUpSwigluSchema() {
    using namespace mk;
    constexpr int64_t scalePair = 2;
    auto op = schemaBuilder("tiled_grouped_matmul_gateup_swiglu_w4a8")
        .inputs("X", "W", "groupList", "scaleA", "scaleB", "active_experts", "expert_depend")
        .outputs("gateUp", "Y", "YScale", "YOrigin", "expert");
    op.output("gateUp")
        .like(op.input("X"))
        .dtype(DType::BF16)
        .shape({dim("X", 0), dim("W", 2) * dim("W", 3)})
        .poolHint(MemoryPool::Recyclable);
    op.output("Y")
        .shape({dim("X", 0), dim("W", 2) * dim("W", 3) / 2})
        .dtype(DType::FP8_E4M3)
        .poolHint(MemoryPool::Recyclable);
    op.output("YScale")
        .shape({dim("X", 0), dim("W", 2) * dim("W", 3) / 2 / 32 / 2, cst(scalePair)})
        .dtype(DType::FP8_E8M0)
        .poolHint(MemoryPool::Recyclable);
    op.output("YOrigin")
        .shape({dim("X", 0), dim("W", 2) * dim("W", 3) / 2})
        .dtype(DType::BF16)
        .poolHint(MemoryPool::Recyclable);
    op.output("expert").like(op.input("groupList")).shape({dim("groupList", 0)});

    op.outputTile("gateUp")
        .tileDims("em", "h")
        .reads("groupList", {axismap::all()})
        .reads("active_experts", {axismap::all()})
        .reads("W", {axismap::all(), axismap::all(), axismap::all(), axismap::all(), axismap::all()});
    op.outputTile("Y")
        .tileDims("em", "n")
        .reads("groupList", {axismap::all()})
        .reads("active_experts", {axismap::all()})
        .reads("W", {axismap::all(), axismap::all(), axismap::all(), axismap::all(), axismap::all()});
    op.outputTile("YScale")
        .tileDims("em", "k", "e2")
        .reads("groupList", {axismap::all()})
        .reads("active_experts", {axismap::all()})
        .reads("W", {axismap::all(), axismap::all(), axismap::all(), axismap::all(), axismap::all()});
    op.outputTile("YOrigin")
        .tileDims("em", "n")
        .reads("groupList", {axismap::all()})
        .reads("active_experts", {axismap::all()})
        .reads("W", {axismap::all(), axismap::all(), axismap::all(), axismap::all(), axismap::all()});
    op.outputTile("expert")
        .tileDims("e")
        .reads("expert_depend", {axismap::dim("e")});
    op.skipPreDispatch();
    op.inlineSync();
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

std::vector<mk::TileSize> GroupedMatmulGateUpSwigluTilingFunc(
    const OpTilingContext &ctx,
    GroupedMatmulSwigluOpArgs &opArgs) {
    static_assert(
        offsetof(GroupedMatmulSwigluOpArgs, swiglu) == sizeof(GroupedMatmulOpArgs),
        "fused kernel tiling ABI must keep matmul fields first");

    int64_t totalM = ctx.inputs[0].shape[0];
    int64_t numGroups = ctx.inputs[1].shape[0];
    int64_t expertTileCount = ctx.attrs.get<int64_t>("expert_tile_count", 32);
    if (numGroups <= 0 || expertTileCount <= 0) {
        throw std::invalid_argument("numGroups and expert_tile_count must be positive");
    }
    expertTileCount = std::min(expertTileCount, numGroups);

    opArgs.matmul.M = static_cast<uint64_t>(totalM);
    opArgs.matmul.K = static_cast<uint64_t>(ctx.inputs[1].shape[1] * ctx.inputs[1].shape[4]);
    opArgs.matmul.N = static_cast<uint64_t>(ctx.inputs[1].shape[2] * ctx.inputs[1].shape[3]);
    opArgs.matmul.numGroups = static_cast<uint64_t>(numGroups);
    opArgs.matmul.expertTileCount = static_cast<uint64_t>(expertTileCount);

    constexpr int64_t ubSize = 253952;
    constexpr int64_t mxQuantMode = 1;
    opArgs.swiglu = DoOpTiling(
        totalM, static_cast<int64_t>(opArgs.matmul.N), 0, 0.0f,
        ubSize, mxQuantMode, expertTileCount, numGroups);
    opArgs.swiglu.expertTileCount = expertTileCount;

    std::vector<int64_t> expertSplits(
        static_cast<size_t>(expertTileCount), numGroups / expertTileCount);
    for (int64_t i = 0; i < numGroups % expertTileCount; ++i) ++expertSplits[i];

    const int64_t gateUpN = static_cast<int64_t>(opArgs.matmul.N);
    const int64_t outputN = gateUpN / 2;
    return {
        mk::repeatedTile("gateUp", {totalM, gateUpN}, expertTileCount),
        mk::repeatedTile("Y", {totalM, outputN}, expertTileCount),
        mk::repeatedTile("YScale", {totalM, outputN / 64, 2}, expertTileCount),
        mk::repeatedTile("YOrigin", {totalM, outputN}, expertTileCount),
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

MK_DEFINE_OP(tiled_grouped_matmul_gateup_swiglu_w4a8,
    mk::operators::GroupedMatmulSwigluOpArgs,
    mk::operators::defineGroupedMatmulGateUpSwigluSchema,
    mk::operators::GroupedMatmulGateUpSwigluTilingFunc,
    {
        "tiled_grouped_matmul_w4a8_swiglu", "grouped_matmul_w4a8", "./operators/grouped_matmul_w4a8/kernel/grouped_matmul_w4a8.cpp", mk::TileOpTypeMix,
    }
);
}

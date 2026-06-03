#include "operators/grouped_matmul/register_grouped_matmul.h"

#include "atrt/atrt.h"

namespace mk::operators {

mk::SchemaBuilder defineGroupedMatmulUpGateSchema() {
    using namespace mk;
    auto op = schemaBuilder("tiled_grouped_matmul_up_gate").inputs("X", "W", "groupList").outputs("Y");
    op.output("Y")
         .like(op.input("X"))
         .shape({dim("groupList", 0), dim("X", 0), dim("W", 1)});
    op.coarse();
    return op;
}

mk::SchemaBuilder defineGroupedMatmulDownSchema() {
    using namespace mk;


    auto op = schemaBuilder("tiled_grouped_matmul_down").inputs("X", "W", "groupList").outputs("Y");
    op.output("Y")
        .like(op.input("X"))
        .shape({dim("X", 0), dim("X", 1), dim("W", 1)});
    op.outputTile("Y")
        .tileDims("e", "m", "h")
        .reads("X", {axismap::dim("e"), axismap::dim("m"), axismap::all()})
        .reads("W", {axismap::dim("e"), axismap::all(), axismap::dim("h")});
    return op;
}

std::vector<mk::TileSize> GroupedMatmulTilingFunc(
    const OpTilingContext &ctx,
    GroupedMatmulOpArgs &opArgs) {
    opArgs.M = ctx.inputs[0].shape[1];
    opArgs.N = static_cast<uint64_t>(ctx.inputs[1].shape[1]);
    opArgs.K = static_cast<uint64_t>(ctx.inputs[1].shape[2]);
    opArgs.numGroups = static_cast<uint64_t>(ctx.inputs[2].shape[0]);
    opArgs.TN = opArgs.N;
    auto outputShape = ctx.outputs[0].shape;
    return {mk::TileSize{"Y", std::vector<int64_t>{1, outputShape[1], outputShape[2]}}};
}

} // namespace mk::operators

MK_DEFINE_OP(tiled_grouped_matmul_up_gate,
    mk::operators::GroupedMatmulOpArgs,
    mk::operators::defineGroupedMatmulUpGateSchema,
    mk::operators::GroupedMatmulTilingFunc,
    {
        "tiled_grouped_matmul_up_gate_mk", "grouped_matmul", "./operators/grouped_matmul/kernel/tiled_grouped_matmul_op.cpp", mk::TileOpTypeCube,
    }
);

MK_DEFINE_OP(tiled_grouped_matmul_down,
    mk::operators::GroupedMatmulOpArgs,
    mk::operators::defineGroupedMatmulDownSchema,
    mk::operators::GroupedMatmulTilingFunc,
    {
        "tiled_grouped_matmul_down_mk", "grouped_matmul", "./operators/grouped_matmul/kernel/tiled_grouped_matmul_op.cpp", mk::TileOpTypeCube,
    }
);

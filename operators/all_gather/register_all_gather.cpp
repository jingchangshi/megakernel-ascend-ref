#include "operators/all_gather/register_all_gather.h"
#include "operators/all_gather/op_host/allgather_tiling.h"
#include "atrt/atrt.h"

namespace mk::operators {

mk::SchemaBuilder defineAllGatherSchema() {
    using namespace mk;
    auto op = schemaBuilder("all_gather").inputs("x", "allgather_ranks").outputs("y");
    op.output("y").like(op.input("x")).shape({dim("x", 0), dim("x", 1) * dim("allgather_ranks", 0)});
    // op.outputTile("y")
    //     .tileDims("m", "n")
    //     .reads("x", {axismap::all(), axismap::all()});
    op.coarse();
    return op;
}

std::vector<mk::TileSize> AllGatherTilingFunc(
    const OpTilingContext &ctx,
    AllGatherOpArgs &opArgs) {

    const auto &inputDesc = ctx.inputs[0];
    const auto &inputShape = inputDesc.shape;
    int64_t dim0 = inputShape[0];
    int64_t dim1 = (inputShape.size() > 1) ? inputShape[1] : 1;
    int64_t totalElements = dim0 * dim1;
    uint32_t len = static_cast<uint32_t>(totalElements * static_cast<int64_t>(dtype_size(inputDesc.dtype)));

    uint32_t rank = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank", 0));
    uint32_t rankSize = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank_size", 1));
    uint32_t useShmem = static_cast<uint32_t>(ctx.attrs.get<int64_t>("use_shmem", 0));

    opArgs.tilingData.len = len;
    opArgs.tilingData.rank = rank;
    opArgs.tilingData.rankSize = rankSize;
    opArgs.tilingData.useShmem = useShmem;

    std::vector<mk::TileSize> tiles;
    uint32_t numTiles = useShmem ? rankSize : 1;
    for (uint32_t i = 0; i < numTiles; i++) {
        tiles.push_back(mk::TileSize{"y", std::vector<int64_t>{dim0, dim1}});
    }
    return tiles;
}

} // namespace mk::operators

MK_DEFINE_OP(all_gather,
    mk::operators::AllGatherOpArgs,
    mk::operators::defineAllGatherSchema,
    mk::operators::AllGatherTilingFunc,
    {
        "all_gather_kernel", "all_gather", "./operators/all_gather/kernel/all_gather.cpp", mk::TileOpTypeVector,
    }
);

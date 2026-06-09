#include "operators/all_reduce/register_all_reduce.h"
#include "operators/all_reduce/op_host/allreduce_tiling.h"
#include "atrt/atrt.h"

namespace mk::operators {

mk::SchemaBuilder defineAllReduceSchema() {
    using namespace mk;
    auto op = schemaBuilder("all_reduce").inputs("x").outputs("y");
    op.output("y").like(op.input("x")).shape({dim("x", 0), dim("x", 1)}).poolHint(MemoryPool::External); // 需要比输出*nrank*2的更大的buffer
    op.coarse();
    return op;
}

std::vector<mk::TileSize> AllReduceTilingFunc(
    const OpTilingContext &ctx,
    AllReduceOpArgs &opArgs) {

    const auto &inputShape = ctx.inputs[0].shape;
    int64_t dim0 = inputShape[0];
    int64_t dim1 = (inputShape.size() > 1) ? inputShape[1] : 1;
    int64_t totalElements = dim0 * dim1;
    uint32_t len = static_cast<uint32_t>(totalElements);

    uint32_t rank = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank", 0));
    uint32_t rankSize = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank_size", 1));
    uint32_t useShmem = static_cast<uint32_t>(ctx.attrs.get<int64_t>("use_shmem", 0));

    opArgs.tilingData.len = len;
    opArgs.tilingData.rank = rank;
    opArgs.tilingData.rankSize = rankSize;
    opArgs.tilingData.useShmem = useShmem;

    return {mk::repeatedTile("y", {dim0, dim1}, rankSize)};
}

} // namespace mk::operators

MK_DEFINE_OP(all_reduce,
    mk::operators::AllReduceOpArgs,
    mk::operators::defineAllReduceSchema,
    mk::operators::AllReduceTilingFunc,
    {
        "allreduce_kernel", "all_reduce", "./operators/all_reduce/op_kernel/all_reduce.cpp", mk::TileOpTypeVector,
    }
);

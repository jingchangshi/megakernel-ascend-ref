#include "register_all_reduce.h"
#include "op_host/allreduce_tiling.h"
#include "blade.h"

namespace mk::operators {

mk::SchemaBuilder defineAllReduceSchema() {
    using namespace mk;
    auto op = schemaBuilder("all_reduce").inputs("x").outputs("y").workspaces("shmem_buf");
    // y 放普通 GM，不再强制 shmem
    op.output("y").like(op.input("x")).shape({dim("x", 0), dim("x", 1)}).poolHint(MemoryPool::Recyclable);
    // shmem_buf: 容纳数据拷贝区 + interData 区 (2x 输入大小)，框架在 shmem 上自动分配
    op.workspace("shmem_buf").like(op.input("x")).shape({dim("x", 0), dim("x", 1) * 2}).poolHint(MemoryPool::ShmemRecyclable);
    // Tile i writes the i-th contiguous output shard.  Tile 0 stages the whole
    // local input before reduce-scatter, so the input dependency remains
    // conservative while row-wise consumers can depend on only the matching
    // completed shard.
    op.outputTile("y")
        .tileDims("m", "n")
        .reads("x", {axismap::all(), axismap::all()});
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

    opArgs.tilingData.len = len;
    opArgs.tilingData.rank = rank;
    opArgs.tilingData.rankSize = rankSize;

    // The kernel partitions the flattened tensor into rankSize contiguous
    // shards.  When rows divide evenly (GLM decode: 8 rows / TP8), expose the
    // real physical partition to the graph planner.  Keep the old repeated
    // full-tensor description as a conservative fallback for odd shapes that
    // would split in the middle of a row.
    if (dim0 % static_cast<int64_t>(rankSize) == 0) {
        return {mk::TileSize{
            "y", std::vector<int64_t>{
                dim0 / static_cast<int64_t>(rankSize), dim1}}};
    }
    return {mk::repeatedTile("y", {dim0, dim1}, rankSize)};
}

} // namespace mk::operators

MK_DEFINE_OP(all_reduce,
    mk::operators::AllReduceOpArgs,
    mk::operators::defineAllReduceSchema,
    mk::operators::AllReduceTilingFunc,
    {
        "allreduce_kernel", "all_reduce", "./operators/all_reduce/op_kernel/all_reduce.cpp", mk::TileOpTypeVector, false,
    }
);

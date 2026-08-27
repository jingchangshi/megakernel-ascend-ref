#include "register_all_reduce.h"
#include "op_host/allreduce_tiling.h"
#include "blade.h"

namespace mk::operators {

namespace {
constexpr int64_t kFlagStride = ALL_REDUCE_SYNC_FLAG_STRIDE;
}

mk::SchemaBuilder defineAllReduceSchema() {
    using namespace mk;
    auto op = schemaBuilder("all_reduce")
        .inputs("x")
        .outputs("y")
        .workspaces("stage_shmem", "sync_shmem");

    // y 放普通 GM
    op.output("y")
        .like(op.input("x"))
        .shape({dim("x", 0), dim("x", 1)})
        .poolHint(MemoryPool::Recyclable);

    // stage_shmem: rank0 把完整输入拷贝到本 rank 的 shmem 暂存区，供其余 chunk 跨卡读取
    op.workspace("stage_shmem")
        .like(op.input("x"))
        .shape({dim("x", 0), dim("x", 1)})
        .poolHint(MemoryPool::ShmemRecyclable);

    // sync_shmem: 每 rank 一个 ready flag 槽位，用于 OneShot 数据就绪同步
    op.workspace("sync_shmem")
        .shape({attr("rank_size") * cst(kFlagStride)})
        .dtype(DType::I32)
        .poolHint(MemoryPool::ShmemRecyclable);

    // oneshot: 按 token 行切分到各 rank 做细粒度 tile
    op.outputTile("y")
        .tileDims("m", "n")
        .reads("x", {axismap::dim("m"), axismap::dim("n")});
    return op;
}

std::vector<mk::TileSize> AllReduceTilingFunc(
    const OpTilingContext &ctx,
    AllReduceOpArgs &opArgs) {

    const auto &inputShape = ctx.inputs[0].shape;
    int64_t tokenCount = inputShape[0];
    int64_t rowSize = inputShape[1];

    uint32_t rank = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank", 0));
    uint32_t rankSize = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank_size", 1));

    opArgs.tilingData.len = static_cast<uint32_t>(tokenCount * rowSize);
    opArgs.tilingData.rowSize = static_cast<uint32_t>(rowSize);
    opArgs.tilingData.rank = rank;
    opArgs.tilingData.rankSize = rankSize;

    // 按 token 行均分到各 rank (余数从前面的 chunk 补)
    std::vector<int64_t> tokenSplits(rankSize, tokenCount / rankSize);
    for (uint32_t chunkId = 0; chunkId < static_cast<uint32_t>(tokenCount % rankSize); ++chunkId) {
        tokenSplits[chunkId] += 1;
    }

    return {mk::TileSize{"y", std::vector<std::vector<int64_t>>{tokenSplits, {rowSize}}}};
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

#include "operators/moe_compute_expert_tokens/register_moe_compute_expert_tokens.h"
#include "op_host/moe_compute_expert_tokens_tiling.h"
#include "atrt/atrt.h"
#if DEBUG_ENABLE
#include <iostream>
#endif
namespace mk::operators {

mk::SchemaBuilder defineMoeComputeExpertTokensSchema() {
    using namespace mk;
    // ios layout: [0]=sortedExperts (input), [1]=out (output), [2]=workspace (scratch)
    // Adding workspace as schema output so bindOpHandles fills io[2] with Managed buffer.
    // Co-produced with "out" — same tile partition.
    auto op = schemaBuilder("moe_compute_expert_tokens")
        .inputs("sortedExperts", "numExpert", "workspace")
        .outputs("out");
    op.output("out").like(op.input("sortedExperts")).shape({dim("numExpert", 0)});
    op.outputTile("out")
        .tileDims("m")
        .reads("sortedExperts", {axismap::all()});
    return op;
}

std::vector<mk::TileSize> MoeComputeExpertTokensTilingFunc(
    const OpTilingContext &ctx,
    MoeComputeExpertTokensOpArgs &opArgs) {

    const auto &inputShape = ctx.inputs[0].shape;
    int32_t numOfExpert = ctx.outputs[0].shape[0];
    uint32_t tileCount = 24;

    std::vector<int64_t> inShape(inputShape.begin(), inputShape.end());

    TileOps::MoeComputeExpertTokensTilingData fullTiling;
    uint32_t ret = TileOps::Tiling4MoeComputeExpertTokens(inShape, numOfExpert, fullTiling, tileCount);

    if (ret != 0) {
        return {mk::TileSize{"out", std::vector<int64_t>{256}}};
    }
    opArgs.tilingData = fullTiling;
    int64_t coreNum = fullTiling.usedCoreNumBefore;
#if DEBUG_ENABLE
    std::cout << "moe_compute_expert_tokens tiling: tilingKey=" << fullTiling.tilingKey
              << " totalCoreNum=" << fullTiling.totalCoreNum
              << " usedCoreNumBefore=" << fullTiling.usedCoreNumBefore
              << " usedCoreNumAfter=" << fullTiling.usedCoreNumAfter
              << " normalCoreHandleNumBefore=" << fullTiling.normalCoreHandleNumBefore
              << " tailCoreHandleNumBefore=" << fullTiling.tailCoreHandleNumBefore
              << " sortedExpertNum=" << fullTiling.sortedExpertNum
              << " numOfExpert=" << fullTiling.numOfExpert
              << " userWorkspaceSize=" << fullTiling.userWorkspaceSize
              << std::endl;
#endif
    std::vector<std::vector<int64_t>> splitsByDim;
    std::vector<int64_t> mSplits;
    for (int64_t i = 0; i < coreNum - 1; i++) {
        mSplits.push_back(fullTiling.normalCoreHandleNumBefore);
    }
    mSplits.push_back(fullTiling.tailCoreHandleNumBefore);
    splitsByDim.push_back(mSplits);

    return {mk::TileSize{"out", splitsByDim}};
}

} // namespace mk::operators

MK_DEFINE_OP(moe_compute_expert_tokens,
    mk::operators::MoeComputeExpertTokensOpArgs,
    mk::operators::defineMoeComputeExpertTokensSchema,
    mk::operators::MoeComputeExpertTokensTilingFunc,
    {
        "moe_compute_expert_tokens", "moe_compute_expert_tokens", "./operators/moe_compute_expert_tokens/kernel/moe_compute_expert_tokens.cpp", mk::TileOpTypeVector,
    }
);

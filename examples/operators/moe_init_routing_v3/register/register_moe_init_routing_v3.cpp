#include "register_moe_init_routing_v3.h"
#include "op_host/moe_init_routing_v3_tiling.h"
#include "blade.h"

namespace mk::operators {

mk::SchemaBuilder defineMoeInitRoutingV3Schema() {
    using namespace mk;
    int64_t expertNum = 256;
    auto op = schemaBuilder("moe_init_routing_v3")
        .inputs("x", "expertIdx", "workspace")
        .outputs("expandedX", "expandedRowIdx", "expertTokensCountOrCumsum", "expandedScale");
    op.output("expandedX").shape({dim("expertIdx", 0) * dim("expertIdx", 1), dim("x", 1)}).dtype(DType::FP8_E4M3).poolHint(MemoryPool::Recyclable);
    op.output("expandedRowIdx").shape({dim("expertIdx", 0) * dim("expertIdx", 1)}).dtype(DType::I32).poolHint(MemoryPool::Recyclable);
    op.output("expertTokensCountOrCumsum").shape({cst(256)}).dtype(DType::I64).poolHint(MemoryPool::Recyclable);
    op.output("expandedScale").shape({dim("expertIdx", 0) * dim("expertIdx", 1), dim("x", 1) / 32}).dtype(DType::FP8_E8M0).poolHint(MemoryPool::Recyclable);
    op.coarse();
    return op;
}

static inline void CopyTilingFromTileOps(
    const ::TileOps::MoeInitRoutingV3TilingData &src,
    MoeInitRoutingV3OpArgs &dst) {
    // void* placeholder fields (x, expertIdx, expertIdx, expandedX, expandedRowIdx,
    // expandedExpertIdx, workspace, assist) are set to nullptr in tiling.
    // They will be populated from ios[] by the kernel — not from args.
    dst.coreNum = src.coreNum;
    dst.n = src.n;
    dst.cols = src.cols;
    dst.k = src.k;
    dst.expertStart = src.expertStart;
    dst.expertEnd = src.expertEnd;
    dst.actualExpertNum = src.actualExpertNum;
    dst.expertNum = src.expertNum;
    dst.expertTokensNumType = src.expertTokensNumType;
    dst.expertTokensNumFlag = src.expertTokensNumFlag;
    dst.dropPadMode = src.dropPadMode;
    dst.rowIdxType = src.rowIdxType;
    dst.quantMode = src.quantMode;
    dst.isInputScale = src.isInputScale;
    dst.isInputOffset = src.isInputOffset;
    dst.gatherFirstFullload = src.gatherFirstFullload;
    dst.activeNum = src.activeNum;
    dst.expertCapacity = src.expertCapacity;

    dst.vbsComputeParamsOp.needCoreNum = src.vbsComputeParamsOp.needCoreNum;
    dst.vbsComputeParamsOp.perCoreElements = src.vbsComputeParamsOp.perCoreElements;
    dst.vbsComputeParamsOp.perCoreLoops = src.vbsComputeParamsOp.perCoreLoops;
    dst.vbsComputeParamsOp.perCorePerLoopElements = src.vbsComputeParamsOp.perCorePerLoopElements;
    dst.vbsComputeParamsOp.perCoreLastLoopElements = src.vbsComputeParamsOp.perCoreLastLoopElements;
    dst.vbsComputeParamsOp.lastCoreElements = src.vbsComputeParamsOp.lastCoreElements;
    dst.vbsComputeParamsOp.lastCoreLoops = src.vbsComputeParamsOp.lastCoreLoops;
    dst.vbsComputeParamsOp.lastCorePerLoopElements = src.vbsComputeParamsOp.lastCorePerLoopElements;
    dst.vbsComputeParamsOp.lastCoreLastLoopElements = src.vbsComputeParamsOp.lastCoreLastLoopElements;
    dst.vbsComputeParamsOp.oneLoopMaxElements = src.vbsComputeParamsOp.oneLoopMaxElements;

    dst.vmsMiddleComputeParamsOp.needCoreNum = src.vmsMiddleComputeParamsOp.needCoreNum;

    dst.sortOutComputeParamsOp.oneLoopMaxElements = src.sortOutComputeParamsOp.oneLoopMaxElements;

    dst.srcToDstComputeParamsOp.needCoreNum = src.srcToDstComputeParamsOp.needCoreNum;
    dst.srcToDstComputeParamsOp.activateRows = src.srcToDstComputeParamsOp.activateRows;
    dst.srcToDstComputeParamsOp.perCoreRows = src.srcToDstComputeParamsOp.perCoreRows;
    dst.srcToDstComputeParamsOp.perCoreK = src.srcToDstComputeParamsOp.perCoreK;
    dst.srcToDstComputeParamsOp.perCorePerLoopK = src.srcToDstComputeParamsOp.perCorePerLoopK;
    dst.srcToDstComputeParamsOp.perCoreLastLoopK = src.srcToDstComputeParamsOp.perCoreLastLoopK;
    dst.srcToDstComputeParamsOp.perCorePerLoopRows = src.srcToDstComputeParamsOp.perCorePerLoopRows;
    dst.srcToDstComputeParamsOp.perCoreLastLoopRows = src.srcToDstComputeParamsOp.perCoreLastLoopRows;
    dst.srcToDstComputeParamsOp.lastCoreRows = src.srcToDstComputeParamsOp.lastCoreRows;
    dst.srcToDstComputeParamsOp.lastCoreK = src.srcToDstComputeParamsOp.lastCoreK;
    dst.srcToDstComputeParamsOp.lastCorePerLoopK = src.srcToDstComputeParamsOp.lastCorePerLoopK;
    dst.srcToDstComputeParamsOp.lastCoreLastLoopK = src.srcToDstComputeParamsOp.lastCoreLastLoopK;
    dst.srcToDstComputeParamsOp.lastCorePerLoopRows = src.srcToDstComputeParamsOp.lastCorePerLoopRows;
    dst.srcToDstComputeParamsOp.lastCoreLastLoopRows = src.srcToDstComputeParamsOp.lastCoreLastLoopRows;
    dst.srcToDstComputeParamsOp.maxColsOneLoop = src.srcToDstComputeParamsOp.maxColsOneLoop;
    dst.srcToDstComputeParamsOp.splitFlag = src.srcToDstComputeParamsOp.splitFlag;

    dst.gatherOutComputeParamsOp.needCoreNum = src.gatherOutComputeParamsOp.needCoreNum;
    dst.gatherOutComputeParamsOp.perCoreIndicesElements = src.gatherOutComputeParamsOp.perCoreIndicesElements;
    dst.gatherOutComputeParamsOp.lastCoreIndicesElements = src.gatherOutComputeParamsOp.lastCoreIndicesElements;
    dst.gatherOutComputeParamsOp.perCoreIndicesLoops = src.gatherOutComputeParamsOp.perCoreIndicesLoops;
    dst.gatherOutComputeParamsOp.perCorePerLoopIndicesElements = src.gatherOutComputeParamsOp.perCorePerLoopIndicesElements;
    dst.gatherOutComputeParamsOp.perCoreLastLoopIndicesElements = src.gatherOutComputeParamsOp.perCoreLastLoopIndicesElements;
    dst.gatherOutComputeParamsOp.lastCoreIndicesLoops = src.gatherOutComputeParamsOp.lastCoreIndicesLoops;
    dst.gatherOutComputeParamsOp.lastCorePerLoopIndicesElements = src.gatherOutComputeParamsOp.lastCorePerLoopIndicesElements;
    dst.gatherOutComputeParamsOp.lastCoreLastLoopIndicesElements = src.gatherOutComputeParamsOp.lastCoreLastLoopIndicesElements;
    dst.gatherOutComputeParamsOp.colsLoops = src.gatherOutComputeParamsOp.colsLoops;
    dst.gatherOutComputeParamsOp.perLoopCols = src.gatherOutComputeParamsOp.perLoopCols;
    dst.gatherOutComputeParamsOp.lastLoopCols = src.gatherOutComputeParamsOp.lastLoopCols;
    dst.gatherOutComputeParamsOp.activeNum = src.gatherOutComputeParamsOp.activeNum;
    dst.gatherOutComputeParamsOp.xCopyInQueueBufferNum = src.gatherOutComputeParamsOp.xCopyInQueueBufferNum;
    dst.gatherOutComputeParamsOp.useCompactGatherOutDropPad = src.gatherOutComputeParamsOp.useCompactGatherOutDropPad;

    dst.expertTokensCountParamsOp.needCoreNum = dst.expertTokensCountParamsOp.needCoreNum;
    dst.expertTokensCountParamsOp.perCoreElements = dst.expertTokensCountParamsOp.perCoreElements;
    dst.expertTokensCountParamsOp.lastCoreElements = dst.expertTokensCountParamsOp.lastCoreElements;
    dst.expertTokensCountParamsOp.perCoreLoops = dst.expertTokensCountParamsOp.perCoreLoops;
    dst.expertTokensCountParamsOp.perCorePerLoopElements = dst.expertTokensCountParamsOp.perCorePerLoopElements;
    dst.expertTokensCountParamsOp.perCoreLastLoopElements = dst.expertTokensCountParamsOp.perCoreLastLoopElements;
    dst.expertTokensCountParamsOp.lastCoreLoops = dst.expertTokensCountParamsOp.lastCoreLoops;
    dst.expertTokensCountParamsOp.lastCorePerLoopElements = dst.expertTokensCountParamsOp.lastCorePerLoopElements;
    dst.expertTokensCountParamsOp.lastCoreLastLoopElements = dst.expertTokensCountParamsOp.lastCoreLastLoopElements;

    dst.tilingkey = src.tilingkey;
}

std::vector<mk::TileSize> MoeInitRoutingV3TilingFunc(
    const OpTilingContext &ctx,
    MoeInitRoutingV3OpArgs &tilingData) {

    // Build input shapes for DoTiling (only first 3 inputs: x, expertIdx, expertIdx)
    std::vector<::TileOps::MoeInitRoutingTensorShape> inputShapes;
    for (size_t i = 0; i < 3 && i < ctx.inputs.size(); i++) {
        ::TileOps::MoeInitRoutingTensorShape ts;
        ts.DimInfo = std::vector<int64_t>(ctx.inputs[i].shape.begin(), ctx.inputs[i].shape.end());
        inputShapes.push_back(ts);
    }

    // DoTiling expects 3 output shapes. Build them from input shapes:
    // Output 0: expandedX [n*k, cols], Output 1: expandedRowIdx [n*k], Output 2: expandedExpertIdx [n*k]
    int64_t n = ctx.inputs[1].shape[0];  // expertIdx rows
    int64_t k = ctx.inputs[1].shape[1];  // expertIdx cols (= topK)
    int64_t cols = ctx.inputs[0].shape[1];  // x cols (= hidden_size)
    int64_t totalLength = n * k;
    int64_t expertNum = 256;
    int64_t scaleCols = cols / 32;
    std::vector<::TileOps::MoeInitRoutingTensorShape> outputShapes;
    ::TileOps::MoeInitRoutingTensorShape expandedXShape;
    expandedXShape.DimInfo = {totalLength, cols};
    outputShapes.push_back(expandedXShape);
    ::TileOps::MoeInitRoutingTensorShape expandedRowIdxShape;
    expandedRowIdxShape.DimInfo = {totalLength};
    outputShapes.push_back(expandedRowIdxShape);
    ::TileOps::MoeInitRoutingTensorShape expandedExpertTokensCountShape;
    expandedExpertTokensCountShape.DimInfo = {expertNum};
    outputShapes.push_back(expandedExpertTokensCountShape);
    ::TileOps::MoeInitRoutingTensorShape expandedScaleShape;
    expandedScaleShape.DimInfo = {totalLength, scaleCols};
    outputShapes.push_back(expandedScaleShape);

    // active_rows: number of active tokens, derived from expertIdx.shape[0]
    int64_t activeRows = ctx.inputs[1].shape[0];
    ::TileOps::MoeInitRoutingV3TilingData fullTiling;
    ::TileOps::MoeInitRoutingTilingBase tilingBase;
    tilingBase.DoTiling(&fullTiling, "moe_init_routing_v3",
                        static_cast<size_t>(activeRows), inputShapes, outputShapes);

    CopyTilingFromTileOps(fullTiling, tilingData);

    // Return a single TileSize for the 1 declared output (expandedX).
    // The kernel uses tileIdx/tileNum for multi-core parallelism internally.
    // We need tCnt = coreNum so enough AICore tiles are dispatched.
    // Split the output M dimension into coreNum stripes to create coreNum tiles.
    int64_t activeCoreNum = (tilingData.tilingkey == 0)
        ? tilingData.gatherOutComputeParamsOp.needCoreNum
        : tilingData.srcToDstComputeParamsOp.needCoreNum;
    if (activeCoreNum <= 0) activeCoreNum = 1;
    int64_t perCoreM = (totalLength + activeCoreNum - 1) / activeCoreNum;
    int64_t expertTokensCountOrCumsumLength = ((tilingData.expertEnd - tilingData.expertStart) + activeCoreNum - 1) / activeCoreNum;
    std::cout<< "expertTokensCountOrCumsumLength: " << expertTokensCountOrCumsumLength <<std::endl;
    std::cout<< "activeCoreNum: " << activeCoreNum <<std::endl;
    std::vector<mk::TileSize> tiles;
    for (int64_t i = 0; i < activeCoreNum; i++) {
        tiles.push_back(mk::TileSize{"expandedX", std::vector<int64_t>{perCoreM, cols}});
        tiles.push_back(mk::TileSize{"expandedRowIdx", std::vector<int64_t>{perCoreM}});
        tiles.push_back(mk::TileSize{"expertTokensCountOrCumsum", std::vector<int64_t>{expertTokensCountOrCumsumLength}});
        tiles.push_back(mk::TileSize{"expandedScale", std::vector<int64_t>{perCoreM, scaleCols}});
    }
    return tiles;
}

} // namespace mk::operators

MK_DEFINE_OP(moe_init_routing_v3,
    mk::operators::MoeInitRoutingV3OpArgs,
    mk::operators::defineMoeInitRoutingV3Schema,
    mk::operators::MoeInitRoutingV3TilingFunc,
    {
        "moe_init_routing_v3", "moe_init_routing_v3", "./operators/moe_init_routing_v3/kernel/moe_init_routing_v3.cpp", mk::TileOpTypeVector,
    }
);

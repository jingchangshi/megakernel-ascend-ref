#include "register_dynamic_mx_quant.h"
#include "dynamic_mx_quant_tiling_data.h"
#include "blade.h"
#include "megakernel.h"

#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>

namespace TileOps {

// ---- Constants matching ops-nn TailAxis tiling ----
static constexpr int64_t UB_SIZE = 192 * 1024;
static constexpr int64_t DIGIT_ONE = 1;
static constexpr int64_t DIGIT_TWO = 2;
static constexpr int64_t DIGIT_EIGHT = 8;
static constexpr int64_t COL_BLOCK_SIZE = 256;  // 8 blocks of 32
static constexpr int64_t MX_BLOCK_SIZE = 32;

// UB per-element costs for FP8 output (matching ops-nn):
// inQueue  (BF16, DB): 2 buffers * 2 bytes = 4
// outQueue (FP8,  DB): 2 buffers * 1 byte  = 2
// mxScaleQueue (E8M0, DB): 2 buffers * 1 byte = 2
// maxExpBuffer: 1 * 2 bytes = 2
// recipScaleBuffer: 1 * 2 bytes = 2
static constexpr int64_t BYTES_INPUT_DB   = 4;
static constexpr int64_t BYTES_OUTPUT_DB  = 2;
static constexpr int64_t BYTES_SCALE_DB   = 2;
static constexpr int64_t BYTES_MAXEXP     = 2;
static constexpr int64_t BYTES_RECIPSCALE = 2;

static int64_t CeilDiv(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

std::vector<mk::TileSize> DynamicMxQuantTiling(
    const mk::OpTilingContext &ctx,
    DynamicMxQuantTilingData &tilingData)
{
    auto xShape = ctx.inputs[0].shape;
    if (xShape.size() < 2) return {};

    // Flatten all pre-last dims into rowNum
    int64_t rowNum = 1;
    for (size_t i = 0; i + 1 < xShape.size(); ++i)
        rowNum *= xShape[i];
    int64_t colNum = xShape.back();
    if (rowNum <= 0 || colNum <= 0) return {};
    const size_t xRank = xShape.size();

    // Number of 256-element col-blocks and 1-row row-blocks
    int64_t rowBlockLoopNum = CeilDiv(rowNum, DIGIT_ONE);
    int64_t colBlockLoopNum = CeilDiv(colNum, COL_BLOCK_SIZE);

    // Core assignment: use lane_count attr if provided, else default A5 56 AIV lanes.
    const int64_t attrLanes = ctx.attrs.get<int64_t>("lane_count", 0);
    int64_t totalCoreNum = attrLanes > 0 ? attrLanes : 56;
    int64_t usedCoreNum = std::min(totalCoreNum, rowBlockLoopNum * colBlockLoopNum);
    if (usedCoreNum == 0) usedCoreNum = 1;

    // For 3D input [E, M, K]: one tile per expert, matching dynamic_quant pattern.
    // TileSize {1, M, K} means E tiles, each covering M tokens.
    int64_t rowTileNum, colTileNum, rowNormalBlockNum, colNormalBlockNum;
    int64_t rowTailLen, colTailLen;

    if (xRank == 3) {
        // 3D: tile count = first dim (expert count), each tile covers xShape[1] rows
        rowTileNum = xShape[0];
        colTileNum = 1;
        rowNormalBlockNum = xShape[1];        // tokens per expert
        colNormalBlockNum = colBlockLoopNum;  // all col blocks
        rowTailLen = rowNormalBlockNum;
        colTailLen = colNum;
    } else {
        const char *splitEnv = std::getenv("MK_DYNAMIC_MX_QUANT_2D_COL_SPLIT");
        const bool enable2dColSplit = (splitEnv != nullptr && std::string(splitEnv) == "1");
        rowTileNum = std::min(totalCoreNum, rowBlockLoopNum);
        rowNormalBlockNum = CeilDiv(rowBlockLoopNum, rowTileNum);
        // Recalculate tile count to avoid zero-sized tiles (ops-nn AutoTiling)
        rowTileNum = CeilDiv(rowBlockLoopNum, rowNormalBlockNum);
        rowTailLen = rowNum - (rowNormalBlockNum * DIGIT_ONE * (rowTileNum - 1));

        colTileNum = 1;
        colNormalBlockNum = colBlockLoopNum;
        if (enable2dColSplit && rowTileNum < totalCoreNum && colBlockLoopNum > 1) {
            int64_t colTileBudget = std::max<int64_t>(1, totalCoreNum / rowTileNum);
            colNormalBlockNum = CeilDiv(colBlockLoopNum, colTileBudget);
            // Keep each col tile's scale write 32B-aligned (4 * 8B) to avoid cross-core contention.
            if (colBlockLoopNum >= 4) {
                colNormalBlockNum = CeilDiv(colNormalBlockNum, 4) * 4;
            }
            colTileNum = CeilDiv(colBlockLoopNum, colNormalBlockNum);
        }
        colTailLen = colNum - (colNormalBlockNum * COL_BLOCK_SIZE * (colTileNum - 1));
    }
    usedCoreNum = rowTileNum * colTileNum;

    // maxUbBlockNum: max 32-element blocks that fit in UB
    // Per 256-col-block (8 blocks of 32):
    //   UB = 256 * BYTES_INPUT_DB + 256 * BYTES_OUTPUT_DB
    //      + 8 * (BYTES_MAXEXP + BYTES_SCALE_DB + BYTES_RECIPSCALE)
    //   = 256*4 + 256*2 + 8*(2+2+2) = 1024 + 512 + 48 = 1584
    //   maxUbBlockNum = (UB_SIZE - 1024) / 1584 * 8 ≈ 195584 / 1584 * 8 ≈ 987
    int64_t per256BlockUB = COL_BLOCK_SIZE * BYTES_INPUT_DB
                          + COL_BLOCK_SIZE * BYTES_OUTPUT_DB
                          + DIGIT_EIGHT * (BYTES_MAXEXP + BYTES_SCALE_DB + BYTES_RECIPSCALE);
    int64_t availUB = UB_SIZE - 1024; // reserve 1KB
    int64_t maxUbBlockNum = (availUB / per256BlockUB) * DIGIT_EIGHT;
    if (maxUbBlockNum < DIGIT_EIGHT) maxUbBlockNum = DIGIT_EIGHT; // at least 8 blocks

    // Scale dimension: scaleDim = ceil(ceil(colNum/32)/2)
    int64_t blocksPerRow = CeilDiv(colNum, MX_BLOCK_SIZE);
    int64_t scaleDim = CeilDiv(blocksPerRow, DIGIT_TWO);
    int64_t scaleColNum = scaleDim * DIGIT_TWO;  // even-aligned for kernel internal use

    // Populate tiling data matching ops-nn DynamicMxQuantTailAxisTilingData
    tilingData.totalTiles = static_cast<uint64_t>(rowTileNum * colTileNum);
    tilingData.tilingKey = 20;        // FP8 + scaleAlg=0 + tail axis
    tilingData.ubSize = UB_SIZE;
    tilingData.roundMode = 4;         // MODE_RINT
    tilingData.blockSize = MX_BLOCK_SIZE;
    tilingData.totalCoreNum = totalCoreNum;
    tilingData.usedCoreNum = usedCoreNum;
    tilingData.rowTileNum = rowTileNum;
    tilingData.colTileNum = colTileNum;
    tilingData.rowNum = rowNum;
    tilingData.colNum = colNum;
    tilingData.colNormalBlockNum = colNormalBlockNum;
    tilingData.colTailLen = colTailLen;
    tilingData.rowNormalBlockNum = rowNormalBlockNum;
    tilingData.rowTailLen = rowTailLen;
    tilingData.maxUbBlockNum = maxUbBlockNum;
    tilingData.dstTypeMax = 0.0f;
    tilingData.invDstTypeMax = 0.0f;

    // Build TileSize vector
    if (xRank == 3) {
        auto yShape = ctx.outputs[0].shape;
        auto sShape = ctx.outputs[1].shape;
        return {
            mk::TileSize{"y", std::vector<int64_t>{1, yShape[1], yShape[2]}},
            mk::TileSize{"scale", std::vector<int64_t>{1, sShape[1], sShape[2], sShape[3]}},
        };
    }

    // 2D: split rows (and columns when 2D col split is enabled)
    std::vector<int64_t> rowSplits;
    rowSplits.reserve(rowTileNum);
    for (int64_t i = 0; i < rowTileNum - 1; ++i)
        rowSplits.push_back(rowNormalBlockNum);
    rowSplits.push_back(rowTailLen);

    std::vector<int64_t> colSplits;
    colSplits.reserve(colTileNum);
    for (int64_t i = 0; i < colTileNum - 1; ++i)
        colSplits.push_back(colNormalBlockNum * COL_BLOCK_SIZE);
    colSplits.push_back(colTailLen);

    std::vector<int64_t> scaleSplits;
    scaleSplits.reserve(colTileNum);
    int64_t usedScaleCols = 0;
    for (int64_t i = 0; i < colTileNum - 1; ++i) {
        int64_t sc = colNormalBlockNum * (COL_BLOCK_SIZE / MX_BLOCK_SIZE / DIGIT_TWO);
        scaleSplits.push_back(sc);
        usedScaleCols += sc;
    }
    scaleSplits.push_back(scaleDim - usedScaleCols);

    return {
        mk::TileSize{"y", std::vector<std::vector<int64_t>>{
            rowSplits,
            colSplits}},
        mk::TileSize{"scale", std::vector<std::vector<int64_t>>{
            rowSplits,
            scaleSplits,
            {static_cast<int64_t>(2)}}},
    };
}

} // namespace TileOps

extern "C" {
__attribute__((weak)) void *__dso_handle = nullptr;
}

namespace mk::operators {

mk::SchemaBuilder defineDynamicMxQuantSchema() {
    using namespace mk;
    auto k = dim("x", 1);
    auto blocksPerRow = (k + cst(31)) / cst(32);
    auto scaleDim = (blocksPerRow + cst(1)) / cst(2);

    auto op = schemaBuilder("dynamic_mx_quant").inputs("x").outputs("y", "scale");
    op.output("y")
        .dtype(DType::FP8_E4M3)
        .layout(LayoutTag::RowMajor)
        .shape({dim("x", 0), dim("x", 1)})
        .poolHint(MemoryPool::Recyclable);
    op.output("scale")
        .dtype(DType::FP8_E8M0)
        .layout(LayoutTag::RowMajor)
        .shape({dim("x", 0), scaleDim, cst(2)})
        .poolHint(MemoryPool::Recyclable);
    // Quantization is row independent.  Keep the row partition produced by
    // DynamicMxQuantTiling visible to the graph planner so a completed
    // add_rms_norm row tile can immediately release its quant tile.  coarse()
    // used to collapse this edge into an operator-wide barrier.
    op.outputTile("y")
        .tileDims("m", "n")
        .reads("x", {axismap::dim("m"), axismap::all()});
    op.outputTile("scale")
        .tileDims("m", "s", "two")
        .reads("x", {axismap::dim("m"), axismap::all()});
    op.inlineSync();
    return op;
}

mk::SchemaBuilder defineDynamicMxQuant3DSchema() {
    using namespace mk;
    auto k = dim("x", 2);
    auto blocksPerRow = (k + cst(31)) / cst(32);
    auto scaleDim = (blocksPerRow + cst(1)) / cst(2);

    auto op = schemaBuilder("dynamic_mx_quant_3d").inputs("x").outputs("y", "scale");
    op.output("y")
        .dtype(DType::FP8_E4M3)
        .layout(LayoutTag::RowMajor)
        .shape({dim("x", 0), dim("x", 1), dim("x", 2)})
        .poolHint(MemoryPool::Recyclable);
    op.output("scale")
        .dtype(DType::FP8_E8M0)
        .layout(LayoutTag::RowMajor)
        .shape({dim("x", 0), dim("x", 1), scaleDim, cst(2)})
        .poolHint(MemoryPool::Recyclable);
    op.coarse();
    op.inlineSync();
    return op;
}

} // namespace mk::operators

MK_DEFINE_OP(dynamic_mx_quant,
    TileOps::DynamicMxQuantTilingData,
    mk::operators::defineDynamicMxQuantSchema,
    TileOps::DynamicMxQuantTiling,
    {
        "tiled_dynamic_mx_quant_mk",
        "dynamic_mx_quant",
        "./operators/dynamic_mx_quant/op_kernel/dynamic_mx_quant.cpp",
        mk::TileOpTypeVector,
        true,
    });

MK_DEFINE_OP(dynamic_mx_quant_3d,
    TileOps::DynamicMxQuantTilingData,
    mk::operators::defineDynamicMxQuant3DSchema,
    TileOps::DynamicMxQuantTiling,
    {
        "tiled_dynamic_mx_quant_mk",
        "dynamic_mx_quant",
        "./operators/dynamic_mx_quant/op_kernel/dynamic_mx_quant.cpp",
        mk::TileOpTypeVector,
    });

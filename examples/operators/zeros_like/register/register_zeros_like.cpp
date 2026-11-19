#include "register_zeros_like.h"
#include "op_host/zeros_like_tiling.h"
#include "blade.h"
#include <stdexcept>

namespace mk::operators {

mk::SchemaBuilder defineZerosLikeSchema() {
    using namespace mk;
    // aclnnInplaceZero_ZerosLikeAiCore_ZerosLike
    // INT32/BF16 input; preserve its logical shape and dtype in the zero output.
    auto op = schemaBuilder("zeros_like")
        .inputs("x")
        .outputs("y");

    op.output("y")
        .like(op.input("x"))
        .shape({ dim("x", 0), dim("x", 1) })
        .poolHint(MemoryPool::Recyclable);

    // x 的数据不被读取，仅声明调度依赖 (x 作为图输入始终就绪)
    op.outputTile("y")
        .tileDims("m", "n")
        .reads("x", { axismap::all(), axismap::all() });

    // op.coarse();

    op.inlineSync();
    return op;
}

std::vector<mk::TileSize> ZerosLikeTilingFunc(
    const OpTilingContext &ctx,
    ZerosLikeTilingData &tilingData) {

    // 二维: 行数 M = x 第 0 维, inner = x 第 1 维; 总元素数 = M * inner
    const auto &xShape = ctx.inputs[0].shape;
    uint32_t M = static_cast<uint32_t>(xShape.empty() ? 1 : xShape[0]);
    uint32_t logicalInner = static_cast<uint32_t>(xShape.size() < 2 ? 1 : xShape[1]);
    if (logicalInner == 0) logicalInner = 1;
    if (ctx.inputs[0].dtype != DType::I32 && ctx.inputs[0].dtype != DType::BF16)
        throw std::runtime_error("zeros_like requires INT32 or BF16");
    if (ctx.inputs[0].dtype == DType::BF16 && logicalInner % 2)
        throw std::runtime_error("BF16 zeros_like requires even row width");
    // The kernel clears INT32 words; describe its work in words while keeping
    // output geometry in logical elements. Two BF16 elements share one word.
    uint32_t inner = ctx.inputs[0].dtype == DType::BF16 ? logicalInner / 2 : logicalInner;
    uint32_t N = M * inner;

    // 按行切分到多核 (每核一整块行)
    uint32_t maxCore = 24;
    uint32_t numCore = (M < maxCore) ? M : maxCore;
    if (numCore == 0) numCore = 1;
    uint32_t blockRows = (M + numCore - 1) / numCore;
    if (blockRows == 0) blockRows = 1;

    tilingData.numElement = N;
    tilingData.rows       = M;
    tilingData.inner      = inner;
    tilingData.blockRows  = blockRows;
    tilingData.numCore    = numCore;

    return { TileSize{ "y", std::vector<int64_t>{ static_cast<int64_t>(blockRows),
                                                   static_cast<int64_t>(logicalInner) } } };
}

} // namespace mk::operators

MK_DEFINE_OP(zeros_like,
    mk::operators::ZerosLikeTilingData,
    mk::operators::defineZerosLikeSchema,
    mk::operators::ZerosLikeTilingFunc,
    {
        "zeros_like",
        "zeros_like",
        "./operators/zeros_like/op_kernel/zeros_like.cpp",
        mk::TileOpTypeVector,
    });

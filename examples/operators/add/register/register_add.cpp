#include "register_add.h"
#include "op_host/add_tiling.h"
#include "blade.h"
#include <stdexcept>

namespace mk::operators {

mk::SchemaBuilder defineAddSchema() {
    using namespace mk;
    auto op = schemaBuilder("add").inputs("x1", "x2").outputs("y");

    // 输出 y 的形状与输入 x1 一致
    op.output("y").like(op.input("x1"))
      .shape({dim("x1", 0), dim("x1", 1)})
      .poolHint(MemoryPool::Recyclable);

    // 核心修复：x2 存在 [1, N] 广播特性，其第 0 维不能随 y 的 m 轴切分，必须设为 all()
    op.outputTile("y")
        .tileDims("m", "n")
        .reads("x1", {axismap::dim("m"), axismap::all()})
        .reads("x2", {axismap::all(), axismap::all()}); 

    return op;
}

std::vector<mk::TileSize> AddTilingFunc(
    const OpTilingContext &ctx,
    AddOpTilingData &tilingData) {

    const auto &x1Shape = ctx.inputs[0].shape;
    const auto &x2Shape = ctx.inputs[1].shape;

    uint32_t M = static_cast<uint32_t>(x1Shape[0]);
    uint32_t N = static_cast<uint32_t>(x1Shape[1]);
    uint32_t M2 = static_cast<uint32_t>(x2Shape[0]);

    // 1. 动态类型与元素字节数映射
    uint32_t dtypeKey = 3;    // 默认为 3 = BF16
    uint32_t elementSize = 2; // 默认 2 字节

    if (ctx.inputs[0].dtype == DType::FP16) {
        dtypeKey = 1;
        elementSize = 2;
    } else if (ctx.inputs[0].dtype == DType::F32) {
        dtypeKey = 2;
        elementSize = 4;
    } else if (ctx.inputs[0].dtype == DType::I32) { // 【新增 Int32 支持】
        dtypeKey = 4;
        elementSize = 4;
    } else if (ctx.inputs[0].dtype == DType::I64) { // 【新增 Int64 支持】
        dtypeKey = 5;
        elementSize = 8;
    }

    // 2. 【安全防护】检查单行数据是否会超出硬件单个本地缓冲区的容量上限（按单通道 64KB 进行安全卡点）
    uint32_t singleRowBytes = (N * elementSize + 31) / 32 * 32;
    if (singleRowBytes > 64 * 1024) {
        throw std::runtime_error("AddTilingFunc Error: Single row size exceeds 64KB local buffer safety limit. N is too large for single-row processing!");
    }

    // 核心优化：动态分配核数。如果总行数比 24 还小（比如 Row=4），就只用 4 核，别用 24 核
    uint32_t maxCore = 24;
    uint32_t numCore = (M < maxCore) ? M : maxCore;
    
    // 向上取整计算每核行数
    uint32_t blockRows = (M + numCore - 1) / numCore;

    tilingData.numRow = M;
    tilingData.numCol = N;
    tilingData.blockRows = blockRows;
    tilingData.x2Broadcast = (M2 == 1) ? 1 : 0;
    tilingData.dtypeKey = dtypeKey;

    return {
        TileSize{"y", std::vector<int64_t>{static_cast<int64_t>(blockRows), static_cast<int64_t>(N)}}
    };
}

} // namespace mk::operators

MK_DEFINE_OP(add,
    AddOpTilingData,
    mk::operators::defineAddSchema,
    mk::operators::AddTilingFunc,
    {
        "add", "add", "./operators/add/kernel/add.cpp", mk::TileOpTypeVector,
    }
);

#include "register_scatter_update.h"
#include "op_host/scatter_update_tiling.h"
#include "blade.h"

namespace mk::operators {

mk::SchemaBuilder defineScatterUpdateSchema() {
    using namespace mk;
    auto op = schemaBuilder("scatter_update")
        .inputs("data", "indices", "updates")
        .outputs("y");

    // 输出 y 与 data 形状相同
    op.output("y")
        .like(op.input("data"))
        .poolHint(MemoryPool::Recyclable)
        .shape({
            dim("data", 0),
            dim("data", 1)
        });

    // ===== 关键：tile 切分配置 =====
    // data: 全部读取（因为需要保留未更新的行）
    // indices: 按第一维切分（每个核处理一部分更新索引）
    // updates: 按第一维切分（每个核处理一部分更新数据）
    op.outputTile("y")
        .tileDims("m", "n")
        .reads("data",    { axismap::all(), axismap::all() })           // data 全部读取
        .reads("indices", { axismap::dim("m"), axismap::all() })        // indices 按 m 维切分
        .reads("updates", { axismap::dim("m"), axismap::all() });       // updates 按 m 维切分

    return op;
}

std::vector<mk::TileSize> ScatterUpdateTilingFunc(
    const OpTilingContext &ctx, ScatterUpdateTilingData &t)
{
    // ===== 获取形状信息 =====
    uint32_t totalRows  = static_cast<uint32_t>(ctx.inputs[0].shape[0]);  // M
    uint32_t rowSize    = static_cast<uint32_t>(ctx.inputs[0].shape[1]);  // N
    uint32_t updateRows = static_cast<uint32_t>(ctx.inputs[2].shape[0]);  // K
    uint32_t indicesDim = static_cast<uint32_t>(ctx.inputs[1].shape[1]);  // 通常是 1

    // ===== 获取核数（从属性或默认 24） =====
    uint32_t numCores = static_cast<uint32_t>(ctx.attrs.get<int64_t>("core_num", 24));

    // ===== 计算每个核处理的更新行数（向上取整） =====
    uint32_t updateBlockRows = (updateRows + numCores - 1) / numCores;

    // ===== 填充 Tiling 数据 =====
    t.totalRows       = totalRows;
    t.rowSize         = rowSize;
    t.updateRows      = updateRows;
    t.indicesDim      = indicesDim;
    t.updateBlockRows = updateBlockRows;
    t.numCores        = numCores;

    // 数据类型
    int64_t fp8 = ctx.attrs.get<int64_t>("fp8", 0);
    if (fp8) {
        t.dtypeKey = 1;
        t.dtypeSize = 1;
    } else {
        auto dtype = ctx.inputs[0].dtype;
        t.dtypeKey = (dtype == DType::F32) ? 0 : 2;
        t.dtypeSize = (dtype == DType::F32) ? 4 : 2;
    }

    std::vector<int64_t> sizes = {
        static_cast<int64_t>(updateBlockRows),  // 每个核处理的更新行数
        static_cast<int64_t>(rowSize)           // 每行大小
    };
    
    return {TileSize{"y", sizes}};
}

} // namespace mk::operators

MK_DEFINE_OP(scatter_update,
    mk::operators::ScatterUpdateTilingData,
    mk::operators::defineScatterUpdateSchema,
    mk::operators::ScatterUpdateTilingFunc,
    {
        "scatter_update",
        "scatter_update",
        "./operators/scatter_update/op_kernel/scatter_update.cpp",
        mk::TileOpTypeVector,
    });
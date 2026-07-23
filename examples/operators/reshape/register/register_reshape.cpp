#include "register_reshape.h"
#include "op_host/reshape_tiling.h"
#include "blade.h"

namespace mk::operators {

mk::SchemaBuilder defineReshapeSchema() {
    using namespace mk;
    auto op = schemaBuilder("reshape")
        .inputs("x")
        .outputs("y");

    // 输出 y 先用 placeholder，Tiling 中会通过 TileSize 指定实际形状
    op.output("y")
        .like(op.input("x"))
        .poolHint(MemoryPool::Recyclable)
        .shape({-1});  // -1 表示动态，由 Tiling 填充

    op.outputTile("y")
        .tileDims("n")
        .reads("x", { axismap::all() });

    return op;
}

std::vector<mk::TileSize> ReshapeTilingFunc(
    const OpTilingContext &ctx, ReshapeTilingData &t)
{
    const auto &xShape = ctx.inputs[0].shape;

    // 计算总元素数
    uint32_t totalElements = 1;
    for (auto dim : xShape) {
        totalElements *= static_cast<uint32_t>(dim);
    }

    // ===== 从 attrs 读取新的 shape =====
    // 用户传入: attrs.items["shape"] = {128, 128, 32}
    std::vector<int64_t> newShape = ctx.attrs.get<std::vector<int64_t>>("shape", {});

    if (newShape.empty()) {
        throw std::runtime_error("reshape: shape must be provided via attrs");
    }

    // 检查元素数量是否一致
    uint32_t newTotal = 1;
    for (auto dim : newShape) {
        newTotal *= static_cast<uint32_t>(dim);
    }
    if (newTotal != totalElements) {
        throw std::runtime_error("reshape: total elements must match");
    }

    // 填充 TilingData
    t.totalElements = totalElements;
    t.numDims = static_cast<uint32_t>(newShape.size());

    // 最多支持 8 维
    uint32_t dims[8] = {0};
    for (size_t i = 0; i < newShape.size() && i < 8; i++) {
        dims[i] = static_cast<uint32_t>(newShape[i]);
    }
    t.dim0 = dims[0];
    t.dim1 = dims[1];
    t.dim2 = dims[2];
    t.dim3 = dims[3];
    t.dim4 = dims[4];
    t.dim5 = dims[5];
    t.dim6 = dims[6];
    t.dim7 = dims[7];

    // 数据类型
    DType dtype = ctx.inputs[0].dtype;
    if (dtype == DType::F32) {
        t.dtypeKey = 1;
        t.dtypeSize = 4;
    } else if (dtype == DType::BF16 || dtype == DType::FP16) {
        t.dtypeKey = 2;
        t.dtypeSize = 2;
    } else {
        t.dtypeKey = 3;
        t.dtypeSize = 1;
    }
    t.numCores = 24;

    // ===== 返回 TileSize：输出形状 =====
    // 这里会覆盖 Schema 中的占位 shape
    return {TileSize{"y", newShape}};
}

} // namespace mk::operators

MK_DEFINE_OP(reshape,
    mk::operators::ReshapeTilingData,
    mk::operators::defineReshapeSchema,
    mk::operators::ReshapeTilingFunc,
    {
        "reshape",
        "reshape",
        "./operators/reshape/op_kernel/reshape.cpp",
        mk::TileOpTypeVector,
    });
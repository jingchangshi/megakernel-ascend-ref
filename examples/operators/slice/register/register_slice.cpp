#include "register_slice.h"
#include "op_host/slice_tiling.h"
#include "blade.h"

namespace mk::operators {

// ==================== Inplace Slice ====================
mk::SchemaBuilder defineInplaceSliceSchema() {
    using namespace mk;
    auto op = schemaBuilder("inplace_slice")
        .inputs("x", "offsets", "size")
        .outputs("y");

    op.output("y")
        .dtype(DType::BF16)
        .poolHint(MemoryPool::Recyclable)
        .shape({
            dim("x", 0),
            dim("x", 1) - 32
        });

    op.coarse();

    return op;
}

std::vector<mk::TileSize> InplaceSliceTilingFunc(
    const OpTilingContext &ctx,
    SliceTilingData &tilingData) {

    const auto &xShape = ctx.inputs[0].shape;
    uint32_t totalRows = static_cast<uint32_t>(xShape[0]);
    uint32_t xColStride = static_cast<uint32_t>(xShape[1]);

    uint32_t maxCore = 24;
    uint32_t numCore = (totalRows < maxCore) ? totalRows : maxCore;
    uint32_t blockRows = (totalRows + numCore - 1) / numCore;

    tilingData.totalRows = totalRows;
    tilingData.xColStride = xColStride;
    tilingData.blockRows = blockRows;

    return {TileSize{"y", std::vector<int64_t>{
        static_cast<int64_t>(blockRows),
        static_cast<int64_t>(128)
    }}};
}

// ==================== Contiguous Slice ====================
mk::SchemaBuilder defineContiguousSliceSchema() {
    using namespace mk;
    auto op = schemaBuilder("contiguous_slice")
        .inputs("x", "offsets", "size")
        .outputs("y");

    op.output("y")
        .dtype(DType::BF16)
        .poolHint(MemoryPool::Recyclable)
        .shape({
            dim("x", 0),
            dim("x", 1) - 128
        });

    op.coarse();

    return op;
}

std::vector<mk::TileSize> ContiguousSliceTilingFunc(
    const OpTilingContext &ctx,
    SliceTilingData &tilingData) {

    const auto &xShape = ctx.inputs[0].shape;
    uint32_t totalRows = static_cast<uint32_t>(xShape[0]);
    uint32_t xColStride = static_cast<uint32_t>(xShape[1]);

    uint32_t maxCore = 24;
    uint32_t numCore = (totalRows < maxCore) ? totalRows : maxCore;
    uint32_t blockRows = (totalRows + numCore - 1) / numCore;

    tilingData.totalRows = totalRows;
    tilingData.xColStride = xColStride;
    tilingData.blockRows = blockRows;

    return {TileSize{"y", std::vector<int64_t>{
        static_cast<int64_t>(blockRows),
        static_cast<int64_t>(32)
    }}};
}

} // namespace mk::operators

MK_DEFINE_OP(inplace_slice,
    mk::operators::SliceTilingData,
    mk::operators::defineInplaceSliceSchema,
    mk::operators::InplaceSliceTilingFunc,
    {
        "slice",
        "slice",
        "./operators/slice/op_kernel/slice.cpp",
        mk::TileOpTypeVector,
    });

MK_DEFINE_OP(contiguous_slice,
    mk::operators::SliceTilingData,
    mk::operators::defineContiguousSliceSchema,
    mk::operators::ContiguousSliceTilingFunc,
    {
        "slice",
        "slice",
        "./operators/slice/op_kernel/slice.cpp",
        mk::TileOpTypeVector,
    });
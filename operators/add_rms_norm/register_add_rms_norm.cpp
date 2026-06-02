#include "operators/add_rms_norm/register_add_rms_norm.h"
#include "operators/add_rms_norm/op_host/add_rms_norm_tiling.h"
#include "atrt/atrt.h"

#include <iostream>

namespace mk::operators {

mk::SchemaBuilder defineAddRmsNormSchema() {
    using namespace mk;
    // Schema declares only "y" as output to avoid multi-output tId/tCnt mismatch.
    // The kernel internally writes x (ios[4]) and rstd (ios[5]) too, but the
    // framework only creates tile nodes for declared outputs. With 1 output,
    // tId/tCnt match the kernel's expectations.
    // ios layout: [0]=x1, [1]=x2, [2]=gamma, [3]=y, [4]=x, [5]=rstd
    // io[4] and io[5] must be set to valid device buffers (scratch) after bindOpHandles.
    auto op = schemaBuilder("add_rms_norm").inputs("x1", "x2", "gamma").outputs("y","x","rstd");
    op.output("y").like(op.input("x1")).shape({dim("x1", 0), dim("x1", 1)}).poolHint(MemoryPool::Recyclable);
    op.output("x").like(op.input("x1")).shape({dim("x1", 0), dim("x1", 1)}).poolHint(MemoryPool::Recyclable);
    op.output("rstd").like(op.input("x1")).shape({dim("x1", 0), cst(1)}).poolHint(MemoryPool::Recyclable);
    op.outputTile("y")
        .tileDims("m", "n")
        .reads("x1", {axismap::dim("m"), axismap::all()})
        .reads("x2", {axismap::dim("m"), axismap::all()})
        .reads("gamma", {axismap::all()});
    op.outputTile("x")
        .tileDims("m", "n")
        .reads("x1", {axismap::dim("m"), axismap::all()})
        .reads("x2", {axismap::dim("m"), axismap::all()});
    op.outputTile("rstd")
        .tileDims("m", "n")
        .reads("x1", {axismap::dim("m"), axismap::all()})
        .reads("x2", {axismap::dim("m"), axismap::all()});

    return op;
}

std::vector<mk::TileSize> AddRmsNormTilingFunc(
    const OpTilingContext &ctx,
    AddRmsNormForwardTilingData &tilingData) {

    const auto &inputShape = ctx.inputs[0].shape;
    auto numToken = static_cast<uint32_t>(inputShape[0]);
    auto hiddenSize = static_cast<uint32_t>(inputShape[1]);

    TilingTensor xShape(2, {numToken, hiddenSize});
    TilingTensor gammaShape(1, {hiddenSize});

    const float epsilon = 1e-6f;
    uint32_t dType = 0;
    if (ctx.inputs[0].dtype == DType::BF16) {
        dType = 2;  // TENSOR_DTYPE_BF16
    } else if (ctx.inputs[0].dtype == DType::F32) {
        dType = 1;  // TENSOR_DTYPE_FLOAT
    }

    AddRmsNormForwardTilingData fullTiling;
    AddRmsNormTiling(xShape, gammaShape, epsilon, &tilingData, dType);

    return {
        TileSize{"y", std::vector<int64_t>{static_cast<int64_t>(tilingData.blockFactor), static_cast<int64_t>(tilingData.numCol)}},
        TileSize{"x", std::vector<int64_t>{static_cast<int64_t>(tilingData.blockFactor), static_cast<int64_t>(tilingData.numCol)}},
        TileSize{"rstd", std::vector<int64_t>{static_cast<int64_t>(tilingData.blockFactor), static_cast<int64_t>(1)}}
    };
}

} // namespace mk::operators

MK_DEFINE_OP(add_rms_norm,
    AddRmsNormForwardTilingData,
    mk::operators::defineAddRmsNormSchema,
    mk::operators::AddRmsNormTilingFunc,
    {
        "add_rms_norm", "add_rms_norm", "./operators/add_rms_norm/kernel/add_rms_norm.cpp", mk::TileOpTypeVector,
    }
);

#include "register_arg_max_v2.h"
#include "op_host/arg_max_v2_tiling.h"
#include "blade.h"

namespace mk::operators {

static uint32_t MapDType(mk::DType d) {
    switch (d) {
        case DType::FP16: return ARG_MAX_V2_DTYPE_FP16;
        case DType::F32:  return ARG_MAX_V2_DTYPE_FLOAT;
        case DType::BF16: return ARG_MAX_V2_DTYPE_BF16;
        default:          return ARG_MAX_V2_DTYPE_FLOAT;
    }
}

mk::SchemaBuilder defineArgMaxV2Schema() {
    using namespace mk;
    auto op = schemaBuilder("arg_max_v2")
                .inputs("logits", "workspace")
                .outputs("token_ids");

    op.output("token_ids")
        .like(op.input("logits"))
        .shape({ dim("logits", 0) })
        .dtype(DType::I32)
        .poolHint(MemoryPool::Recyclable);


    // 粗粒度依赖
    op.coarse();

    return op;
}

std::vector<mk::TileSize> ArgMaxV2TilingFunc(const OpTilingContext &ctx, ArgMaxV2OpArgs &tilingData) {
    const auto &logitsDesc = ctx.inputs[0];
    int64_t batch = logitsDesc.shape[0];
    int64_t vocabSize = logitsDesc.shape[1];

    constexpr uint64_t CORE_NUM = 24;
    constexpr uint64_t UB_SIZE = 256 * 1024;
    constexpr uint64_t VREG_SIZE = 64;

    uint64_t inputDtype = MapDType(logitsDesc.dtype);

    ArgMaxV2Status status = ComputeGroupReduceTiling(
        static_cast<uint64_t>(batch),
        static_cast<uint64_t>(vocabSize),
        inputDtype,
        CORE_NUM,
        UB_SIZE,
        VREG_SIZE,
        tilingData);

    if (status != ARG_MAX_V2_STATUS_OK) {
        throw std::runtime_error("ArgMaxV2 Tiling failed");
    }

    // Irregular TileSize：外层 vector 对应输出维度，内层 vector 列出每个 tile 的大小
    uint64_t realCoreNum = tilingData.realCoreNum;
    std::vector<std::vector<int64_t>> irregularSizes;
    std::vector<int64_t> mSizes;
    for (uint64_t i = 0; i < realCoreNum; i++) {
        mSizes.push_back(1);
    }
    irregularSizes.push_back(mSizes);

    std::vector<mk::TileSize> tileSizes;
    tileSizes.push_back(TileSize{"token_ids", irregularSizes});

    return tileSizes;
}

} // namespace mk::operators

MK_DEFINE_OP(arg_max_v2,
    ArgMaxV2OpArgs,
    mk::operators::defineArgMaxV2Schema,
    mk::operators::ArgMaxV2TilingFunc,
    {
        "tiled_arg_max_v2",
        "arg_max_v2",
        "./operators/arg_max_v2/kernel/arg_max_v2.cpp",
        mk::TileOpTypeVector,
    }
);
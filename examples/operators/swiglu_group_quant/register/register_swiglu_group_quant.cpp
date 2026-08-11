#include <algorithm>

#include "register_swiglu_group_quant.h"
#include "op_host/swiglu_group_quant_tiling.h"
#include "blade.h"

namespace mk::operators {

mk::SchemaBuilder defineSwigluGroupQuantSchema() {
    using namespace mk;
    int dim1 = 4;
    int dim2 = 2;
    auto op = schemaBuilder("swiglu_group_quant")
        .inputs("x")
        .outputs("y", "yScale", "yOrigin");
    op.output("y").shape({dim("x", 0), dim("x", 1) / 2}).dtype(DType::FP8_E4M3).poolHint(MemoryPool::Recyclable);
    op.output("yScale").shape({dim("x", 0), dim("x", 1) / 2 / 32, cst(dim2)}).dtype(DType::FP8_E8M0).poolHint(MemoryPool::Recyclable);
    op.output("yOrigin").like(op.input("x")).shape({dim("x", 0), dim("x", 1) / 2}).dtype(DType::BF16).poolHint(MemoryPool::Recyclable);
    op.coarse();
    return op;
}

std::vector<mk::TileSize> SwigluGroupQuantTilingFunc(
    const OpTilingContext &ctx,
    SwigluGroupQuantOpArgs &tilingData) {

    const auto &inputShape = ctx.inputs[0].shape;
    int64_t row = static_cast<int64_t>(inputShape[0]);
    int64_t col = static_cast<int64_t>(inputShape[1]);

    int64_t hasWeight = ctx.attrs.get<int64_t>("hasWeight", 0);
    int64_t ubSize = ctx.attrs.get<int64_t>("ubSize", 253952);
    int64_t quantMode = ctx.attrs.get<int64_t>("quantMode", 1);
    int64_t coreNum = ctx.attrs.get<int64_t>("coreNum", std::min(row, static_cast<int64_t>(56)));
    float clampLimit = static_cast<float>(ctx.attrs.get<double>("clampLimit", 0.0));

    // float clampLimit = 0.0;
    tilingData = DoOpTiling(row, col, hasWeight, clampLimit, ubSize, quantMode, coreNum);

    std::vector<std::vector<int64_t>> splitsByDimMN, splitsByDimMKE;
    std::vector<int64_t> mSplits, nSplits, kSplits, eSplits;
    int64_t dim2 = 2;
    int64_t k = col / 2 / 32;
    int64_t e = dim2;
    std::cout<< "tilingData.tailRowFactorOfFormerBlock : " << tilingData.tailRowFactorOfFormerBlock << "tilingData.tailRowFactorOfTailBlock : " << tilingData.tailRowFactorOfTailBlock << "tilingData.splitD : " << tilingData.splitD << std::endl;
    for (uint32_t i = 0; i < tilingData.coreNum - 1; i++) {
        mSplits.push_back(static_cast<int64_t>(tilingData.tailRowFactorOfFormerBlock));
        nSplits.push_back(tilingData.splitD);
        kSplits.push_back(k);
        eSplits.push_back(e);
    }
    mSplits.push_back(static_cast<int64_t>(tilingData.tailRowFactorOfTailBlock));
    nSplits.push_back(tilingData.splitD);
    kSplits.push_back(k);
    eSplits.push_back(e);

    splitsByDimMN.push_back(mSplits);
    splitsByDimMN.push_back(nSplits);
    splitsByDimMKE.push_back(mSplits);
    splitsByDimMKE.push_back(kSplits);
    splitsByDimMKE.push_back(eSplits);
    std::vector<TileSize>tiles;

    tiles.push_back(mk::TileSize{"y", splitsByDimMN});
    tiles.push_back(mk::TileSize{"yScale", splitsByDimMKE});
    tiles.push_back(mk::TileSize{"yOrigin", splitsByDimMN});
    return tiles;
}

} // namespace mk::operators

MK_DEFINE_OP(swiglu_group_quant,
    mk::operators::SwigluGroupQuantOpArgs,
    mk::operators::defineSwigluGroupQuantSchema,
    mk::operators::SwigluGroupQuantTilingFunc,
    {
        "swiglu_group_quant", "swiglu_group_quant", "./operators/swiglu_group_quant/kernel/swiglu_group_quant.cpp", mk::TileOpTypeVector,
    }
);

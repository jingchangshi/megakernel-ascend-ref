#include "operators/rope/register_rope.h"
#include "op_host/rope_tiling.h"
#include "atrt/atrt.h"

namespace mk::operators {

mk::SchemaBuilder defineRopeSchema() {
    using namespace mk;
    auto op = schemaBuilder("rope").inputs("position", "query", "key", "cosSinCache").outputs("queryOut", "keyOut");
    op.output("queryOut").shapeLike(op.input("query"));
    op.output("keyOut").shapeLike(op.input("key"));
    op.outputTile("queryOut")
        .tileDims("s", "h", "d")
        .reads("query", {axismap::dim("s"), axismap::all(), axismap::dim("d")})
        .reads("key", {axismap::dim("s"), axismap::all(), axismap::dim("d")})
        .reads("position", {axismap::dim("s")})
        .reads("cosSinCache", {axismap::all(), axismap::dim("d")});
    op.outputTile("keyOut")
        .tileDims("s", "h", "d")
        .reads("key", {axismap::dim("s"), axismap::all(), axismap::dim("d")})
        .reads("position", {axismap::dim("s")})
        .reads("cosSinCache", {axismap::all(), axismap::dim("d")});
    return op;
}

std::vector<mk::TileSize> RopeTilingFunc(
    const OpTilingContext &ctx,
    RopeOpArgs &tilingData) {

    int64_t dtypeAttr = ctx.attrs.get<int64_t>("dtype", 1);
    uint64_t dataType = static_cast<uint64_t>(dtypeAttr);
    int32_t numTokens = ctx.inputs[1].shape[0];
    uint32_t tileNum = numTokens;
    int32_t numHeads = ctx.inputs[1].shape[1];
    int32_t kvHeads = ctx.inputs[2].shape[1];
    int32_t headDim = ctx.inputs[1].shape[2];
    int32_t rotaryDim = ctx.inputs[3].shape[1];
    int32_t qStride = numHeads * headDim;
    int32_t kStride = kvHeads * headDim;
    bool isNeoxStyle = true;

    std::vector<uint64_t> cosSinCacheShape{(uint64_t)numTokens, (uint64_t)rotaryDim};
    std::vector<uint64_t> queryOutShape{(uint64_t)numTokens, (uint64_t)numHeads * (uint64_t)headDim};

    TilingRopeWithSinCosCache(numHeads, kvHeads, headDim, qStride, kStride, isNeoxStyle, {},
        queryOutShape, cosSinCacheShape, dataType, tileNum, tilingData);

    tilingData.dataType = dataType;

    return {
        TileSize{"queryOut", std::vector<int64_t>{static_cast<int64_t>(numTokens / tileNum), static_cast<int64_t>(numHeads), static_cast<int64_t>(headDim)}},
        TileSize{"keyOut", std::vector<int64_t>{static_cast<int64_t>(numTokens / tileNum), static_cast<int64_t>(kvHeads), static_cast<int64_t>(headDim)}}
    };
}

} // namespace mk::operators

MK_DEFINE_OP(rope,
    mk::operators::RopeOpArgs,
    mk::operators::defineRopeSchema,
    mk::operators::RopeTilingFunc,
    {
        "rope_with_sin_cos_cache", "rope", "./operators/rope/kernel/rope.cpp", mk::TileOpTypeVector,
    }
);

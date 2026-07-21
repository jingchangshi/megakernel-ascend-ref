#include "op_registry_private.h"
#include "../tiling/affine_utils_private.h"

extern "C" {__attribute__((weak)) void *__dso_handle = nullptr;}

namespace mk {

std::vector<int64_t> defaultTilingSizes(const OpTilingContext &ctx)
{
    auto tileSizes = ctx.attrs.get<std::vector<int64_t>>("tileSizes", {});
    if (!tileSizes.empty()) {
        return tileSizes;
    }
    if (ctx.outputs.empty()) {
        return {};
    }
    size_t rank = 0;
    for (const auto &output : ctx.outputs) {
        rank = std::max(rank, output.shape.size());
    }
    return defaultTileSizesForRank(rank);
}

void OpRegistry::registerEntry(std::string key, OpRegistryEntry entry)
{
    mapKey_[std::move(key)] = std::move(entry);
    ++version_;
}

const OpRegistryEntry *OpRegistry::find(const std::string &key) const
{
    auto it = mapKey_.find(key);
    if (it == mapKey_.end())
        return nullptr;
    return &it->second;
}

void OpRegistry::registerTritonTileInfo(InternalOpTilingResult &tilingResult,
                                        std::vector<std::vector<TileSpan>> &tileSpan)
{
    tilingResult_ = std::move(tilingResult);
    tileSpan_ = std::move(tileSpan);
}

std::optional<InternalOpTilingResult> OpRegistry::getTilingRsult()
{
    return tilingResult_;
}

std::vector<std::vector<TileSpan>> OpRegistry::getTileSpan()
{
    return tileSpan_;
}

mk::GraphBuilder &OpRegistry::getGrappBuilder()
{
    return graphBuilder_;
}

void OpRegistry::setTritonFlag(bool flag)
{
    isTritonFlag_ = flag;
}

bool OpRegistry::isTritonFlag()
{
    return isTritonFlag_;
}

void OpRegistry::setOpType(std::string opType)
{
    opType_ = opType;
}

std::string OpRegistry::getOpType()
{
    return opType_;
}

std::optional<InternalOpTilingResult> OpRegistry::getOpTiling(const std::string &opType) const {
    auto it = opTilingMap_.find(opType);
    if (it == opTilingMap_.end())
        return std::nullopt;
    return it->second;
}

void OpRegistry::registerOpTiling(std::string opType, InternalOpTilingResult tilingResult)
{
    opTilingMap_[std::move(opType)] = std::move(tilingResult);
}

OpRegistry &globalOpRegistry()
{
    static OpRegistry reg;
    return reg;
}

} // namespace mk

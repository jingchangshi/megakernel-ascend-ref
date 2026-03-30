#include "registry/op_registry_private.h"
#include "tiling/affine_utils_private.h"

namespace mk {

std::vector<int64_t> defaultTilingSizes(
    const OpTilingContext &ctx) {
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

void OpRegistry::registerEntry(std::string key, OpRegistryEntry entry) {
    mapKey_[std::move(key)] = std::move(entry);
    ++version_;
}

const OpRegistryEntry *OpRegistry::find(const std::string &key) const {
    auto it = mapKey_.find(key);
    if (it == mapKey_.end())
        return nullptr;
    return &it->second;
}

OpRegistry &globalOpRegistry() {
    static OpRegistry reg;
    return reg;
}

} // namespace mk

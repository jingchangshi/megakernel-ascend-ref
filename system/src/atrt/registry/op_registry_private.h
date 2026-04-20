#pragma once

#include <functional>
#include <string>
#include <unordered_map>
#include <utility>

#include "atrt/registry/op_builder.h"
#include "atrt/runtime/launch_plan.h"

namespace mk {

struct InternalOpTilingResult {
    std::vector<TileSize> tileSizes;
    OpHandle opHandle;
};

using InternalOpTilingFn = std::function<InternalOpTilingResult(const OpTilingContext &)>;

struct OpRegistryEntry {
    std::string category;
    std::string tileOpLibraryPath;
    std::string tileOpFunction;
    std::string tileOpSourcePath;
    int tileOpType{TileOpTypeCube};
    InternalOpTilingFn tilingFunc;
};

class OpRegistry {
public:
    const OpRegistryEntry *find(const std::string &type) const;
    void registerEntry(std::string key, OpRegistryEntry entry);
    uint64_t version() const { return version_; }

private:
    std::unordered_map<std::string, OpRegistryEntry> mapKey_;
    uint64_t version_{0};
};

OpRegistry &globalOpRegistry();

} // namespace mk

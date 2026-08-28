#pragma once

#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <optional>

#include "utils.h"
#include "registry/op_builder.h"
#include "launch_plan/launch_plan.h"
#include "../tiling/tile_partition_private.h"

namespace mk {

struct InternalOpTilingResult {
    std::vector<TileSize> tileSizes;
    OpHandle opHandle;
};

using InternalOpTilingFn = std::function<InternalOpTilingResult(const OpTilingContext &)>;

struct OpRegistryEntry {
    std::string category;
    std::string tileOpFunction;
    std::string tileOpObjectName;
    std::string tileOpSourcePath;
    // int tileOpType{TileOpTypeCube};
    MK_KernelType tileOpType{MK_KernelType::CUBE};
    bool staticFusion{false};
    InternalOpTilingFn tilingFunc;
};

class OpRegistry {
public:
    const OpRegistryEntry *find(const std::string &type) const;
    void registerEntry(std::string key, OpRegistryEntry entry);
    void registerTritonTileInfo(InternalOpTilingResult &tilingResult,
        std::vector<std::vector<TileSpan>> &tileSpan);
    std::optional<InternalOpTilingResult> getTilingRsult();
    std::vector<std::vector<TileSpan>> getTileSpan();
    mk::GraphBuilder &getGrappBuilder();

    std::optional<InternalOpTilingResult> getOpTiling(const std::string &opType) const;
    void registerOpTiling(std::string opType, InternalOpTilingResult tilingResult);
    
    void setTritonFlag(bool flag);
    bool isTritonFlag();
    void setOpType(std::string opType);
    std::string getOpType();
    uint64_t version() const { return version_; }

private:
    std::unordered_map<std::string, OpRegistryEntry> mapKey_;
    InternalOpTilingResult tilingResult_;
    std::vector<std::vector<TileSpan>> tileSpan_;
    mk::GraphBuilder graphBuilder_;
    bool isTritonFlag_ = false;
    std::string opType_;
    uint64_t version_{0};

    std::unordered_map<std::string, InternalOpTilingResult> opTilingMap_;

};

OpRegistry &globalOpRegistry();

} // namespace mk

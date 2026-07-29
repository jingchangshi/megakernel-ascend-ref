#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "fusion/kernel_fusion.h"
#include "graph/graph.h"

namespace mk {

struct StaticFusionArtifact {
    std::string fusedType;
    std::string objectFile;
    KernelFusionResult fusionResult;
};

class StaticFusionKernelCache {
public:
    StaticFusionArtifact getOrCompile(
        const OpGraph &g,
        const std::vector<int> &opIds,
        const std::vector<int> &externalOutputs,
        const std::vector<size_t> &tilingDataSizes,
        uint32_t numCores,
        uint32_t fusedTileCount,
        KernelFusionResult fusionResult);

private:
    std::unordered_map<std::string, StaticFusionArtifact> cache_;
};

std::string buildBaseFusedType(const OpGraph &g, const std::vector<int> &opIds);

} // namespace mk
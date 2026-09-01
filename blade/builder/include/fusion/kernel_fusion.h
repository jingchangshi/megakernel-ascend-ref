#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "graph/graph.h"
#include "launch_plan/launch_plan.h"

namespace mk {

struct KernelFusionOptions {
    uint32_t numCores{24};
};

struct FusedIoLayout {
    std::vector<uint32_t> ioOffsets;
    uint32_t scoreboardSlot{0};
    uint32_t scoreboardTargetSlot{0};
    uint32_t rowPtrSlot{0};
    uint32_t colIdxSlot{0};
    uint32_t totalSlots{0};
    uint32_t innerTotalTiles{0};
    uint32_t workerTileCount{0};
    std::vector<int32_t> scoreboardInit;
    std::vector<int32_t> scoreboardTargetData;
    std::vector<uint32_t> rowPtrData;
    std::vector<uint32_t> colIdxData;
    MK_KernelType fusedOpType{MK_KernelType::CUBE};
};

struct KernelFusionResult {
    std::string source;
    std::vector<std::string> sourcePaths;
    std::vector<std::string> objectPaths;
    FusedIoLayout ioLayout;
};

KernelFusionResult generateFusedKernel(
    const OpGraph &originalGraph,
    const LaunchPlan<> &originalPlan,
    const std::vector<int> &opIds,
    uint32_t externalOutputCount = 0,
    const std::vector<size_t> &tilingDataSizes = {},
    const KernelFusionOptions &opts = {});

} // namespace mk

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "atrt/graph/graph.h"
#include "atrt/runtime/launch_plan.h"

namespace mk {

struct KernelFusionOptions {
    uint32_t numCores{24};
};

struct FusedIoLayout {
    std::vector<uint32_t> ioOffsets;
    uint32_t scoreboardSlot{0};    // io slot for local scoreboard
    uint32_t totalSlots{0};
    uint32_t innerTotalTiles{0};   // scoreboard buffer size (int32_t count)
    std::vector<int32_t> scoreboardInit; // initial indegree values for host memcpy
};

struct KernelFusionResult {
    std::string source;
    std::vector<std::string> sourcePaths;
    FusedIoLayout ioLayout;
};

KernelFusionResult generateFusedKernel(
    const OpGraph &originalGraph,
    const LaunchPlan<> &originalPlan,
    const std::vector<int> &opIds,
    const KernelFusionOptions &opts = {});

} // namespace mk

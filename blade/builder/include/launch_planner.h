#pragma once

#include <type_traits>
#include <utility>

#include "graph_cache.h"
#include "graph/graph.h"
#include "launch_plan/launch_plan.h"

namespace mk {

struct CompileOptions {
    bool enableCache{true};
    bool enableOpOpt{true};
    bool enableTileOpt{true};
    bool staticScheduling{false};  // Complete AICore wait/notify metadata; no AICPU ready gate.
    std::string mega_kernel_home;  // Output directory for operator .o files (e.g. /path/to/megakernel/output)
};

class LaunchPlanner {
public:
    explicit LaunchPlanner(GraphCache *cache = nullptr);

    template <class Ctx = CbCtxBase>
    LaunchPlan<Ctx> buildLaunchPlan(OpGraph g, const CompileOptions &opts = {}) {
        static_assert(std::is_base_of_v<CbCtxBase, Ctx>, "Ctx must derive from CbCtxBase");
        static_assert(std::is_trivially_copyable_v<Ctx>, "Ctx must be trivially copyable");
        LaunchPlan<> plan = buildLaunchPlanBase(std::move(g), opts);
        if constexpr (std::is_same_v<Ctx, CbCtxBase>) {
            return LaunchPlan<Ctx>(std::move(plan));
        } else {
            LaunchPlan<Ctx> typed;
            typed.tileGraph = std::move(plan.tileGraph);
            typed.memoryPlan = std::move(plan.memoryPlan);
            typed.opHandles = std::move(plan.opHandles);
            typed.tileOpIoByOp = std::move(plan.tileOpIoByOp);
            typed.tensorIdByName = std::move(plan.tensorIdByName);
            typed.externalAddrs = std::move(plan.externalAddrs);
            typed.serializedCbCtx = std::move(plan.serializedCbCtx);
            typed.serializedCtxIsTyped = false;
            typed.bindCtxFromSerializedCbCtx();
            return typed;
        }
    }

private:
    GraphCache *cache_{nullptr};
    LaunchPlan<> buildLaunchPlanBase(OpGraph g, const CompileOptions &opts);
};

} // namespace mk

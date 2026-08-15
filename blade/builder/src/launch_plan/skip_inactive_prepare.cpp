// Host-side implementation of SkipInactiveCtx::prepare().
// This file is compiled into:
//   - libbuildGraph.so  (blade/builder/python/CMakeLists.txt) — used by the
//     blockrt Python path (glm5 via ascendmk_rt → Session::build).
//   - mega_pybind / qwen3_30B_mk  (examples/models/qwen3-30B/CMakeLists.txt)
//     — used by the qwen3-30B Python path (mega_pybind → Qwen3Model::build).
// The device-side callback logic lives in
// examples/callbacks/skip_inactive_callback/skip_inactive_callback.cpp.
//
// Include path: use the subdirectory-prefixed form so this file compiles in
// both build contexts.  buildGraph has both examples/callbacks and
// examples/callbacks/skip_inactive_callback on its include path; the qwen3
// pybind targets only have examples/callbacks.

#include "skip_inactive_callback/skip_inactive_callback.h"

#include <vector>

#include "launch_plan/launch_plan.h"  // CbCtxPrepareContext, OpHandle

namespace mk::callbacks {

void SkipInactiveCtx::prepare(CbCtxPrepareContext &pctx) {
    // Extract per-op groupList device addresses from the plan's opHandles.
    // For each tiled_grouped_matmul_up_gate op, io[2] is the groupList input
    // (the cumsum output of moe_compute_expert_tokens).  We store these
    // addresses into the plan's opaque storage buffer and point groupListAddrs
    // at it, so the callback can look up each op's groupList by opId without
    // any manual model-side ctx setup.
    const auto &opHandles = pctx.opHandles;
    auto &storage = pctx.storage;

    mk_err("[skip_inactive.prepare] BEGIN opHandles.size=%zu ctx.opCount=%u ctx.numExperts=%u ctx.skipSteps=%u",
           opHandles.size(), opCount, numExperts, skipSteps);

    storage.assign(opHandles.size() * sizeof(uint64_t), 0);
    auto *addrs = reinterpret_cast<uint64_t *>(storage.data());
    uint32_t moeOpCount = 0;
    for (size_t opId = 0; opId < opHandles.size(); ++opId) {
        const char *opType = opTypeAt(static_cast<uint32_t>(opId));
        bool isUpGate = opTypeIs(static_cast<uint32_t>(opId), "tiled_grouped_matmul_up_gate");
        bool isUpGateW4A8 = opTypeIs(static_cast<uint32_t>(opId), "tiled_grouped_matmul_gateup_w4a8");
        if (isUpGate || isUpGateW4A8) {
            addrs[opId] = reinterpret_cast<uint64_t>(opHandles[opId].io[2]);
            mk_err("[skip_inactive.prepare] opId=%zu type=%s kernel=%s io[2]=0x%016llx → addrs[%zu]=0x%016llx",
                   opId, opType, opHandles[opId].kernelName,
                   static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(opHandles[opId].io[2])),
                   opId, static_cast<unsigned long long>(addrs[opId]));
            ++moeOpCount;
        }
    }
    groupListAddrs = addrs;
    mk_err("[skip_inactive.prepare] END moeOpCount=%u groupListAddrs=%p storage.size=%zu",
           moeOpCount, static_cast<const void *>(groupListAddrs), storage.size());
}

} // namespace mk::callbacks

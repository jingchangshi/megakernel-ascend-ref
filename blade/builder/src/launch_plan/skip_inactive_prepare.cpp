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
#include <algorithm>
#include <limits>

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

    mk_debug("[skip_inactive.prepare] BEGIN opHandles.size=%zu ctx.opCount=%u ctx.numExperts=%u ctx.skipSteps=%u",
           opHandles.size(), opCount, numExperts, skipSteps);

    const size_t count = opHandles.size();
    size_t cursor = 0;
    auto reserve = [&](size_t bytes, size_t alignment) {
        cursor = (cursor + alignment - 1) & ~(alignment - 1);
        const size_t offset = cursor;
        cursor += bytes;
        return offset;
    };
    const size_t groupListOffset = reserve(count * sizeof(uint64_t), alignof(uint64_t));
    const size_t activeExpertOffset = reserve(count * sizeof(uint64_t), alignof(uint64_t));
    const size_t gmmByProducerOffset = reserve(count * sizeof(uint32_t), alignof(uint32_t));
    const size_t producerParticipatesOffset = reserve(count * sizeof(uint8_t), alignof(uint8_t));
    storage.assign(cursor, 0);

    auto *addrs = reinterpret_cast<uint64_t *>(storage.data() + groupListOffset);
    auto *activeAddrs = reinterpret_cast<uint64_t *>(storage.data() + activeExpertOffset);
    auto *gmmForProducer = reinterpret_cast<uint32_t *>(storage.data() + gmmByProducerOffset);
    auto *producerParticipatesData = reinterpret_cast<uint8_t *>(
        storage.data() + producerParticipatesOffset);
    std::fill(gmmForProducer, gmmForProducer + count, std::numeric_limits<uint32_t>::max());
    uint32_t moeOpCount = 0;
    for (size_t opId = 0; opId < opHandles.size(); ++opId) {
        const char *opType = opTypeAt(static_cast<uint32_t>(opId));
        bool isUpGate = opTypeIs(static_cast<uint32_t>(opId), "tiled_grouped_matmul_up_gate");
        bool isUpGateW4A8 = opTypeIs(static_cast<uint32_t>(opId), "tiled_grouped_matmul_gateup_w4a8");
        if (isUpGate || isUpGateW4A8) {
            addrs[opId] = reinterpret_cast<uint64_t>(opHandles[opId].io[2]);
            if (isUpGateW4A8) {
                activeAddrs[opId] = reinterpret_cast<uint64_t>(opHandles[opId].io[5]);
            }
            mk_debug("[skip_inactive.prepare] opId=%zu type=%s kernel=%s io[2]=0x%016llx → addrs[%zu]=0x%016llx",
                   opId, opType, opHandles[opId].kernelName,
                   static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(opHandles[opId].io[2])),
                   opId, static_cast<unsigned long long>(addrs[opId]));
            ++moeOpCount;
        }
    }

    // Join the three single-tile producers used by active-expert dispatch:
    //   init-routing.output X == gmm.X
    //   cumsum.output == gmm.groupList
    //   compact.output == gmm.activeExperts
    // Search only preceding ops and keep the nearest match, which avoids
    // picking an earlier layer when recyclable buffers reuse an address.
    for (size_t gmmOp = 0; gmmOp < count; ++gmmOp) {
        if (!opTypeIs(static_cast<uint32_t>(gmmOp), "tiled_grouped_matmul_gateup_w4a8")) {
            continue;
        }
        const auto x = opHandles[gmmOp].io[0];
        const auto groupList = opHandles[gmmOp].io[2];
        const auto activeExperts = opHandles[gmmOp].io[5];
        uint32_t initRoutingOp = std::numeric_limits<uint32_t>::max();
        uint32_t cumsumOp = std::numeric_limits<uint32_t>::max();
        uint32_t compactOp = std::numeric_limits<uint32_t>::max();

        for (size_t producer = 0; producer < gmmOp; ++producer) {
            const uint32_t producerOp = static_cast<uint32_t>(producer);
            if (ops[producerOp].totalTiles != 1) {
                continue;
            }
            const bool isInitRouting =
                opTypeIs(producerOp, "moe_init_routing") ||
                opTypeIs(producerOp, "moe_init_routing_v3");
            if (isInitRouting && opHandles[producer].io[4] == x) {
                initRoutingOp = producerOp;
            } else if (opTypeIs(producerOp, "cumsum") &&
                opHandles[producer].io[1] == groupList) {
                cumsumOp = producerOp;
            } else if (opTypeIs(producerOp, "compact_active_experts") &&
                       opHandles[producer].io[1] == activeExperts) {
                compactOp = producerOp;
            }
        }

        const uint32_t invalid = std::numeric_limits<uint32_t>::max();
        if (initRoutingOp == invalid || cumsumOp == invalid || compactOp == invalid ||
            gmmForProducer[initRoutingOp] != invalid ||
            gmmForProducer[cumsumOp] != invalid ||
            gmmForProducer[compactOp] != invalid) {
            mk_debug("[skip_inactive.prepare] active dispatch disabled gmm=%zu init=%u cumsum=%u compact=%u",
                   gmmOp, initRoutingOp, cumsumOp, compactOp);
            continue;
        }

        gmmForProducer[initRoutingOp] = static_cast<uint32_t>(gmmOp);
        gmmForProducer[cumsumOp] = static_cast<uint32_t>(gmmOp);
        gmmForProducer[compactOp] = static_cast<uint32_t>(gmmOp);
        producerParticipatesData[initRoutingOp] = 1;
        producerParticipatesData[cumsumOp] = 1;
        producerParticipatesData[compactOp] = 1;

        mk_debug("[skip_inactive.prepare] active dispatch gmm=%zu init=%u cumsum=%u compact=%u",
               gmmOp, initRoutingOp, cumsumOp, compactOp);
    }
    groupListAddrs = addrs;
    activeExpertAddrs = activeAddrs;
    gmmByProducer = gmmForProducer;
    producerParticipates = producerParticipatesData;
    mk_debug("[skip_inactive.prepare] END moeOpCount=%u groupListAddrs=%p storage.size=%zu",
           moeOpCount, static_cast<const void *>(groupListAddrs), storage.size());
}

} // namespace mk::callbacks

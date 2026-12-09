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
    const size_t activeExpertOffset = reserve(count * sizeof(uint64_t), alignof(uint64_t));
    const size_t gmmByProducerOffset = reserve(count * sizeof(uint32_t), alignof(uint32_t));
    storage.assign(cursor, 0);

    auto *activeAddrs = reinterpret_cast<uint64_t *>(storage.data() + activeExpertOffset);
    auto *gmmForProducer = reinterpret_cast<uint32_t *>(storage.data() + gmmByProducerOffset);
    std::fill(gmmForProducer, gmmForProducer + count, std::numeric_limits<uint32_t>::max());
    auto isGateupOp = [&](uint32_t opId) {
        return opTypeIs(opId, "tiled_grouped_matmul_gateup_w4a8") ||
               opTypeIs(opId, "tiled_grouped_matmul_gateup_swiglu_w4a8");
    };
    uint32_t moeOpCount = 0;
    for (size_t opId = 0; opId < opHandles.size(); ++opId) {
        bool isUpGateW4A8 = isGateupOp(static_cast<uint32_t>(opId));
        if (isUpGateW4A8) {
            activeAddrs[opId] = reinterpret_cast<uint64_t>(opHandles[opId].io[5]);
            ++moeOpCount;
        }
    }

    // Dispatch after init-routing completes. Both the cumulative group list
    // and active list are emitted by its sort/count ancestor, so this single
    // transitive dependency guarantees all three GMM inputs are ready. Do not
    // intercept sort/count itself: it must retain its ordinary edge to
    // init-routing.
    // Search only preceding ops and keep the nearest match, which avoids
    // picking an earlier layer when recyclable buffers reuse an address.
    for (size_t gmmOp = 0; gmmOp < count; ++gmmOp) {
        if (!isGateupOp(static_cast<uint32_t>(gmmOp))) {
            continue;
        }
        const auto x = opHandles[gmmOp].io[0];
        const auto groupList = opHandles[gmmOp].io[2];
        const auto activeExperts = opHandles[gmmOp].io[5];
        uint32_t initRoutingOp = std::numeric_limits<uint32_t>::max();
        uint32_t groupListProducerOp = std::numeric_limits<uint32_t>::max();

        for (size_t producer = 0; producer < gmmOp; ++producer) {
            const uint32_t producerOp = static_cast<uint32_t>(producer);
            if (ops[producerOp].totalTiles == 0) {
                continue;
            }
            const bool isInitRouting =
                opTypeIs(producerOp, "moe_init_routing") ||
                opTypeIs(producerOp, "moe_init_routing_v3");
            if (isInitRouting && opHandles[producer].io[4] == x) {
                initRoutingOp = producerOp;
            } else if (opTypeIs(producerOp, "moe_sort_expertidx_and_token_count") &&
                opHandles[producer].io[3] == groupList) {
                groupListProducerOp = producerOp;
            }
        }

        const uint32_t invalid = std::numeric_limits<uint32_t>::max();
        if (initRoutingOp == invalid || groupListProducerOp == invalid || activeExperts == nullptr ||
            gmmForProducer[initRoutingOp] != invalid) {
            mk_debug("[skip_inactive.prepare] active dispatch disabled gmm=%zu init=%u groupListProducer=%u",
                   gmmOp, initRoutingOp, groupListProducerOp);
            continue;
        }

        const uint32_t downOp = static_cast<uint32_t>(gmmOp) + skipSteps;
        if (skipSteps == 0 || downOp >= count ||
            !opTypeIs(downOp, "tiled_grouped_matmul_down_w4a8") ||
            (opTypeIs(static_cast<uint32_t>(gmmOp), "tiled_grouped_matmul_gateup_swiglu_w4a8") &&
             skipSteps != 1)) {
            mk_err("[skip_inactive.prepare] invalid skipSteps=%u for gmm=%zu (opCount=%zu)",
                   skipSteps, gmmOp, count);
            continue;
        }

        gmmForProducer[initRoutingOp] = static_cast<uint32_t>(gmmOp);

        mk_debug("[skip_inactive.prepare] active dispatch gmm=%zu init=%u groupListProducer=%u",
               gmmOp, initRoutingOp, groupListProducerOp);
    }
    activeExpertAddrs = activeAddrs;
    gmmByProducer = gmmForProducer;
    mk_debug("[skip_inactive.prepare] END moeOpCount=%u storage.size=%zu",
           moeOpCount, storage.size());
}

} // namespace mk::callbacks

#include "skip_inactive_callback.h"

// NOTE: SkipInactiveCtx::prepare() is implemented in
// blade/builder/src/launch_plan/skip_inactive_prepare.cpp (host-side),
// because it runs on the host during syncSerializedCbCtx() and must be
// compiled into libbuildGraph.so (x86), not the aarch64 callback .so.

namespace {
void propagateInactiveExperts(
    mk::callbacks::SkipInactiveCtx &ctx,
    uint32_t gmmOpId,
    uint32_t inactiveExperts) {
    if (inactiveExperts == 0 || ctx.numExperts == 0) {
        return;
    }
    const uint32_t moeDownOp = gmmOpId + ctx.skipSteps;
    if (moeDownOp >= ctx.opCount) {
        mk_err("[compact_active] invalid downstream op: gmm=%u skipSteps=%u opCount=%u",
               gmmOpId, ctx.skipSteps, ctx.opCount);
        return;
    }

    const uint32_t downTilesPerExpert =
        ctx.ops[moeDownOp].totalTiles / ctx.numExperts;
    const int32_t completedDownTiles = static_cast<int32_t>(
        inactiveExperts * downTilesPerExpert);
    const uint32_t downTile0Index = ctx.ops[moeDownOp].baseIndex;
    const auto &downTile0 = ctx.tiles[downTile0Index];
    const auto *tos = ctx.edges + downTile0.offset;
    for (uint32_t i = 0; i < downTile0.count; ++i) {
        atomic_add(ctx.scoreboardProgress + tos[i], completedDownTiles);
    }
}

struct SkipInactivePolicy {
    static bool postTileComplete(
        mk::callbacks::SkipInactiveCtx &ctx,
        int producerOpId,
        const std::vector<int> &tileIds,
        std::vector<uint32_t> &readyTiles) {
        if (producerOpId < 0 || static_cast<uint32_t>(producerOpId) >= ctx.opCount ||
            !ctx.gmmByProducer || !ctx.activeExpertAddrs ||
            !ctx.producerTileReadyCount) {
            return false;
        }

        const uint32_t producer = static_cast<uint32_t>(producerOpId);
        const uint32_t gmmOpId = ctx.gmmByProducer[producer];
        if (gmmOpId == UINT32_MAX || gmmOpId >= ctx.opCount) {
            return false;
        }

        // Completion callbacks can contain any subset of a producer's tiles
        // and can arrive concurrently from multiple AICPU threads.  Consume
        // every static fanout, but count the producer as ready only after all
        // of its tiles have completed.
        const uint32_t totalTiles = ctx.ops[producer].totalTiles;
        if (totalTiles == 0 || tileIds.empty()) {
            return true;
        }
        const uint32_t completedTiles = __atomic_add_fetch(
            ctx.producerTileReadyCount + producer,
            static_cast<uint32_t>(tileIds.size()), __ATOMIC_ACQ_REL);
        if (completedTiles < totalTiles) {
            return true;
        }
        if (completedTiles > totalTiles) {
            mk_err("[compact_active] producer tile completion overflow producer=%u completed=%u total=%u",
                   producer, completedTiles, totalTiles);
            __atomic_store_n(
                ctx.producerTileReadyCount + producer, 0, __ATOMIC_RELEASE);
            return true;
        }
        __atomic_store_n(
            ctx.producerTileReadyCount + producer, 0, __ATOMIC_RELEASE);

        const auto address = ctx.activeExpertAddrs[gmmOpId];
        auto *activeExperts = reinterpret_cast<const int32_t *>(address);
        if (!activeExperts) {
            mk_err("[compact_active] null active list for gmm op %u", gmmOpId);
            return true;
        }

        const int32_t activeCountValue = activeExperts[0];
        if (activeCountValue < 0 ||
            static_cast<uint32_t>(activeCountValue) > ctx.numExperts) {
            mk_err("[compact_active] invalid activeCount=%d for gmm op %u",
                   activeCountValue, gmmOpId);
            return true;
        }

        const uint32_t activeCount = static_cast<uint32_t>(activeCountValue);
        const uint32_t tilesPerExpert =
            ctx.ops[gmmOpId].totalTiles / ctx.numExperts;
        readyTiles.reserve(activeCount * tilesPerExpert);
        for (uint32_t i = 0; i < activeCount; ++i) {
            const int32_t expertValue = activeExperts[i + 1];
            if (expertValue < 0 ||
                static_cast<uint32_t>(expertValue) >= ctx.numExperts) {
                mk_err("[compact_active] invalid expert id=%d at index=%u",
                       expertValue, i);
                continue;
            }
            const uint32_t expert = static_cast<uint32_t>(expertValue);
            const uint32_t first =
                ctx.ops[gmmOpId].baseIndex + expert * tilesPerExpert;
            for (uint32_t tile = 0; tile < tilesPerExpert; ++tile) {
                readyTiles.push_back(first + tile);
            }
        }

        propagateInactiveExperts(ctx, gmmOpId, ctx.numExperts - activeCount);
        return true;
    }
};

} // namespace

MK_DEFINE_CALLBACK_ENTRY(SkipInactivePolicy, mk::callbacks::SkipInactiveCtx);

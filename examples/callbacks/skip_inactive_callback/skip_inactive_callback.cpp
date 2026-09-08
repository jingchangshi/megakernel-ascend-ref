#include "skip_inactive_callback.h"

// NOTE: SkipInactiveCtx::prepare() is implemented in
// blade/builder/src/launch_plan/skip_inactive_prepare.cpp (host-side),
// because it runs on the host during syncSerializedCbCtx() and must be
// compiled into libbuildGraph.so (x86), not the aarch64 callback .so.

namespace {
void propagateInactiveGroups(
    mk::callbacks::SkipInactiveCtx &ctx,
    uint32_t gmmOpId,
    uint32_t gmmGroupTiles,
    uint32_t inactiveGroups) {
    if (inactiveGroups == 0 || gmmGroupTiles == 0) {
        return;
    }
    const uint32_t moeDownOp = gmmOpId + ctx.skipSteps;
    if (moeDownOp >= ctx.opCount) {
        mk_err("[compact_active] invalid downstream op: gmm=%u skipSteps=%u opCount=%u",
               gmmOpId, ctx.skipSteps, ctx.opCount);
        return;
    }

    const uint32_t downTileCount = ctx.ops[moeDownOp].totalTiles;
    if (downTileCount % gmmGroupTiles != 0) {
        mk_err("[compact_active] incompatible grouped tiles: gmm=%u down=%u",
               gmmGroupTiles, downTileCount);
        return;
    }
    const uint32_t downTilesPerGroup = downTileCount / gmmGroupTiles;
    const int32_t completedDownTiles = static_cast<int32_t>(
        inactiveGroups * downTilesPerGroup);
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
        const uint32_t groupTileCount = ctx.ops[gmmOpId].totalTiles;
        if (groupTileCount == 0 || ctx.expertsPerTile == 0 ||
            groupTileCount !=
                (ctx.numExperts + ctx.expertsPerTile - 1) / ctx.expertsPerTile) {
            mk_err("[compact_active] invalid grouping gmm=%u experts=%u expertsPerTile=%u tiles=%u",
                   gmmOpId, ctx.numExperts, ctx.expertsPerTile, groupTileCount);
            return true;
        }

        // Kernels interpret tile IDs as compact active-group ordinals, not as
        // fixed expert-ID ranges. Validate the compact list here, then launch
        // exactly ceil(activeCount / expertsPerTile) leading tiles.
        for (uint32_t i = 0; i < activeCount; ++i) {
            const int32_t expertValue = activeExperts[i + 1];
            if (expertValue < 0 ||
                static_cast<uint32_t>(expertValue) >= ctx.numExperts) {
                mk_err("[compact_active] invalid expert id=%d at index=%u",
                       expertValue, i);
                continue;
            }
        }

        const uint32_t activeGroupCount =
            (activeCount + ctx.expertsPerTile - 1) / ctx.expertsPerTile;
        readyTiles.reserve(activeGroupCount);
        for (uint32_t group = 0; group < activeGroupCount; ++group) {
            readyTiles.push_back(ctx.ops[gmmOpId].baseIndex + group);
        }

        propagateInactiveGroups(
            ctx, gmmOpId, groupTileCount, groupTileCount - activeGroupCount);
        return true;
    }
};

} // namespace

MK_DEFINE_CALLBACK_ENTRY(SkipInactivePolicy, mk::callbacks::SkipInactiveCtx);

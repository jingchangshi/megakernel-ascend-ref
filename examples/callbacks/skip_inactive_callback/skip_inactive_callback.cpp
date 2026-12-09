#include "skip_inactive_callback.h"
#include "common/cache_ops.h"
#include <algorithm>

// NOTE: SkipInactiveCtx::prepare() is implemented in
// blade/builder/src/launch_plan/skip_inactive_prepare.cpp (host-side),
// because it runs on the host during syncSerializedCbCtx() and must be
// compiled into libbuildGraph.so (x86), not the aarch64 callback .so.

namespace {

bool nodeTargetsOnlyOp(
    const mk::callbacks::SkipInactiveCtx &ctx,
    uint32_t nodeIdx,
    uint32_t targetOpId) {
    if (nodeIdx >= ctx.totalTileCount) {
        return false;
    }
    const auto &node = ctx.tiles[nodeIdx];
    if (node.opId != UINT16_MAX) {
        return node.opId == targetOpId;
    }
    if (node.count == 0) {
        return false;
    }
    for (uint32_t i = 0; i < node.count; ++i) {
        const uint32_t dstIdx = ctx.edges[node.offset + i];
        if (dstIdx >= ctx.totalTileCount || ctx.tiles[dstIdx].opId != targetOpId) {
            return false;
        }
    }
    return true;
}

void satisfyProducerNonGmmOutgoing(
    const mk::callbacks::SkipInactiveCtx &ctx,
    uint32_t producerOpId,
    uint32_t gmmOpId,
    const std::vector<int> &tileIds,
    std::vector<uint32_t> &readyTiles) {
    const uint32_t baseIndex = ctx.ops[producerOpId].baseIndex;
    const uint32_t totalTiles = ctx.ops[producerOpId].totalTiles;
    for (int localTileId : tileIds) {
        if (localTileId < 0 || static_cast<uint32_t>(localTileId) >= totalTiles) {
            continue;
        }
        const auto &tile = ctx.tiles[baseIndex + static_cast<uint32_t>(localTileId)];
        const uint32_t *tos = ctx.edges + tile.offset;
        for (uint32_t i = 0; i < tile.count; ++i) {
            const uint32_t to = tos[i];
            if (to >= ctx.totalTileCount || nodeTargetsOnlyOp(ctx, to, gmmOpId)) {
                continue;
            }
            const int target = ctx.scoreboard[to];
            if (target == 1 || target == atomic_add(ctx.scoreboardProgress + to, 1)) {
                __atomic_store_n(ctx.scoreboardProgress + to, 0, __ATOMIC_RELEASE);
                if (ctx.tiles[to].opId != UINT16_MAX) {
                    readyTiles.push_back(to);
                } else {
                    const auto &hub = ctx.tiles[to];
                    const uint32_t *hubTos = ctx.edges + hub.offset;
                    const bool bringTile = (hub.tileId == 1);
                    for (uint32_t j = 0; j < hub.count; ++j) {
                        const uint32_t dst = hubTos[j];
                        if (dst >= ctx.totalTileCount || ctx.tiles[dst].opId == gmmOpId) {
                            continue;
                        }
                        if (bringTile) {
                            readyTiles.push_back(dst);
                            continue;
                        }
                        const int dstTarget = ctx.scoreboard[dst];
                        if (dstTarget == 1 ||
                            dstTarget == atomic_add(ctx.scoreboardProgress + dst, 1)) {
                            __atomic_store_n(ctx.scoreboardProgress + dst, 0, __ATOMIC_RELEASE);
                            readyTiles.push_back(dst);
                        }
                    }
                }
            }
        }
    }
}

void releaseSkippedDeviceCounters(
    const mk::callbacks::SkipInactiveCtx &ctx,
    uint32_t tileGlobal,
    int32_t decWeight) {
    if (ctx.counters == nullptr || ctx.counterSyncInfo == nullptr ||
        ctx.counterDepList == nullptr || tileGlobal >= ctx.totalTileCount) {
        return;
    }
    const auto &syncInfo = ctx.counterSyncInfo[tileGlobal];
    const uint32_t depListBaseOffset = 2U * ctx.totalTileCount * COUNTER_INTERVAL;
    if (syncInfo.depCount == 0 || syncInfo.depListOffset < depListBaseOffset) {
        return;
    }
    const uint32_t depStart =
        (syncInfo.depListOffset - depListBaseOffset) / static_cast<uint32_t>(sizeof(uint32_t));
    constexpr uint32_t counterStride = COUNTER_INTERVAL / static_cast<uint32_t>(sizeof(int32_t));
    for (uint32_t k = 0; k < syncInfo.depCount; ++k) {
        const uint32_t depIdx = depStart + k;
        if (depIdx >= ctx.edgeCount) {
            break;
        }
        const uint32_t dstOffset = ctx.counterDepList[depIdx];
        if ((dstOffset % COUNTER_INTERVAL) != 0) {
            continue;
        }
        const uint32_t dstIdx = dstOffset / COUNTER_INTERVAL;
        if (dstIdx >= ctx.totalTileCount) {
            continue;
        }
        int32_t *counterSlot = ctx.counters + dstIdx * counterStride;
        if (ctx.countersCopy == nullptr || ctx.countersCopy[dstIdx * counterStride] > 0) {
            __atomic_fetch_sub(counterSlot, decWeight, __ATOMIC_ACQ_REL);
            mk::cache::civac_range(counterSlot, COUNTER_INTERVAL);
        }
    }
}

void propagateInactiveGroups(
    mk::callbacks::SkipInactiveCtx &ctx,
    uint32_t gmmOpId,
    uint32_t activeTileCount,
    uint32_t gmmGroupTiles,
    std::vector<uint32_t> &readyTiles) {
    if (activeTileCount >= gmmGroupTiles || gmmGroupTiles == 0) {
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

    // Clear any pre-accumulated ancestor progress (e.g. from sort -> virtual -> gmm_down)
    // across all skipped lanes of intermediate and down ops so replay never misfires.
    for (uint32_t step = 1; step <= ctx.skipSteps; ++step) {
        const uint32_t stepOp = gmmOpId + step;
        if (stepOp >= ctx.opCount || ctx.ops[stepOp].totalTiles % gmmGroupTiles != 0) {
            continue;
        }
        const uint32_t stepTilesPerGroup = ctx.ops[stepOp].totalTiles / gmmGroupTiles;
        const uint32_t activeStepTiles = activeTileCount * stepTilesPerGroup;
        const uint32_t stepBaseIndex = ctx.ops[stepOp].baseIndex;
        for (uint32_t t = activeStepTiles; t < ctx.ops[stepOp].totalTiles; ++t) {
            __atomic_store_n(ctx.scoreboardProgress + stepBaseIndex + t, 0, __ATOMIC_RELEASE);
        }
    }

    const uint32_t downTilesPerGroup = downTileCount / gmmGroupTiles;
    const uint32_t activeDownTiles = activeTileCount * downTilesPerGroup;
    const uint32_t downBaseIndex = ctx.ops[moeDownOp].baseIndex;
    const int32_t downWeight =
        ctx.opTypeIs(moeDownOp, "tiled_grouped_matmul_down_w4a8") ? 3 : 1;

    // Publish each inactive terminal lane once through the standard scoreboard
    // transition so activeCount==0 and partial empty lanes release virtual star
    // nodes and downstream consumers with zero leaked scoreboardProgress.
    // Also decrement hardware pre-dispatch device counters before releasing downstream
    // tiles so non-skip consumers waiting on counters never spin on skipped MIX tiles.
    for (uint32_t t = activeDownTiles; t < downTileCount; ++t) {
        const uint32_t tileGlobal = downBaseIndex + t;
        releaseSkippedDeviceCounters(ctx, tileGlobal, downWeight);
        mk::detail::satisfyOutgoing<mk::callbacks::SkipInactiveCtx>(
            tileGlobal, readyTiles, false);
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

        // Release any non-GMM outgoing edges of the producer tiles immediately
        // so unrelated consumers are never suppressed by the GMM interceptor.
        satisfyProducerNonGmmOutgoing(ctx, producer, gmmOpId, tileIds, readyTiles);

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

        // Invalidate clean AICPU D-cache lines for activeExperts[0] before reading
        // across replays (activeExperts is read-only on AICPU).
        mk::cache::civac_range(activeExperts, sizeof(int32_t));
        const int32_t activeCountValue = activeExperts[0];
        if (activeCountValue < 0 ||
            static_cast<uint32_t>(activeCountValue) > ctx.numExperts) {
            mk_err("[compact_active] invalid activeCount=%d for gmm op %u",
                   activeCountValue, gmmOpId);
            return true;
        }

        const uint32_t activeCount = static_cast<uint32_t>(activeCountValue);
        if (activeCount > 0) {
            mk::cache::civac_range(activeExperts, static_cast<size_t>(1 + activeCount) * sizeof(int32_t));
        }
        const uint32_t groupTileCount = ctx.ops[gmmOpId].totalTiles;
        const uint32_t expertTileCount = ctx.expertsPerTile;
        if (groupTileCount == 0 || expertTileCount == 0 ||
            groupTileCount != std::min(ctx.numExperts, expertTileCount)) {
            mk_err("[compact_active] invalid expert lanes gmm=%u experts=%u lanes=%u tiles=%u",
                   gmmOpId, ctx.numExperts, ctx.expertsPerTile, groupTileCount);
            return true;
        }

        const uint32_t activeTileCount = std::min(activeCount, groupTileCount);
        // Reset scoreboardProgress on all gmmOpId lanes (active and inactive) before
        // publishing ready tiles: ancestors such as moe_sort may already have incremented
        // gmmOpId's counters before init_routing intercepted dispatch.
        const uint32_t gmmBaseIndex = ctx.ops[gmmOpId].baseIndex;
        for (uint32_t tile = 0; tile < groupTileCount; ++tile) {
            __atomic_store_n(ctx.scoreboardProgress + gmmBaseIndex + tile, 0, __ATOMIC_RELEASE);
        }
        readyTiles.reserve(readyTiles.size() + activeTileCount);
        for (uint32_t tile = 0; tile < activeTileCount; ++tile) {
            readyTiles.push_back(gmmBaseIndex + tile);
        }

        propagateInactiveGroups(
            ctx, gmmOpId, activeTileCount, groupTileCount, readyTiles);
        return true;
    }
};

} // namespace

MK_DEFINE_CALLBACK_ENTRY(SkipInactivePolicy, mk::callbacks::SkipInactiveCtx);

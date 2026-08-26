#include "skip_inactive_callback.h"

// NOTE: SkipInactiveCtx::prepare() is implemented in
// blade/builder/src/launch_plan/skip_inactive_prepare.cpp (host-side),
// because it runs on the host during syncSerializedCbCtx() and must be
// compiled into libbuildGraph.so (x86), not the aarch64 callback .so.

namespace {
void tileReadyOfMoE(mk::callbacks::SkipInactiveCtx &ctx, std::pair<uint64_t *, uint32_t> &cache, uint32_t opId, uint32_t index, std::vector<uint32_t> &launchGlobalIndex, int32_t &completeNum) {
    if (cache.first == nullptr) {
        // groupListAddrs[opId] is the device address of this op's groupList
        // input (io[2]), auto-populated from the plan's opHandles.
        uint64_t glAddr = ctx.groupListAddrs[opId];
        cache.first = reinterpret_cast<uint64_t *>(glAddr);
        cache.second = (ctx.numExperts > 0) ? (ctx.ops[opId].totalTiles / ctx.numExperts) : 1;

        mk_debug("[skip_inactive.tileReady] FIRST-TILE opId=%u opType=%s glAddr=0x%016llx totalTiles=%u tilesPerExpert=%u numExperts=%u baseIndex=%u",
               opId, ctx.opTypeAt(opId), static_cast<unsigned long long>(glAddr),
               ctx.ops[opId].totalTiles, cache.second, ctx.numExperts, ctx.ops[opId].baseIndex);

        // Dump first few groupList values (cumsum) — safe on AICPU since gl
        // is a device pointer in the same address space.
        if (cache.first != nullptr && ctx.numExperts > 0) {
            uint32_t dumpN = ctx.numExperts < 8 ? ctx.numExperts : 8;
            for (uint32_t e = 0; e < dumpN; ++e) {
                mk_debug("[skip_inactive.tileReady]   gl[%u]=%u (active=%u)",
                       e, cache.first[e],
                       e == 0 ? cache.first[0] : (cache.first[e] - cache.first[e - 1]));
            }
            if (ctx.numExperts > 8) {
                mk_debug("[skip_inactive.tileReady]   ... (%u more experts)", ctx.numExperts - 8);
            }
        } else {
            mk_err("[skip_inactive.tileReady]   gl=nullptr or numExperts=0 — CANNOT read groupList");
        }
    }
    auto gl = cache.first;
    auto tilesPerExpert = cache.second;
    auto expertIndex = (index - ctx.ops[opId].baseIndex) / tilesPerExpert;
    auto activeNum = expertIndex == 0 ? gl[0] : gl[expertIndex] - gl[expertIndex - 1];
    if (activeNum > 0) {
        mk_debug("[skip_inactive.tileReady] LAUNCH opId=%u tileIndex=%u expertIndex=%u gl[%u]=%u gl[%d]=%u activeNum=%u",
               opId, index, expertIndex, expertIndex, gl[expertIndex],
               expertIndex > 0 ? static_cast<int>(expertIndex - 1) : -1,
               expertIndex > 0 ? gl[expertIndex - 1] : 0, activeNum);
        launchGlobalIndex.push_back(index);
    } else {
        mk_debug("[skip_inactive.tileReady] SKIP   opId=%u tileIndex=%u expertIndex=%u gl[%u]=%u gl[%d]=%u activeNum=%u",
               opId, index, expertIndex, expertIndex, gl[expertIndex],
               expertIndex > 0 ? static_cast<int>(expertIndex - 1) : -1,
               expertIndex > 0 ? gl[expertIndex - 1] : 0, activeNum);
        ++completeNum;
    }
}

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
            !ctx.gmmByProducer || !ctx.producerParticipates || !ctx.gmmReadyCount ||
            !ctx.producerTileReadyCount) {
            return false;
        }

        const uint32_t producer = static_cast<uint32_t>(producerOpId);
        const uint32_t gmmOpId = ctx.gmmByProducer[producer];
        if (gmmOpId == UINT32_MAX || gmmOpId >= ctx.opCount ||
            ctx.producerParticipates[producer] == 0) {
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

        // init-routing, cumsum and compact are all single-tile producers in
        // this path. Intercept all three static fanouts and open the active
        // expert gate only after the third completion event.
        const int32_t completed = atomic_add(ctx.gmmReadyCount + gmmOpId, 1);
        if (completed < mk::callbacks::SkipInactiveCtx::kDispatchProducerCount) {
            return true;
        }
        if (completed > mk::callbacks::SkipInactiveCtx::kDispatchProducerCount) {
            mk_err("[compact_active] producer completion overflow gmm=%u count=%u",
                   gmmOpId, static_cast<uint32_t>(completed));
            __atomic_store_n(ctx.gmmReadyCount + gmmOpId, 0, __ATOMIC_RELEASE);
            return true;
        }

        const auto address = ctx.activeExpertAddrs[gmmOpId];
        auto *activeExperts = reinterpret_cast<const int32_t *>(address);
        if (!activeExperts) {
            mk_err("[compact_active] null active list for gmm op %u", gmmOpId);
            __atomic_store_n(ctx.gmmReadyCount + gmmOpId, 0, __ATOMIC_RELEASE);
            return true;
        }

        const int32_t activeCountValue = activeExperts[0];
        if (activeCountValue < 0 ||
            static_cast<uint32_t>(activeCountValue) > ctx.numExperts) {
            mk_err("[compact_active] invalid activeCount=%d for gmm op %u",
                   activeCountValue, gmmOpId);
            __atomic_store_n(ctx.gmmReadyCount + gmmOpId, 0, __ATOMIC_RELEASE);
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
        __atomic_store_n(ctx.gmmReadyCount + gmmOpId, 0, __ATOMIC_RELAXED); // 改成 atomic_add
        return true;
    }

    static void tileReady(mk::callbacks::SkipInactiveCtx &ctx,
        std::vector<uint32_t> &readyTiles,
        std::vector<uint32_t> &launchTiles, std::vector<uint32_t> &completeTiles) {
        // Active-expert dispatch and ordinary graph edges produce batches that
        // need no per-tile policy. Avoid copying those indices one by one.
        const bool allDirect = std::all_of(readyTiles.begin(), readyTiles.end(),
            [&ctx](uint32_t index) {
                return ctx.tiles[index].tileReadyImplIndex == -1;
            });
        if (allDirect) {
            launchTiles.swap(readyTiles);
            return;
        }

        launchTiles.reserve(readyTiles.size());
        int32_t completeNum = 0;
        uint32_t opId = 0;
        std::pair<uint64_t *, uint32_t> cache(nullptr, 0);
        for (auto index : readyTiles) {
            const auto &tile = ctx.tiles[index];
            if (tile.tileReadyImplIndex == -1) {
                launchTiles.push_back(index);
                continue;
            }
            if (tile.opId >= ctx.opCount) {
                continue;
            }
            opId = tile.opId;
            // SkipInactive currently has one specialized tile-ready policy.
            // Call it directly so the hot path has no dynamic function table.
            tileReadyOfMoE(ctx, cache, opId, index, launchTiles, completeNum);
        }
        if (completeNum > 0) {
            const uint32_t inactiveExperts = completeNum / cache.second;
            propagateInactiveExperts(ctx, opId, inactiveExperts);
        }
    }
};

} // namespace

MK_DEFINE_CALLBACK_ENTRY(SkipInactivePolicy, mk::callbacks::SkipInactiveCtx);

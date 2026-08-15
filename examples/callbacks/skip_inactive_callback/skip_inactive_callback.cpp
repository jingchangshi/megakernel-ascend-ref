#include "skip_inactive_callback.h"

// NOTE: SkipInactiveCtx::prepare() is implemented in
// blade/builder/src/launch_plan/skip_inactive_prepare.cpp (host-side),
// because it runs on the host during syncSerializedCbCtx() and must be
// compiled into libbuildGraph.so (x86), not the aarch64 callback .so.

namespace {
typedef void (*tileReadyImpl)(mk::callbacks::SkipInactiveCtx &ctx, std::pair<uint64_t *, uint32_t> &cache, uint32_t opId, uint32_t index, std::vector<uint32_t> &launchGlobalIndex, int32_t &completeNum);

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

std::vector<tileReadyImpl> tileReadyImpls{tileReadyOfMoE};

struct SkipInactivePolicy {
    static void tileReady(mk::callbacks::SkipInactiveCtx &ctx,
        const std::vector<uint32_t> &readyTiles,
        std::vector<uint32_t> &launchTiles, std::vector<uint32_t> &completeTiles) {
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
            tileReadyImpls[tile.tileReadyImplIndex](ctx, cache, opId, index, launchTiles, completeNum);
        }
        if (completeNum > 0) {
            // GMM-Down and Final-Routing are coarse-matching.
            auto moeDownOp = opId + ctx.skipSteps;
            auto tilesPerExpert = (ctx.numExperts > 0) ? (ctx.ops[moeDownOp].totalTiles / ctx.numExperts) : 1;
            completeNum = completeNum / cache.second * tilesPerExpert;
            auto moeDownTile0Index = ctx.ops[moeDownOp].baseIndex;
            auto &moeDownTile0 = ctx.tiles[moeDownTile0Index];
            auto tos = ctx.edges + moeDownTile0.offset;
            for (uint32_t i = 0; i < moeDownTile0.count; ++i) {
                atomic_add(ctx.scoreboardProgress + tos[i], completeNum);
            }
        }
    }
};

} // namespace

MK_DEFINE_CALLBACK_ENTRY(SkipInactivePolicy, mk::callbacks::SkipInactiveCtx);

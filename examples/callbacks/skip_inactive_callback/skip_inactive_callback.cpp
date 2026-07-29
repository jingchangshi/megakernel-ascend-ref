#include "skip_inactive_callback.h"

#include <vector>

namespace {
typedef void (*tileReadyImpl)(mk::callbacks::SkipInactiveCtx &ctx, std::pair<uint32_t *, uint32_t> &cache, uint32_t opId, uint32_t index, std::vector<uint32_t> &launchGlobalIndex, int32_t &completeNum);

void tileReadyOfMoE(mk::callbacks::SkipInactiveCtx &ctx, std::pair<uint32_t *, uint32_t> &cache, uint32_t opId, uint32_t index, std::vector<uint32_t> &launchGlobalIndex, int32_t &completeNum) {
    if (cache.first == nullptr) {
        auto layerId = (opId - ctx.preLayerOpNum) / ctx.layerOpNum;
        cache.first = reinterpret_cast<uint32_t *>(ctx.groupList + layerId * ctx.numExperts * sizeof(uint32_t));
        cache.second = (ctx.numExperts > 0) ? (ctx.ops[opId].totalTiles / ctx.numExperts) : 1;
    }
    auto gl = cache.first;
    auto tilesPerExpert = cache.second;
    auto expertIndex = (index - ctx.ops[opId].baseIndex) / tilesPerExpert;
    auto activeNum = expertIndex == 0 ? gl[0] : gl[expertIndex] - gl[expertIndex - 1];
    if (activeNum > 0) {
        launchGlobalIndex.push_back(index);
    } else {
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
        std::pair<uint32_t *, uint32_t> cache(nullptr, 0);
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

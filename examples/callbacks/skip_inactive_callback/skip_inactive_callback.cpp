#include "skip_inactive_callback.h"

#include <vector>

namespace {
// Read expert token count from groupList (cumsum offset format) on device memory.
// groupList[i] = cumulative offset for experts 0..i.
// Expert i's token count = (i==0) ? groupList[0] : groupList[i] - groupList[i-1].
// Returns 0 if the expert has no tokens, >0 otherwise.
uint32_t expertTokenCount(const mk::callbacks::SkipInactiveCtx &ctx, uint32_t expertIndex, uint8_t *groupList_i) {
    if (!groupList_i || ctx.numExperts == 0 || expertIndex >= ctx.numExperts) {
        return 1; // conservative: assume active if no groupList info
    }
    const auto *gl = reinterpret_cast<const uint32_t *>(groupList_i);
    if (expertIndex == 0) {
        return gl[0];
    }
    return gl[expertIndex] - gl[expertIndex - 1];
}

typedef void(*opPrepareImpl)(mk::callbacks::SkipInactiveCtx &ctx, uint32_t opId);
typedef void(*tileReadyImpl)(const uint8_t *inactiveTiles, uint32_t index, std::vector<uint32_t> &launchGlobalIndex, std::vector<uint32_t> &completeGlobalIndex);

void opPrepareOfMoE(mk::callbacks::SkipInactiveCtx &ctx, uint32_t opId) {
    const auto &op = ctx.ops[opId];
    // For MoE expert ops (GMM + SwiGLU), tileId == expertIndex.
    // Read groupList from device memory to determine which experts have 0 tokens.
    auto *inactive = const_cast<uint8_t *>(ctx.inactiveTiles);
    uint8_t allInactive = op.totalTiles > 0 ? 1 : 0;
    const uint32_t tilesPerExpert = (ctx.numExperts > 0) ? (op.totalTiles / ctx.numExperts) : 1;
    int layerId = opId / 19;
    uint8_t *groupList_i = &ctx.groupList[layerId * ctx.numExperts * sizeof(uint32_t)];
    for (uint32_t tileId = 0; tileId < op.totalTiles; ++tileId) {
        const uint32_t expertIndex = tileId / tilesPerExpert;
        const uint32_t tileGlobal = op.baseIndex + tileId;
        if (expertTokenCount(ctx, expertIndex, groupList_i) == 0) {
            inactive[tileGlobal] = 1;
        } else {
            inactive[tileGlobal] = 0;
            allInactive = 0;
        }
    }
    ctx.skipEntireOp[opId] = allInactive;
}

void opPrepareOfCustom(mk::callbacks::SkipInactiveCtx &ctx, uint32_t opId) {
    const auto &op = ctx.ops[opId];
    // Original logic for generic custom ops
    uint8_t allInactive = op.totalTiles > 0 ? 1 : 0;
    for (uint32_t tileId = 0; tileId < op.totalTiles; ++tileId) {
        const uint32_t tileGlobal = op.baseIndex + tileId;
        if (!ctx.inactiveTiles[tileGlobal]) {
            allInactive = 0;
            break;
        }
    }
    ctx.skipEntireOp[opId] = allInactive;
}

void tileReadyOfMoE(const uint8_t *inactiveTiles, uint32_t index, std::vector<uint32_t> &launchGlobalIndex, std::vector<uint32_t> &completeGlobalIndex) {
    if (inactiveTiles && inactiveTiles[index]) {
        completeGlobalIndex.push_back(index);
    } else {
        launchGlobalIndex.push_back(index);
    }
}

std::vector<opPrepareImpl> opPrepareImpls{opPrepareOfMoE, opPrepareOfCustom};
std::vector<tileReadyImpl> tileReadyImpls{tileReadyOfMoE};

struct SkipInactivePolicy {
    static void opPrepare(uint32_t opId, mk::callbacks::SkipInactiveCtx &ctx) {
        if (opId >= ctx.opCount) {
            return;
        }

        if (ctx.ops[opId].opPrepareImplIndex == -1) {
            return;
        }

        if (ctx.skipEntireOp) {
            ctx.skipEntireOp[opId] = 0;
        }

        if (!ctx.skipEntireOp || !ctx.inactiveTiles) {
            return;
        }
        opPrepareImpls[ctx.ops[opId].opPrepareImplIndex](ctx, opId);
    }

    static void tileReady(mk::callbacks::SkipInactiveCtx &ctx,
        const std::vector<uint32_t> &readyTiles,
        std::vector<uint32_t> &launchTiles, std::vector<uint32_t> &completeTiles) {
        for (auto index  : readyTiles) {
            const auto &tile = ctx.tiles[index];
            if (tile.tileReadyImplIndex == -1) {
                launchTiles.push_back(index);
                continue;
            }
            if (tile.opId >= ctx.opCount) {
                continue;
            }
            if (ctx.skipEntireOp && ctx.skipEntireOp[tile.opId]) {
                completeTiles.push_back(index);
                continue;
            }
            tileReadyImpls[tile.tileReadyImplIndex](ctx.inactiveTiles, index, launchTiles, completeTiles);
        }
    }
};

} // namespace

MK_DEFINE_CALLBACK_ENTRY(SkipInactivePolicy, mk::callbacks::SkipInactiveCtx);

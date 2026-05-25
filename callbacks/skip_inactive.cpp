#include "atrt/runtime/callback.h"
#include "skip_inactive.h"

#include <vector>

namespace {

// MoE ops that tile by expert and use groupList to determine activity.
// GMM up_gate/down and SwiGLU all share tileId == expertIndex mapping.
bool isMoeExpertOp(uint32_t opId, const mk::callbacks::SkipInactiveCtx &ctx) {
    return ctx.opTypeIs(opId, "tiled_grouped_matmul_up_gate") ||
           ctx.opTypeIs(opId, "tiled_grouped_matmul_down") ||
           ctx.opTypeIs(opId, "swiglu_forward");
}

// Read expert token count from groupList (cumsum offset format) on device memory.
// groupList[i] = cumulative offset for experts 0..i.
// Expert i's token count = (i==0) ? groupList[0] : groupList[i] - groupList[i-1].
// Returns 0 if the expert has no tokens, >0 otherwise.
uint32_t expertTokenCount(const mk::callbacks::SkipInactiveCtx &ctx, uint32_t expertIndex) {
    if (!ctx.groupList || ctx.numExperts == 0 || expertIndex >= ctx.numExperts) {
        return 1; // conservative: assume active if no groupList info
    }
    const auto *gl = reinterpret_cast<const uint32_t *>(ctx.groupList);
    if (expertIndex == 0) {
        return gl[0];
    }
    return gl[expertIndex] - gl[expertIndex - 1];
}

struct SkipInactivePolicy {
    static void opPrepare(uint32_t opId, mk::callbacks::SkipInactiveCtx &ctx) {
        if (opId >= ctx.opCount) {
            return;
        }

        if (ctx.skipEntireOp) {
            ctx.skipEntireOp[opId] = 0;
        }

        if (!ctx.skipEntireOp || !ctx.inactiveTiles) {
            return;
        }

        const auto &range = ctx.opRanges[opId];

        if (isMoeExpertOp(opId, ctx)) {
            // For MoE expert ops (GMM + SwiGLU), tileId == expertIndex.
            // Read groupList from device memory to determine which experts have 0 tokens.
            auto *inactive = const_cast<uint8_t *>(ctx.inactiveTiles);
            uint8_t allInactive = range.totalTiles > 0 ? 1 : 0;
            for (uint32_t tileId = 0; tileId < range.totalTiles; ++tileId) {
                const uint32_t tileGlobal = range.baseIndex + tileId;
                if (expertTokenCount(ctx, tileId) == 0) {
                    inactive[tileGlobal] = 1;
                } else {
                    inactive[tileGlobal] = 0;
                    allInactive = 0;
                }
            }
            ctx.skipEntireOp[opId] = allInactive;
        } else if (ctx.opTypeIs(opId, "custom.op")) {
            // Original logic for generic custom ops
            uint8_t allInactive = range.totalTiles > 0 ? 1 : 0;
            for (uint32_t tileId = 0; tileId < range.totalTiles; ++tileId) {
                const uint32_t tileGlobal = range.baseIndex + tileId;
                if (!ctx.inactiveTiles[tileGlobal]) {
                    allInactive = 0;
                    break;
                }
            }
            ctx.skipEntireOp[opId] = allInactive;
        }
    }

    static void tileReady(mk::callbacks::SkipInactiveCtx &ctx,
        const std::vector<mk::Tile> &readyTiles,
        std::vector<mk::Tile> &launchTiles, std::vector<mk::Tile> &completeTiles) {
        for (const auto &tile : readyTiles) {
            if (tile.opId >= ctx.opCount) {
                continue;
            }
            if (ctx.skipEntireOp && ctx.skipEntireOp[tile.opId]) {
                completeTiles.push_back(tile);
                continue;
            }
            const uint32_t tileGlobal = ctx.opRanges[tile.opId].baseIndex + tile.tileId;
            if (ctx.inactiveTiles && isMoeExpertOp(tile.opId, ctx) &&
                ctx.inactiveTiles[tileGlobal]) {
                completeTiles.push_back(tile);
            } else if (ctx.inactiveTiles && ctx.opTypeIs(tile.opId, "custom.op") &&
                       ctx.inactiveTiles[tileGlobal]) {
                completeTiles.push_back(tile);
            } else {
                launchTiles.push_back(tile);
            }
        }
    }
};

} // namespace

MK_DEFINE_CALLBACK_ENTRY(SkipInactivePolicy, mk::callbacks::SkipInactiveCtx);

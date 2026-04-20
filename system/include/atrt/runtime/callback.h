#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "atrt/runtime/cb_ctx.h"
#include "core/logger.h"

extern "C" {
__attribute__((weak)) int lazyTileLaunch(int opCode, int tileId, int tileCnt, void* data){
    return 0;
}
}

namespace mk {

using CbFunc = int (*)(void *ctx, int opCode, const std::vector<int> &tileIds, int tileCount);

struct TileRef {
    uint32_t opId{0};
    uint32_t tileLocal{0};
};

static_assert(std::is_trivially_copyable_v<TileRef>, "TileRef must be trivially copyable");

namespace detail {

void dispatchLaunchTiles(const std::vector<TileRef> &launchTiles);

template <class Policy, class Ctx, class = void>
struct hasOpPrepare : std::false_type {};

template <class Policy, class Ctx>
struct hasOpPrepare<Policy, Ctx,
    std::void_t<decltype(Policy::opPrepare(std::declval<uint32_t>(), std::declval<Ctx &>()))>>
    : std::true_type {};

template <class Policy, class Ctx, class = void>
struct hasTileReady : std::false_type {};

template <class Policy, class Ctx>
struct hasTileReady<Policy, Ctx,
    std::void_t<decltype(Policy::tileReady(std::declval<Ctx &>(),
        std::declval<const std::vector<TileRef> &>(), std::declval<std::vector<TileRef> &>(),
        std::declval<std::vector<TileRef> &>()))>> : std::true_type {};

template <class Policy, class Ctx, class = void>
struct hasOpComplete : std::false_type {};

template <class Policy, class Ctx>
struct hasOpComplete<Policy, Ctx,
    std::void_t<decltype(Policy::opComplete(std::declval<uint32_t>(), std::declval<Ctx &>()))>>
    : std::true_type {};

template <class Ctx>
struct Runtime {
    Ctx ctx{};
    std::vector<uint8_t> opPrepared;
    std::vector<uint32_t> opFinishedTiles;
    std::vector<uint32_t> readyGlobals;
    std::vector<TileRef> readyTiles;
    std::vector<TileRef> launchTiles;
    std::vector<TileRef> completeTiles;
    const void *activeRawCtx{nullptr};
};

template <class Ctx>
inline bool deserializePolicyCtx(Ctx &dst, const void *rawCtx) {
    static_assert(std::is_base_of_v<CbCtxBase, Ctx>, "Ctx must derive from CbCtxBase");
    static_assert(std::is_trivially_copyable_v<Ctx>, "Ctx must be trivially copyable");
    return dst.deserialize(rawCtx);
}

template <class Ctx>
inline bool deserializeRuntime(Runtime<Ctx> &runtime, const void *rawCtx) {
    if (!deserializePolicyCtx(runtime.ctx, rawCtx)) {
        return false;
    }
    runtime.opPrepared.assign(static_cast<size_t>(runtime.ctx.opCount), 0);
    runtime.opFinishedTiles.assign(static_cast<size_t>(runtime.ctx.opCount), 0);
    runtime.readyGlobals.clear();
    runtime.readyTiles.clear();
    runtime.launchTiles.clear();
    runtime.completeTiles.clear();
    runtime.activeRawCtx = rawCtx;
    return true;
}

template <class Ctx>
inline bool prepareRuntime(Runtime<Ctx> &runtime, const void *rawCtx, int opCode) {
    if (opCode == -1) {
        return deserializeRuntime(runtime, rawCtx);
    }
    return runtime.activeRawCtx == rawCtx;
}

template <class Ctx>
inline void collectInitialReady(const Ctx &ctx, std::vector<uint32_t> &out_globals) {
    out_globals.clear();
    if (ctx.readyTiles && ctx.readyTileCount > 0) {
        for (uint32_t i = 0; i < ctx.readyTileCount; ++i) {
            const int32_t tile = ctx.readyTiles[i];
            if (tile >= 0) {
                out_globals.push_back(static_cast<uint32_t>(tile));
            }
        }
        return;
    }
    if (!ctx.indegree) {
        return;
    }
    for (uint32_t i = 0; i < ctx.totalTileCount; ++i) {
        if (ctx.indegree[i] == 0) {
            out_globals.push_back(i);
        }
    }
}

template <class Ctx>
inline bool toGlobalTile(const Ctx &ctx, const TileRef &tile, uint32_t &tileGlobal) {
    if (!ctx.opRanges || tile.opId >= ctx.opCount) {
        return false;
    }
    const auto &range = ctx.opRanges[tile.opId];
    if (tile.tileLocal >= range.totalTiles) {
        return false;
    }
    tileGlobal = range.baseIndex + tile.tileLocal;
    return tileGlobal < ctx.totalTileCount;
}

template <class Ctx>
inline bool toTileRef(const Ctx &ctx, uint32_t tileGlobal, TileRef &tile) {
    if (tileGlobal >= ctx.totalTileCount) {
        return false;
    }
    const int opId = ctx.opIdOfTile(static_cast<int>(tileGlobal));
    if (opId < 0 || static_cast<uint32_t>(opId) >= ctx.opCount) {
        return false;
    }
    const int tileLocal = ctx.tileLocal(opId, static_cast<int>(tileGlobal));
    if (tileLocal < 0) {
        return false;
    }
    tile.opId = static_cast<uint32_t>(opId);
    tile.tileLocal = static_cast<uint32_t>(tileLocal);
    return true;
}

template <class Ctx>
inline void collectReadyTileRefs(const Ctx &ctx,
    const std::vector<uint32_t> &readyGlobals, std::vector<TileRef> &out_tiles) {
    out_tiles.clear();
    out_tiles.reserve(readyGlobals.size());
    for (uint32_t tileGlobal : readyGlobals) {
        if (tileGlobal >= ctx.totalTileCount) {
            continue;
        }
        TileRef tile{};
        if (toTileRef(ctx, tileGlobal, tile)) {
            out_tiles.push_back(tile);
        }
    }
}

template <class Policy, class Ctx>
inline void maybeOpPrepare(uint32_t opId, Ctx &ctx) {
    if constexpr (hasOpPrepare<Policy, Ctx>::value) {
        Policy::opPrepare(opId, ctx);
    }
}

template <class Policy, class Ctx>
inline void maybeTileReady(Ctx &ctx, const std::vector<TileRef> &readyTiles,
    std::vector<TileRef> &launchTiles, std::vector<TileRef> &completeTiles) {
    if constexpr (hasTileReady<Policy, Ctx>::value) {
        Policy::tileReady(ctx, readyTiles, launchTiles, completeTiles);
    } else {
        launchTiles.insert(launchTiles.end(), readyTiles.begin(), readyTiles.end());
    }
}

template <class Policy, class Ctx>
inline void maybeOpComplete(uint32_t opId, Ctx &ctx) {
    if constexpr (hasOpComplete<Policy, Ctx>::value) {
        Policy::opComplete(opId, ctx);
    }
}

template <class Ctx>
inline void satisfyOutgoing(Ctx &ctx, int tileGlobal, std::vector<uint32_t> &ready_out_globals) {
    if (!ctx.rowPtr || !ctx.colIndices || !ctx.scoreboard) {
        return;
    }
    const uint32_t tile_index = static_cast<uint32_t>(tileGlobal);
    if (tile_index + 1 > ctx.totalTileCount) {
        return;
    }
    const uint32_t row_start = ctx.rowPtr[tile_index];
    const uint32_t row_end = ctx.rowPtr[tile_index + 1];
    for (uint32_t i = row_start; i < row_end; ++i) {
        const int to = static_cast<int>(ctx.colIndices[i]);
        if (to < 0 || static_cast<uint32_t>(to) >= ctx.totalTileCount) {
            continue;
        }
        const int32_t v = --ctx.scoreboard[to];
        if (v == 0) {
            ready_out_globals.push_back(static_cast<uint32_t>(to));
        }
    }
}

template <class Ctx>
inline int finalizeTile(Ctx &ctx, std::vector<uint32_t> &opFinishedTiles,
    int tileGlobal, std::vector<uint32_t> &ready_out_globals) {
    if (tileGlobal < 0 || static_cast<uint32_t>(tileGlobal) >= ctx.totalTileCount) {
        return -1;
    }

    satisfyOutgoing(ctx, tileGlobal, ready_out_globals);

    const int opId = ctx.opIdOfTile(tileGlobal);
    if (opId >= 0 && static_cast<uint32_t>(opId) < ctx.opCount) {
        const size_t op_index = static_cast<size_t>(opId);
        const uint32_t newv = ++opFinishedTiles[op_index];
        const uint32_t total = ctx.opRanges[op_index].totalTiles;
        if (newv == total) {
            return opId;
        }
    }
    return -1;
}

template <class Ctx, class OnComplete>
inline void finalizeInputTiles(Ctx &ctx, std::vector<uint32_t> &opFinishedTiles, int opId,
    const std::vector<int> &tileIds, std::vector<uint32_t> &readyGlobals, OnComplete &&on_complete) {
    if (opId < 0 || static_cast<uint32_t>(opId) >= ctx.opCount) {
        return;
    }
    const int baseIndex = static_cast<int>(ctx.opRanges[opId].baseIndex);
    for (int tileLocal : tileIds) {
        if (tileLocal < 0) {
            continue;
        }
        const int completed_op =
            finalizeTile(ctx, opFinishedTiles, baseIndex + tileLocal, readyGlobals);
        if (completed_op >= 0) {
            on_complete(static_cast<uint32_t>(completed_op));
        }
    }
}

template <class Ctx, class OnComplete>
inline void applyCompleteTiles(Ctx &ctx, std::vector<uint32_t> &opFinishedTiles,
    const std::vector<TileRef> &completeTiles, std::vector<uint32_t> &readyGlobals,
    OnComplete &&on_complete) {
    for (const TileRef &tile : completeTiles) {
        uint32_t tileGlobal = 0;
        if (!toGlobalTile(ctx, tile, tileGlobal)) {
            continue;
        }
        const int completed_op =
            finalizeTile(ctx, opFinishedTiles, static_cast<int>(tileGlobal), readyGlobals);
        if (completed_op >= 0) {
            on_complete(static_cast<uint32_t>(completed_op));
        }
    }
}

template <class Policy, class Ctx>
inline void seedReadyGlobals(Runtime<Ctx> &runtime, int opCode, const std::vector<int> &tileIds) {
    auto &ctx = runtime.ctx;
    runtime.readyGlobals.clear();

    if (opCode == -1) {
        collectInitialReady(ctx, runtime.readyGlobals);
        return;
    }

    finalizeInputTiles(
        ctx, runtime.opFinishedTiles, opCode, tileIds, runtime.readyGlobals,
        [&](uint32_t done_op_id) { maybeOpComplete<Policy>(done_op_id, ctx); });
}

template <class Policy, class Ctx>
inline void prepareOpsForBatch(Runtime<Ctx> &runtime) {
    for (const auto &tile : runtime.readyTiles) {
        if (tile.opId >= runtime.opPrepared.size() || runtime.opPrepared[tile.opId]) {
            continue;
        }
        runtime.opPrepared[tile.opId] = 1;
        maybeOpPrepare<Policy>(tile.opId, runtime.ctx);
    }
}

template <class Policy, class Ctx>
inline void runTileReadyPolicy(Runtime<Ctx> &runtime) {
    runtime.launchTiles.clear();
    runtime.completeTiles.clear();
    maybeTileReady<Policy>(
        runtime.ctx, runtime.readyTiles, runtime.launchTiles, runtime.completeTiles);
    // dispatchLaunchTiles(runtime.launchTiles);
    for(auto &tile: runtime.launchTiles) {
        // p_debug("begin to launch %d-%d", tile.opId, tile.tileLocal);
        lazyTileLaunch(tile.opId, tile.tileLocal, runtime.ctx.tileCountOfOp(tile.opId), nullptr);
    }
}

template <class Policy, class Ctx>
inline void finalizeCompletedTiles(Runtime<Ctx> &runtime) {
    applyCompleteTiles(
        runtime.ctx, runtime.opFinishedTiles, runtime.completeTiles, runtime.readyGlobals,
        [&](uint32_t done_op_id) { maybeOpComplete<Policy>(done_op_id, runtime.ctx); });
}

template <class Policy, class Ctx>
inline void processReadyBatch(Runtime<Ctx> &runtime) {
    collectReadyTileRefs(runtime.ctx, runtime.readyGlobals, runtime.readyTiles);
    runtime.readyGlobals.clear();
    if (runtime.readyTiles.empty()) {
        return;
    }

    prepareOpsForBatch<Policy>(runtime);
    runTileReadyPolicy<Policy>(runtime);
    finalizeCompletedTiles<Policy>(runtime);
}

template <class Policy, class Ctx>
inline void drainReadyBatches(Runtime<Ctx> &runtime) {
    while (!runtime.readyGlobals.empty()) {
        processReadyBatch<Policy>(runtime);
    }
}

} // namespace detail

template <class Policy, class Ctx>
int runPolicyCallback(
    void *rawCtx, int opCode, const std::vector<int> &tileIds, int tileCount) {
    static_assert(std::is_base_of_v<CbCtxBase, Ctx>, "Ctx must derive from CbCtxBase");
    static_assert(std::is_trivially_copyable_v<Ctx>, "Ctx must be trivially copyable");

    static thread_local detail::Runtime<Ctx> runtime;
    if (!detail::prepareRuntime(runtime, rawCtx, opCode)) {
        return -1;
    }

    detail::seedReadyGlobals<Policy>(runtime, opCode, tileIds);
    detail::drainReadyBatches<Policy>(runtime);

    (void)tileCount;
    return 0;
}

} // namespace mk

#define MK_DEFINE_CALLBACK_ENTRY(PolicyType, CtxType)                                            \
    extern "C" int cbFunc(                                                                       \
        void *rawCtx, int opCode, const std::vector<int> &tileIds, int tileCount) {           \
        for(int i = 0; i < tileIds.size(); i++)                                                \
            p_debug("opId-%d tileId-%d finished", opCode, tileIds[i]);                         \
        return ::mk::runPolicyCallback<PolicyType, CtxType>(rawCtx, opCode, tileIds, tileCount); \
    }                                                                                            \
    static_assert(std::is_same_v<decltype(&cbFunc), ::mk::CbFunc>,                               \
        "plugin entry must match mk::CbFunc")

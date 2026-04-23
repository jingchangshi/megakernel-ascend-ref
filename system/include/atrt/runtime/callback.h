#pragma once

#include <atomic>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "atrt/runtime/cb_ctx.h"
#include "core/logger.h"

extern "C" {
__attribute__((weak)) int lazyTileLaunch(int opId, int tileId, int tileCnt, void *data) {
    return 0;
}
}

namespace mk {

using CbFunc = int (*)(void *ctx, int opId, const std::vector<int> &tileIds, int tileCount);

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

template <class Ctx>
Ctx g_ctx;
template <class Ctx>
std::vector<std::atomic<uint8_t>> g_opPrepared;
template <class Ctx>
std::vector<std::atomic<int32_t>> g_scoreboard;

enum class OpPrepareStatus : uint8_t {
    Waiting,
    Running,
    Finished,
};

struct Runtime {
    std::vector<uint32_t> readyGlobals;
    std::vector<TileRef> readyTiles;
    std::vector<TileRef> launchTiles;
    std::vector<TileRef> completeTiles;
};

template <class Ctx>
inline bool deserializePolicyCtx(Ctx &dst, const void *rawCtx) {
    static_assert(std::is_base_of_v<CbCtxBase, Ctx>, "Ctx must derive from CbCtxBase");
    static_assert(std::is_trivially_copyable_v<Ctx>, "Ctx must be trivially copyable");
    return dst.deserialize(rawCtx);
}

template <class Ctx>
inline bool initGlobalParams(const void *rawCtx, int opId) {
    if (opId != -1) {
        return true;
    }
    if (!deserializePolicyCtx(g_ctx<Ctx>, rawCtx)) {
        return false;
    }
    g_opPrepared<Ctx> = std::vector<std::atomic<uint8_t>>(static_cast<size_t>(g_ctx<Ctx>.opCount));
    memset(g_opPrepared<Ctx>.data(), 0, static_cast<size_t>(g_ctx<Ctx>.opCount) * sizeof(std::atomic<uint8_t>));
    g_scoreboard<Ctx>.assign(g_ctx<Ctx>.scoreboard, g_ctx<Ctx>.scoreboard + g_ctx<Ctx>.totalTileCount);
    return true;
}

template <class Ctx>
inline void collectInitialReady(std::vector<uint32_t> &out_globals) {
    out_globals.clear();
    if (g_ctx<Ctx>.readyTiles && g_ctx<Ctx>.readyTileCount > 0) {
        for (uint32_t i = 0; i < g_ctx<Ctx>.readyTileCount; ++i) {
            const int32_t tile = g_ctx<Ctx>.readyTiles[i];
            if (tile >= 0) {
                out_globals.push_back(static_cast<uint32_t>(tile));
            }
        }
        return;
    }
    if (!g_ctx<Ctx>.indegree) {
        return;
    }
    for (uint32_t i = 0; i < g_ctx<Ctx>.totalTileCount; ++i) {
        if (g_ctx<Ctx>.indegree[i] == 0) {
            out_globals.push_back(i);
        }
    }
}

template <class Ctx>
inline void satisfyOutgoing(int tileGlobal, std::vector<uint32_t> &readyGlobals) {
    if (!g_ctx<Ctx>.rowPtr || !g_ctx<Ctx>.colIndices) {
        return;
    }
    const auto tileIndex = static_cast<uint32_t>(tileGlobal);
    if (tileIndex + 1 > g_ctx<Ctx>.totalTileCount) {
        return;
    }
    const uint32_t row_start = g_ctx<Ctx>.rowPtr[tileIndex];
    const uint32_t row_end = g_ctx<Ctx>.rowPtr[tileIndex + 1];
    for (uint32_t i = row_start; i < row_end; ++i) {
        const int to = static_cast<int>(g_ctx<Ctx>.colIndices[i]);
        if (to < 0 || static_cast<uint32_t>(to) >= g_ctx<Ctx>.totalTileCount) {
            continue;
        }
        const int32_t v = --g_scoreboard<Ctx>[to];
        if (v == 0) {
            readyGlobals.push_back(static_cast<uint32_t>(to));
        }
    }
}

template <class Ctx>
inline void collectPostReady(int opId, const std::vector<int> &tileIds,
    std::vector<uint32_t> &readyGlobals) {
    if (opId < 0 || static_cast<uint32_t>(opId) >= g_ctx<Ctx>.opCount) {
        return;
    }
    const int baseIndex = static_cast<int>(g_ctx<Ctx>.opRanges[opId].baseIndex);
    for (int tileLocal : tileIds) {
        if (tileLocal < 0) {
            continue;
        }
        satisfyOutgoing<Ctx>(baseIndex + tileLocal, readyGlobals);
    }
}

template <class Ctx>
inline bool toGlobalTile(const TileRef &tile, uint32_t &tileGlobal) {
    if (!g_ctx<Ctx>.opRanges || tile.opId >= g_ctx<Ctx>.opCount) {
        return false;
    }
    const auto &range = g_ctx<Ctx>.opRanges[tile.opId];
    if (tile.tileLocal >= range.totalTiles) {
        return false;
    }
    tileGlobal = range.baseIndex + tile.tileLocal;
    return tileGlobal < g_ctx<Ctx>.totalTileCount;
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
    const std::vector<uint32_t> &readyGlobals, std::vector<TileRef> &readyTiles) {
    readyTiles.clear();
    readyTiles.reserve(readyGlobals.size());
    for (uint32_t tileGlobal : readyGlobals) {
        if (tileGlobal >= ctx.totalTileCount) {
            continue;
        }
        TileRef tile{};
        if (toTileRef(ctx, tileGlobal, tile)) {
            readyTiles.push_back(tile);
        }
    }
}

template <class Policy, class Ctx>
inline void maybeTileReady(const std::vector<TileRef> &readyTiles,
    std::vector<TileRef> &launchTiles, std::vector<TileRef> &completeTiles) {
    if constexpr (hasTileReady<Policy, Ctx>::value) {
        Policy::tileReady(g_ctx<Ctx>, readyTiles, launchTiles, completeTiles);
    } else {
        launchTiles.insert(launchTiles.end(), readyTiles.begin(), readyTiles.end());
    }
}

template <class Policy, class Ctx>
inline void seedReadyGlobals(Runtime &runtime, int opId, const std::vector<int> &tileIds) {
    runtime.readyGlobals.clear();

    if (opId == -1) {
        collectInitialReady<Ctx>(runtime.readyGlobals);
        return;
    }
    collectPostReady<Ctx>(opId, tileIds, runtime.readyGlobals);
}

template <class Policy, class Ctx>
inline void prepareOpsForBatch(std::vector<TileRef> &readyTiles) {
    if constexpr (hasOpPrepare<Policy, Ctx>::value) {
        for (const auto &tile : readyTiles) {
            if (tile.opId >= g_opPrepared<Ctx>.size()) {
                continue;
            }
            if (g_opPrepared<Ctx>[tile.opId].load(std::memory_order_relaxed) == static_cast<uint8_t>(OpPrepareStatus::Finished)) {
                continue;
            }
            auto expected = static_cast<uint8_t>(OpPrepareStatus::Waiting);
            if (g_opPrepared<Ctx>[tile.opId].compare_exchange_strong(expected, 1, std::memory_order_relaxed)) {
                Policy::opPrepare(tile.opId, g_ctx<Ctx>);
                g_opPrepared<Ctx>[tile.opId].fetch_add(1, std::memory_order_relaxed);
            } else {
                while (g_opPrepared<Ctx>[tile.opId].load(std::memory_order_relaxed) != static_cast<uint8_t>(OpPrepareStatus::Finished)) {
                }
            }
        }
    }
}

template <class Policy, class Ctx>
inline void runTileReadyPolicy(Runtime &runtime) {
    runtime.launchTiles.clear();
    runtime.completeTiles.clear();
    maybeTileReady<Policy, Ctx>(runtime.readyTiles, runtime.launchTiles, runtime.completeTiles);
    // dispatchLaunchTiles(runtime.launchTiles);
    for (auto &tile : runtime.launchTiles) {
        // p_debug("begin to launch %d-%d", tile.opId, tile.tileLocal);
        lazyTileLaunch(tile.opId, tile.tileLocal, g_ctx<Ctx>.tileCountOfOp(tile.opId), nullptr);
    }
}

template <class Policy, class Ctx>
inline void finalizeCompletedTiles(Runtime &runtime) {
    for (const TileRef &tile : runtime.completeTiles) {
        uint32_t tileGlobal = 0;
        if (!toGlobalTile<Ctx>(tile, tileGlobal)) {
            continue;
        }
        satisfyOutgoing<Ctx>(tileGlobal, runtime.readyGlobals);
    }
}

template <class Policy, class Ctx>
inline void drainReadyBatches(Runtime &runtime) {
    while (!runtime.readyGlobals.empty()) {
        collectReadyTileRefs(g_ctx<Ctx>, runtime.readyGlobals, runtime.readyTiles);
        runtime.readyGlobals.clear();
        if (runtime.readyTiles.empty()) {
            return;
        }

        prepareOpsForBatch<Policy, Ctx>(runtime.readyTiles);
        runTileReadyPolicy<Policy, Ctx>(runtime);
        finalizeCompletedTiles<Policy, Ctx>(runtime);
    }
}

} // namespace detail

template <class Policy, class Ctx>
int runPolicyCallback(
    void *rawCtx, int opId, const std::vector<int> &tileIds, int tileCount) {
    static_assert(std::is_base_of_v<CbCtxBase, Ctx>, "Ctx must derive from CbCtxBase");
    static_assert(std::is_trivially_copyable_v<Ctx>, "Ctx must be trivially copyable");

    static thread_local detail::Runtime runtime;
    if (!detail::initGlobalParams<Ctx>(rawCtx, opId)) {
        return -1;
    }

    detail::seedReadyGlobals<Policy, Ctx>(runtime, opId, tileIds);
    detail::drainReadyBatches<Policy, Ctx>(runtime);

    (void)tileCount;
    return 0;
}

} // namespace mk

#define MK_DEFINE_CALLBACK_ENTRY(PolicyType, CtxType)                                          \
    extern "C" int cbFunc(                                                                     \
        void *rawCtx, int opId, const std::vector<int> &tileIds, int tileCount) {              \
        return ::mk::runPolicyCallback<PolicyType, CtxType>(rawCtx, opId, tileIds, tileCount); \
    }                                                                                          \
    static_assert(std::is_same_v<decltype(&cbFunc), ::mk::CbFunc>,                             \
        "plugin entry must match mk::CbFunc")

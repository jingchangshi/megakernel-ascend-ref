#pragma once

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/atomic.h"
#include "launch_plan/cb_ctx.h"
#include "logger.h"

extern "C" {
__attribute__((weak)) int lazyTileLaunch(int opId, int tileId, int tileCnt, void *data) {
    return 0;
}

__attribute__((weak)) int cacheTileLaunch() {
    return 0;
}
}

namespace mk {

using CbFunc = int (*)(void *ctx, int opId, const std::vector<int> &tileIds, int tileCount);

namespace detail {

void dispatchLaunchTiles(const std::vector<Tile> &launchTiles);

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
        std::declval<const std::vector<uint32_t> &>(), std::declval<std::vector<uint32_t> &>(),
        std::declval<std::vector<uint32_t> &>()))>> : std::true_type {};

template <class Ctx>
Ctx g_ctx;
template <class Ctx>
std::vector<uint8_t> g_opPrepared;
template <class Ctx>
int32_t *g_scoreboard = nullptr;
template <class Ctx>
int32_t *g_scoreboardProgress = nullptr;

enum class OpPrepareStatus : uint8_t {
    Waiting,
    Running,
    Finished,
};

struct Runtime {
    std::vector<uint32_t> readyGlobals;
    std::vector<uint32_t> readyTiles;
    std::vector<uint32_t> launchTiles;
    std::vector<uint32_t> completeTiles;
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
    g_opPrepared<Ctx> = std::vector<uint8_t>(static_cast<size_t>(g_ctx<Ctx>.opCount), 0);
    g_scoreboard<Ctx> = g_ctx<Ctx>.scoreboard;
    g_scoreboardProgress<Ctx> = g_ctx<Ctx>.scoreboardProgress;
    return true;
}

template <class Ctx>
inline void collectInitialReady(std::vector<uint32_t> &readyTiles) {
    readyTiles.clear();
    if (g_ctx<Ctx>.readyTiles && g_ctx<Ctx>.readyTileCount > 0) {
        readyTiles.reserve(g_ctx<Ctx>.readyTileCount);
        readyTiles.insert(readyTiles.end(), g_ctx<Ctx>.readyTiles, g_ctx<Ctx>.readyTiles + g_ctx<Ctx>.readyTileCount);
        return;
    }
    if (!g_ctx<Ctx>.scoreboard) {
        return;
    }
    for (uint32_t i = 0; i < g_ctx<Ctx>.totalTileCount; ++i) {
        if (g_ctx<Ctx>.scoreboard[i] == 0) {
            readyTiles.push_back(i);
        }
    }
}

template <class Ctx>
inline void satisfyOutgoing(int tileGlobal, std::vector<uint32_t> &readyTiles, bool bringTile) {
    const auto &tile = g_ctx<Ctx>.tiles[tileGlobal];
    auto tos = g_ctx<Ctx>.edges + tile.offset;
    if (bringTile) {
        readyTiles.reserve(readyTiles.size() + tile.count);
        readyTiles.insert(readyTiles.end(), tos, tos + tile.count);
        return;
    }
    for (uint32_t i = 0; i < tile.count; ++i) {
        auto to = tos[i];
        if (to >= g_ctx<Ctx>.totalTileCount) {
            continue;
        }
        const int target = g_scoreboard<Ctx>[to];
        auto v = atomic_add(g_scoreboardProgress<Ctx> + to, 1);
        if (v == target) {
            if (g_ctx<Ctx>.tiles[to].opId != UINT16_MAX) {
                readyTiles.push_back(to);
            } else {
                satisfyOutgoing<Ctx>(to, readyTiles, g_ctx<Ctx>.tiles[to].tileId == 1);
            }
            g_scoreboardProgress<Ctx>[to] = 0;
        }
    }
}

template <class Ctx>
inline void collectPostReady(int opId, const std::vector<int> &tileIds,
    std::vector<uint32_t> &readyTiles) {
    if (opId < 0 || static_cast<uint32_t>(opId) >= g_ctx<Ctx>.opCount) {
        return;
    }
    const int baseIndex = static_cast<int>(g_ctx<Ctx>.ops[opId].baseIndex);
    for (int tileId : tileIds) {
        if (tileId < 0) {
            continue;
        }
        satisfyOutgoing<Ctx>(baseIndex + tileId, readyTiles, false);
    }
}

template <class Policy, class Ctx>
inline void maybeTileReady(const std::vector<uint32_t> &readyTiles,
    std::vector<uint32_t> &launchTiles, std::vector<uint32_t> &completeTiles) {
    if constexpr (hasTileReady<Policy, Ctx>::value) {
        Policy::tileReady(g_ctx<Ctx>, readyTiles, launchTiles, completeTiles);
    } else {
        launchTiles.insert(launchTiles.end(), readyTiles.begin(), readyTiles.end());
    }
}

template <class Policy, class Ctx>
inline void seedReadyGlobals(Runtime &runtime, int opId, const std::vector<int> &tileIds) {
    runtime.readyTiles.clear();

    if (opId == -1) {
        collectInitialReady<Ctx>(runtime.readyTiles);
        return;
    }
    collectPostReady<Ctx>(opId, tileIds, runtime.readyTiles);
}

template <class Policy, class Ctx>
inline void prepareOpsForBatch(std::vector<uint32_t> &readyTiles) {
    if constexpr (hasOpPrepare<Policy, Ctx>::value) {
        for (const auto &index : readyTiles) {
            const auto &tile = g_ctx<Ctx>.tiles[index];
            if (tile.opId >= g_opPrepared<Ctx>.size()) {
                continue;
            }
            if (g_ctx<Ctx>.ops[tile.opId].opPrepareImplIndex == -1) {
                continue;
            }
            if (g_opPrepared<Ctx>[tile.opId] == static_cast<uint8_t>(OpPrepareStatus::Finished)) {
                continue;
            }
            auto expected = static_cast<uint8_t>(OpPrepareStatus::Waiting);
            auto desired = static_cast<uint8_t>(OpPrepareStatus::Running);
            if (__atomic_compare_exchange_n(&(g_opPrepared<Ctx>[tile.opId]), &expected, desired, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                Policy::opPrepare(tile.opId, g_ctx<Ctx>);
                g_opPrepared<Ctx>[tile.opId] = static_cast<uint8_t>(OpPrepareStatus::Finished);
            } else {
                while (g_opPrepared<Ctx>[tile.opId] != static_cast<uint8_t>(OpPrepareStatus::Finished)) {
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
    for (auto &index : runtime.launchTiles) {
        // p_debug("begin to launch %d-%d", tile.opId, tile.tileId);
        const auto &tile = g_ctx<Ctx>.tiles[index];
        lazyTileLaunch(tile.opId, tile.tileId, g_ctx<Ctx>.ops[tile.opId].totalTiles, nullptr);
    }
    if (!runtime.completeTiles.empty()) {
        cacheTileLaunch();
    }
}

template <class Policy, class Ctx>
inline void finalizeCompletedTiles(Runtime &runtime) {
    runtime.readyTiles.clear();
    for (const auto &index : runtime.completeTiles) {
        const auto &tile = g_ctx<Ctx>.tiles[index];
        auto baseIndex = g_ctx<Ctx>.ops[tile.opId].baseIndex;
        satisfyOutgoing<Ctx>(baseIndex + tile.tileId, runtime.readyTiles, false);
    }
}

template <class Policy, class Ctx>
inline void drainReadyBatches(Runtime &runtime) {
    while (!runtime.readyTiles.empty()) {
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

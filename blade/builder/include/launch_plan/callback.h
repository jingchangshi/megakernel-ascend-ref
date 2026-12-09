#pragma once

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>
#include <thread>

#include "common/atomic.h"
#include "launch_plan/cb_ctx.h"
#include "logger.h"

extern "C" {
#ifndef MK_CALLBACK_CUSTOM_HOOKS
__attribute__((weak)) int lazyTileLaunch(int opId, int tileId, int tileCnt, void *data, void *dependInfo) {
    return 0;
}

__attribute__((weak)) int dispatchTask(int opId, int tileId, int tileCnt, void *data, void *dependInfo) {
    return 0;
}

__attribute__((weak)) int notifyDispatch(int requireThreadId) {
    return 0;
}
#else
int lazyTileLaunch(int opId, int tileId, int tileCnt, void *data, void *dependInfo);
int dispatchTask(int opId, int tileId, int tileCnt, void *data, void *dependInfo);
int notifyDispatch(int requireThreadId);
#endif
}

namespace mk {

using CbFunc = int (*)(void *ctx, int opId, const std::vector<int> &tileIds, int tileCount, int threadId, int totalThread);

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
        std::declval<std::vector<uint32_t> &>(), std::declval<std::vector<uint32_t> &>(),
        std::declval<std::vector<uint32_t> &>()))>> : std::true_type {};

// Optional event hook for policies that derive a sparse ready set directly
// from a completed producer instead of expanding all static outgoing edges.
template <class Policy, class Ctx, class = void>
struct hasPostTileComplete : std::false_type {};

template <class Policy, class Ctx>
struct hasPostTileComplete<Policy, Ctx,
    std::void_t<decltype(Policy::postTileComplete(
        std::declval<Ctx &>(), std::declval<int>(),
        std::declval<const std::vector<int> &>(),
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

struct DispatchInfo {
    uint8_t status;
    int mergeId;
    int finishId;
    Runtime *dispatchRuntime;
};

template <class Ctx>
std::vector<Runtime> g_runtimes;
template <class Ctx>
DispatchInfo g_dispatchInfo;

template <class Ctx>
inline bool deserializePolicyCtx(Ctx &dst, const void *rawCtx) {
    static_assert(std::is_base_of_v<CbCtxBase, Ctx>, "Ctx must derive from CbCtxBase");
    static_assert(std::is_trivially_copyable_v<Ctx>, "Ctx must be trivially copyable");
    return dst.deserialize(rawCtx);
}

template <class Policy, class Ctx>
inline bool initGlobalParams(const void *rawCtx, int opId, int totalThread) {
    if (opId != -1) {
        return true;
    }
    if (!deserializePolicyCtx(g_ctx<Ctx>, rawCtx)) {
        return false;
    }
    g_ctx<Ctx>.SetCounterSyncInfo();

    if constexpr (hasOpPrepare<Policy, Ctx>::value) {
        // Reuse the allocation across forwards. Policies without opPrepare do
        // not need this state at all.
        g_opPrepared<Ctx>.assign(static_cast<size_t>(g_ctx<Ctx>.opCount), 0);
    }
    g_scoreboard<Ctx> = g_ctx<Ctx>.scoreboard;
    g_scoreboardProgress<Ctx> = g_ctx<Ctx>.scoreboardProgress;
    if (g_scoreboardProgress<Ctx> && g_ctx<Ctx>.totalTileCount > 0) {
        std::memset(g_scoreboardProgress<Ctx>, 0,
                    static_cast<size_t>(g_ctx<Ctx>.totalTileCount) * sizeof(int32_t));
    }
    g_runtimes<Ctx>.resize(totalThread);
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
    const auto *tiles = g_ctx<Ctx>.tiles;
    const auto *edges = g_ctx<Ctx>.edges;
    const auto totalTileCount = g_ctx<Ctx>.totalTileCount;
    const int *scoreboard = g_scoreboard<Ctx>;
    int32_t *scoreboardProgress = g_scoreboardProgress<Ctx>;
    const auto &tile = tiles[tileGlobal];
    auto tos = edges + tile.offset;
    if (bringTile) {
        readyTiles.reserve(readyTiles.size() + tile.count);
        readyTiles.insert(readyTiles.end(), tos, tos + tile.count);
        return;
    }
    for (uint32_t i = 0; i < tile.count; ++i) {
        auto to = tos[i];
        if (to >= totalTileCount) {
            continue;
        }
        const int target = scoreboard[to];
        if (target == 1 || target == atomic_add(g_scoreboardProgress<Ctx> + to, 1)) {
            __atomic_store_n(scoreboardProgress + to, 0, __ATOMIC_RELEASE);
            if (tiles[to].opId != UINT16_MAX) {
                readyTiles.push_back(to);
            } else {
                satisfyOutgoing<Ctx>(to, readyTiles, tiles[to].tileId == 1);
            }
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
inline void seedReadyGlobals(Runtime &runtime, int opId, const std::vector<int> &tileIds) {
    runtime.readyTiles.clear();

    if (opId == -1) {
        collectInitialReady<Ctx>(runtime.readyTiles);
        return;
    }
    if constexpr (hasPostTileComplete<Policy, Ctx>::value) {
        if (Policy::postTileComplete(
                g_ctx<Ctx>, opId, tileIds, runtime.readyTiles)) {
            return;
        }
    }
    collectPostReady<Ctx>(opId, tileIds, runtime.readyTiles);
}

template <class Policy, class Ctx>
inline void prepareOpsForBatch(std::vector<uint32_t> &readyTiles) {
    if constexpr (hasOpPrepare<Policy, Ctx>::value) {
        auto *opPrepared = g_opPrepared<Ctx>.data();
        const auto opPreparedSize = g_opPrepared<Ctx>.size();
        const auto *tiles = g_ctx<Ctx>.tiles;
        const auto *ops = g_ctx<Ctx>.ops;
        const auto Finished = static_cast<uint8_t>(OpPrepareStatus::Finished);
        const auto Running = static_cast<uint8_t>(OpPrepareStatus::Running);
        for (const auto &index : readyTiles) {
            const auto opId = tiles[index].opId;
            if (opId >= opPreparedSize) {
                continue;
            }
            if (ops[opId].opPrepareImplIndex == -1) {
                continue;
            }
            if (__atomic_load_n(opPrepared + opId, __ATOMIC_ACQUIRE) == Finished) {
                continue;
            }
            auto expected = static_cast<uint8_t>(OpPrepareStatus::Waiting);
            auto desired = Running;
            if (__atomic_compare_exchange_n(opPrepared + opId, &expected, desired, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
                Policy::opPrepare(opId, g_ctx<Ctx>);
                __atomic_store_n(opPrepared + opId, Finished, __ATOMIC_RELEASE);
            } else {
                while (__atomic_load_n(opPrepared + opId, __ATOMIC_ACQUIRE) != Finished) {
                    std::this_thread::yield();
                }
            }
        }
    }
}

template <class Policy, class Ctx>
inline void runTileReadyPolicy(Runtime &runtime) {
    runtime.launchTiles.clear();
    runtime.completeTiles.clear();
    if constexpr (hasTileReady<Policy, Ctx>::value) {
        Policy::tileReady(g_ctx<Ctx>, runtime.readyTiles, runtime.launchTiles, runtime.completeTiles);
    } else {
        runtime.launchTiles.swap(runtime.readyTiles);
    }
}

template <class Policy, class Ctx>
inline void launch(Runtime &runtime) {
    // dispatchLaunchTiles(runtime.launchTiles);
    const auto *tiles = g_ctx<Ctx>.tiles;
    const auto *ops = g_ctx<Ctx>.ops;
    const auto *counterSyncInfo = g_ctx<Ctx>.counterSyncInfo;
    for (auto &index : runtime.launchTiles) {
        // p_debug("begin to launch %d-%d", tile.opId, tile.tileId);
        const auto &tile = tiles[index];
        const auto opId = tile.opId;
        const auto tileId = tile.tileId;
        lazyTileLaunch(opId, tileId, ops[opId].totalTiles, nullptr,
                     (void *)(&(counterSyncInfo[ops[opId].baseIndex + tileId])));
    }
    runtime.launchTiles.clear();
}

template <class Policy, class Ctx>
inline void finalizeCompletedTiles(Runtime &runtime) {
    runtime.readyTiles.clear();
    for (const auto &index : runtime.completeTiles) {
        satisfyOutgoing<Ctx>(index, runtime.readyTiles, false);
    }
}

template <class Policy, class Ctx>
inline bool DispatchReadyTile(Runtime &runtime, int opId, int threadId) {
    return false;
}

template <class  Policy, class  Ctx>
inline void handleDispatchedReadyTiles(int threadId, int totalThread) {
    auto &runtime = g_runtimes<Ctx>[threadId];
    runtime.readyTiles.clear();
    runtime.launchTiles.clear();
    runtime.completeTiles.clear();
    if (g_dispatchInfo<Ctx>.dispatchRuntime == nullptr) {
        __atomic_fetch_add(&(g_dispatchInfo<Ctx>.mergeId), 1, __ATOMIC_RELEASE);
        while (__atomic_load_n(&(g_dispatchInfo<Ctx>.mergeId), __ATOMIC_ACQUIRE) != totalThread) {
            std::this_thread::yield();
        }
        return;
    }
    auto &dispatchRuntime = *(g_dispatchInfo<Ctx>.dispatchRuntime);
    int readyTileNum = static_cast<int>(dispatchRuntime.readyTiles.size());
    int mean = readyTileNum / totalThread;
    int remain = readyTileNum % totalThread;
    int startIndex = threadId * mean + std::min(remain, threadId);
    int endIndex = startIndex + mean + (remain > threadId ? 1 : 0);
    if (startIndex != endIndex) {
        runtime.readyTiles.insert(runtime.readyTiles.end(), dispatchRuntime.readyTiles.begin() + startIndex, dispatchRuntime.readyTiles.begin() + endIndex);
        prepareOpsForBatch<Policy, Ctx>(runtime.readyTiles);
        if constexpr (hasTileReady<Policy, Ctx>::value) {
            Policy::tileReady(g_ctx<Ctx>, runtime.readyTiles, runtime.launchTiles, runtime.completeTiles);
        } else {
            runtime.launchTiles.swap(runtime.readyTiles);
        }
    }
    runtime.readyTiles.clear();
    __atomic_fetch_add(&(g_dispatchInfo<Ctx>.mergeId), 1, __ATOMIC_RELEASE);
    while (__atomic_load_n(&(g_dispatchInfo<Ctx>.mergeId), __ATOMIC_ACQUIRE) != totalThread) {
        std::this_thread::yield();
    }
}

template <class  Policy, class  Ctx>
inline void handleDispatchedLaunchTiles(int threadId, int totalThread) {
    const auto &runtimes = g_runtimes<Ctx>;
    const int numRuntimes = static_cast<int>(runtimes.size());
    int launchTileNum = 0;
    for (int i = 0; i < numRuntimes; ++i) {
        launchTileNum += static_cast<int>(runtimes[i].launchTiles.size());
    }
    int mean = launchTileNum / totalThread;
    int remain = launchTileNum % totalThread;
    int startIndex = threadId * mean + std::min(remain, threadId);
    int endIndex = startIndex + mean + (remain > threadId ? 1 : 0);
    if (startIndex == endIndex) {
        return;
    }
    const auto *tiles = g_ctx<Ctx>.tiles;
    const auto *ops = g_ctx<Ctx>.ops;
    const auto *counterSyncInfo = g_ctx<Ctx>.counterSyncInfo;
    int index = 0;
    for (int i = 0; i < numRuntimes; ++i) {
        const auto &tilesVec = runtimes[i].launchTiles;
        const int sz = static_cast<int>(tilesVec.size());
        const int runtimeEnd = index + sz;
        if (runtimeEnd <= startIndex) {
            index = runtimeEnd;
            continue;
        }
        const int localStart = startIndex > index ? (startIndex - index) : 0;
        const int localEnd = endIndex - index < sz ? (endIndex - index) : sz;
        for (int li = localStart; li < localEnd; ++li) {
            const auto tileIndex = tilesVec[li];
            const auto &tile = tiles[tileIndex];
            const auto opId = tile.opId;
            const auto tileId = tile.tileId;
            dispatchTask(opId, tileId, ops[opId].totalTiles, nullptr,
                         (void *)(&(counterSyncInfo[ops[opId].baseIndex + tileId])));
        }
        index = runtimeEnd;
        if (index >= endIndex) {
            break;
        }
    }
}

template <class  Policy, class  Ctx>
inline void handleDispatchedCompleteTiles(Runtime &runtime, int threadId, int totalThread) {
    runtime.readyTiles.clear();
    runtime.completeTiles.clear();
    const auto &runtimes = g_runtimes<Ctx>;
    const int numRuntimes = static_cast<int>(runtimes.size());
    int completeTileNum = 0;
    for (int i = 0; i < numRuntimes; ++i) {
        completeTileNum += static_cast<int>(runtimes[i].completeTiles.size());
    }
    int mean = completeTileNum / totalThread;
    int remain = completeTileNum % totalThread;
    int startIndex = threadId * mean + std::min(remain, threadId);
    int endIndex = startIndex + mean + (remain > threadId ? 1 : 0);
    if (startIndex == endIndex) {
        return;
    }
    int index = 0;
    for (int i = 0; i < numRuntimes; ++i) {
        const auto &tiles = runtimes[i].completeTiles;
        const int sz = static_cast<int>(tiles.size());
        const int runtimeEnd = index + sz;
        if (runtimeEnd <= startIndex) {
            index = runtimeEnd;
            continue;
        }
        const int localStart = startIndex > index ? (startIndex - index) : 0;
        const int localEnd = endIndex - index < sz ? (endIndex - index) : sz;
        for (int li = localStart; li < localEnd; ++li) {
            satisfyOutgoing<Ctx>(tiles[li], runtime.readyTiles, false);
        }
        index = runtimeEnd;
        if (index >= endIndex) {
            break;
        }
    }
    prepareOpsForBatch<Policy, Ctx>(runtime.readyTiles);
    runTileReadyPolicy<Policy, Ctx>(runtime);
    launch<Policy, Ctx>(runtime);
    while (!runtime.completeTiles.empty()) {
        finalizeCompletedTiles<Policy, Ctx>(runtime);
        prepareOpsForBatch<Policy, Ctx>(runtime.readyTiles);
        runTileReadyPolicy<Policy, Ctx>(runtime);
        launch<Policy, Ctx>(runtime);
    }
}

template <class Policy, class Ctx>
inline void drainReadyBatches(Runtime &runtime, int opId, int threadId, int totalThread) {
    if (runtime.readyTiles.empty()) {
        return;
    }
    auto dispatch = DispatchReadyTile<Policy, Ctx>(runtime, opId, threadId);
    if (unlikely(dispatch)) {
        handleDispatchedReadyTiles<Policy, Ctx>(threadId, totalThread);
        handleDispatchedLaunchTiles<Policy, Ctx>(threadId, totalThread);
        handleDispatchedCompleteTiles<Policy, Ctx>(runtime, threadId, totalThread);
        // Keep the shared Runtime vectors and dispatch state alive until every
        // AICPU callback has finished consuming this round.  Without this
        // barrier the initiator can publish a new round while peers are still
        // reading the previous one.
        __atomic_fetch_add(&(g_dispatchInfo<Ctx>.finishId), 1, __ATOMIC_RELEASE);
        while (__atomic_load_n(&(g_dispatchInfo<Ctx>.finishId), __ATOMIC_ACQUIRE) != totalThread) {
            std::this_thread::yield();
        }
        g_dispatchInfo<Ctx>.dispatchRuntime = nullptr;
        __atomic_store_n(&(detail::g_dispatchInfo<Ctx>.status), static_cast<uint8_t>(detail::OpPrepareStatus::Waiting), __ATOMIC_RELEASE);
    } else {
        do {
            prepareOpsForBatch<Policy, Ctx>(runtime.readyTiles);
            runTileReadyPolicy<Policy, Ctx>(runtime);
            launch<Policy, Ctx>(runtime);
            finalizeCompletedTiles<Policy, Ctx>(runtime);
        } while (!runtime.readyTiles.empty());
    }
}
} // namespace detail

template <class Policy, class Ctx>
int runPolicyCallback(
    void *rawCtx, int opId, const std::vector<int> &tileIds, int tileCount, int threadId, int totalThread) {
    static_assert(std::is_base_of_v<CbCtxBase, Ctx>, "Ctx must derive from CbCtxBase");
    static_assert(std::is_trivially_copyable_v<Ctx>, "Ctx must be trivially copyable");

    static thread_local detail::Runtime runtime;
    if (!detail::initGlobalParams<Policy, Ctx>(rawCtx, opId, totalThread)) {
        return -1;
    }

    if (opId != -2) {
        detail::seedReadyGlobals<Policy, Ctx>(runtime, opId, tileIds);
        detail::drainReadyBatches<Policy, Ctx>(runtime, opId, threadId, totalThread);
    } else {
        // process dispatched tasks.
        // 本分支只被非发起线程进入: notifyDispatch(requireThreadId) 只对 i != requireThreadId
        // 的线程置 dispatchSignal=1, 发起线程自身 dispatchSignal=0 故不会进 opId==-2。
        detail::handleDispatchedReadyTiles<Policy, Ctx>(threadId, totalThread);
        detail::handleDispatchedLaunchTiles<Policy, Ctx>(threadId, totalThread);
        detail::handleDispatchedCompleteTiles<Policy, Ctx>(runtime, threadId, totalThread);
        // 非发起线程处理完后只需递增 finishId 让发起线程观察到 totalThread 即可,
        // 自身无需自旋等待: 它不重置任何 dispatch 状态, 也不会在同一轮内再次进入。
        // 发起线程在 drainReadyBatches 中自旋到 finishId==totalThread 后才 reset status/dispatchRuntime,
        // 所以这里的 fetch_add(RELEASE) 保证本线程对 runtime 向量的所有读已完成, 发起线程看到
        // finishId==totalThread 时即可安全回收。移除非发起线程的自旋省去每轮一次 yield 空转。
        __atomic_fetch_add(&(detail::g_dispatchInfo<Ctx>.finishId), 1, __ATOMIC_RELEASE);
    }

    (void)tileCount;
    return 0;
}

} // namespace mk

#define MK_DEFINE_CALLBACK_ENTRY(PolicyType, CtxType)                                                                     \
    extern "C" int cbFunc(                                                                                                \
        void *rawCtx, int opId, const std::vector<int> &tileIds, int tileCount, int threadId, int totalThread) {          \
        return ::mk::runPolicyCallback<PolicyType, CtxType>(rawCtx, opId, tileIds, tileCount, threadId, totalThread);     \
    }                                                                                                                     \
    static_assert(std::is_same_v<decltype(&cbFunc), ::mk::CbFunc>,                                                        \
        "plugin entry must match mk::CbFunc")

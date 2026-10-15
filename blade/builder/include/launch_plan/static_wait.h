#pragma once

#include <array>
#include <unordered_set>

#include "launch_plan/static_sync.h"

namespace mk {

struct StaticWaitStats {
    uint64_t checks{0};
    uint64_t removed{0};
};

// Only rewrite a private upload copy, after validating the immutable queues.
// Graph counters are reset once before each launch and only decremented by
// producers. Once a lane has observed zero, later reads on that lane are
// redundant. A MIX task shares metadata across lanes: remove a wait only when
// EVERY participating lane has already observed that counter earlier.
inline StaticWaitStats coalesceStaticWaits(CbCtxBase &ctx, const StaticSchedule &schedule) {
    const uint32_t count = ctx.totalTileCount;
    const uint64_t counterBytes = uint64_t(count) * COUNTER_INTERVAL;
    const auto laneCounts = detail::staticQueueLaneCounts(ctx, schedule);
    std::vector<std::array<uint32_t, MY_COUNTER_MAX_NUM>> covered(count);
    for (size_t cid = 0; cid + 1 < schedule.offsets.size(); ++cid) {
        std::unordered_set<uint32_t> observed;
        for (uint32_t j = schedule.offsets[cid]; j < schedule.offsets[cid + 1]; ++j) {
            const uint32_t id = schedule.tiles[j];
            const auto &info = ctx.counterSyncInfo[id];
            if (info.myCount > MY_COUNTER_MAX_NUM || info.skipPreDispatch || info.nextTileSkipPreDispatch)
                throw std::invalid_argument("Static wait coalescing requires complete dependency waits");
            for (uint16_t k = 0; k < info.myCount; ++k) {
                const uint32_t offset = info.myCounter[k];
                if (offset % COUNTER_INTERVAL || offset >= counterBytes)
                    throw std::invalid_argument("Invalid static wait counter");
                if (!observed.insert(offset).second)
                    ++covered[id][k];
            }
        }
    }
    StaticWaitStats stats;
    auto *infos = const_cast<HostCounterSyncInfo *>(ctx.counterSyncInfo);
    for (uint32_t id = 0; id < count; ++id) {
        if (ctx.tiles[id].opId == UINT16_MAX)
            continue;
        auto &info = infos[id];
        stats.checks += uint64_t(info.myCount) * laneCounts[id];
        uint16_t kept = 0;
        for (uint16_t k = 0; k < info.myCount; ++k) {
            if (covered[id][k] == laneCounts[id])
                stats.removed += laneCounts[id];
            else
                info.myCounter[kept++] = info.myCounter[k];
        }
        info.myCount = kept;
    }
    return stats;
}

} // namespace mk

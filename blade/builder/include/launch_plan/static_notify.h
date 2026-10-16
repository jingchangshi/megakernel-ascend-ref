#pragma once

#include "launch_plan/static_schedule.h"
#include <unordered_map>

namespace mk {

struct StaticNotifyStats {
    uint64_t updates{0};
    uint64_t removed{0};
};

// Operates only on a private, mutable copy of the serialized static context.
// Keep the last contributor to each counter on each physical lane. Earlier
// contributors on that lane are ordered before it by the immutable queue.
// A MIX tile is removed only if ALL of its lanes have a later contributor.
inline StaticNotifyStats coalesceStaticNotifications(CbCtxBase &ctx, const StaticSchedule &schedule) {
    const uint32_t count = ctx.totalTileCount;
    const uint64_t counterBytes = uint64_t(count) * COUNTER_INTERVAL;
    const uint64_t depBase = 2 * counterBytes;
    if (!ctx.counters || !ctx.countersCopy || !ctx.counterSyncInfo ||
        (ctx.edgeCount && !ctx.counterDepList) || schedule.offsets.empty() ||
        schedule.offsets.back() != schedule.tiles.size())
        throw std::invalid_argument("Incomplete static notification context");
    std::vector<std::vector<uint32_t>> lanes(count);
    std::vector<uint32_t> begin(count, 0);
    for (uint32_t cid = 0; cid + 1 < schedule.offsets.size(); ++cid) {
        if (schedule.offsets[cid] > schedule.offsets[cid + 1])
            throw std::invalid_argument("Invalid static notification queue");
        for (uint32_t j = schedule.offsets[cid]; j < schedule.offsets[cid + 1]; ++j) {
            const auto id = schedule.tiles[j];
            if (id >= count || ctx.tiles[id].opId == UINT16_MAX)
                throw std::invalid_argument("Invalid static notification tile");
            lanes[id].push_back(cid);
        }
    }
    std::vector<int64_t> contributions(count, 0);
    for (uint32_t id = 0; id < count; ++id) {
        if (ctx.tiles[id].opId == UINT16_MAX)
            continue;
        const auto &info = ctx.counterSyncInfo[id];
        if (lanes[id].size() != 1 && lanes[id].size() != 3)
            throw std::invalid_argument("Invalid static producer lane count");
        if (info.depListOffset < depBase || (info.depListOffset - depBase) % sizeof(uint32_t))
            throw std::invalid_argument("Invalid static notification offset");
        const uint64_t start = (info.depListOffset - depBase) / sizeof(uint32_t);
        if (start > ctx.edgeCount || info.depCount > ctx.edgeCount - start)
            throw std::invalid_argument("Invalid static notification range");
        begin[id] = static_cast<uint32_t>(start);
        for (uint16_t j = 0; j < info.depCount; ++j) {
            const uint32_t offset = ctx.counterDepList[begin[id] + j];
            if (offset % COUNTER_INTERVAL || offset >= counterBytes)
                throw std::invalid_argument("Invalid static notification counter");
            contributions[offset / COUNTER_INTERVAL] += lanes[id].size();
        }
    }
    constexpr uint32_t stride = COUNTER_INTERVAL / sizeof(int32_t);
    for (uint32_t dst = 0; dst < count; ++dst)
        if (ctx.counters[dst * stride] != contributions[dst] ||
            ctx.countersCopy[dst * stride] != contributions[dst])
            throw std::invalid_argument("Static counter contributions do not match initialization");

    std::vector<std::unordered_map<uint32_t, uint32_t>> last(schedule.offsets.size() - 1);
    for (uint32_t cid = 0; cid < last.size(); ++cid)
        for (uint32_t j = schedule.offsets[cid]; j < schedule.offsets[cid + 1]; ++j) {
            const uint32_t id = schedule.tiles[j];
            const auto &info = ctx.counterSyncInfo[id];
            for (uint16_t k = 0; k < info.depCount; ++k)
                last[cid][ctx.counterDepList[begin[id] + k]] = id;
        }
    // Build the rewrite before mutating metadata; input dep ranges can share
    // storage, and no decision may depend on a partially rewritten list.
    std::vector<std::vector<uint32_t>> kept(count);
    StaticNotifyStats stats;
    for (uint32_t id = 0; id < count; ++id) {
        if (ctx.tiles[id].opId == UINT16_MAX)
            continue;
        const auto &info = ctx.counterSyncInfo[id];
        for (uint16_t j = 0; j < info.depCount; ++j) {
            const uint32_t dst = ctx.counterDepList[begin[id] + j];
            stats.updates += lanes[id].size();
            bool retain = false;
            for (auto cid : lanes[id])
                retain |= last[cid].at(dst) == id;
            if (retain)
                kept[id].push_back(dst);
            else {
                stats.removed += lanes[id].size();
                contributions[dst / COUNTER_INTERVAL] -= lanes[id].size();
            }
        }
    }
    // Repack inside the existing edge-count allocation; graph edges and
    // scoreboard remain untouched. Counter reads keep their original offsets.
    auto *deps = const_cast<uint32_t *>(ctx.counterDepList);
    auto *infos = const_cast<HostCounterSyncInfo *>(ctx.counterSyncInfo);
    uint32_t cursor = 0;
    for (uint32_t id = 0; id < count; ++id) {
        if (ctx.tiles[id].opId == UINT16_MAX)
            continue;
        infos[id].depListOffset = static_cast<uint32_t>(depBase + cursor * sizeof(uint32_t));
        infos[id].depCount = static_cast<uint16_t>(kept[id].size());
        for (auto dst : kept[id])
            deps[cursor++] = dst;
    }
    for (uint32_t dst = 0; dst < count; ++dst)
        ctx.counters[dst * stride] = ctx.countersCopy[dst * stride] = static_cast<int32_t>(contributions[dst]);
    return stats;
}

} // namespace mk

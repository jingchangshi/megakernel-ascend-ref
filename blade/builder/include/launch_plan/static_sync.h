#pragma once

#include "launch_plan/static_schedule.h"

namespace mk::detail {

// Shared validation for the host-only static synchronization passes. Each
// pass inspects its current private image: previous rewrites may have changed
// waits, notification ranges and initial counter values.
inline std::vector<uint32_t> staticQueueLaneCounts(
    const CbCtxBase &ctx, const StaticSchedule &schedule) {
    const uint32_t count = ctx.totalTileCount;
    if ((count && (!ctx.tiles || !ctx.counterSyncInfo)) || schedule.offsets.empty() ||
        schedule.offsets.front() != 0 || schedule.offsets.back() != schedule.tiles.size())
        throw std::invalid_argument("Incomplete static synchronization queues");
    std::vector<uint32_t> lanes(count, 0), lastLane(count, UINT32_MAX);
    for (size_t lane = 0; lane + 1 < schedule.offsets.size(); ++lane) {
        if (schedule.offsets[lane] > schedule.offsets[lane + 1] ||
            schedule.offsets[lane + 1] > schedule.tiles.size())
            throw std::invalid_argument("Invalid static synchronization queue");
        for (uint32_t j = schedule.offsets[lane]; j < schedule.offsets[lane + 1]; ++j) {
            const uint32_t id = schedule.tiles[j];
            if (id >= count || ctx.tiles[id].opId == UINT16_MAX || lastLane[id] == lane)
                throw std::invalid_argument("Invalid static synchronization tile");
            lastLane[id] = static_cast<uint32_t>(lane);
            ++lanes[id];
        }
    }
    for (uint32_t id = 0; id < count; ++id)
        if (ctx.tiles[id].opId != UINT16_MAX && lanes[id] != 1 && lanes[id] != 3)
            throw std::invalid_argument("Invalid static synchronization lane coverage");
    return lanes;
}

struct StaticSyncMetadata {
    std::vector<uint32_t> lanes;
    std::vector<uint32_t> depStarts;
    std::vector<int64_t> contributions;
};

inline StaticSyncMetadata inspectStaticSynchronization(
    const CbCtxBase &ctx, const StaticSchedule &schedule) {
    const uint32_t count = ctx.totalTileCount;
    const uint64_t counterBytes = uint64_t(count) * COUNTER_INTERVAL;
    const uint64_t depBase = 2 * counterBytes;
    if ((count && (!ctx.counters || !ctx.countersCopy)) ||
        (ctx.edgeCount && !ctx.counterDepList))
        throw std::invalid_argument("Incomplete static synchronization counters");
    StaticSyncMetadata metadata{staticQueueLaneCounts(ctx, schedule),
        std::vector<uint32_t>(count, 0), std::vector<int64_t>(count, 0)};
    auto validateOffset = [&](uint32_t offset) {
        if (offset % COUNTER_INTERVAL || offset >= counterBytes)
            throw std::invalid_argument("Invalid static synchronization counter offset");
    };
    for (uint32_t id = 0; id < count; ++id) {
        if (ctx.tiles[id].opId == UINT16_MAX)
            continue;
        const auto &info = ctx.counterSyncInfo[id];
        if (info.myCount > MY_COUNTER_MAX_NUM || info.skipPreDispatch ||
            info.nextTileSkipPreDispatch || info.depListOffset < depBase ||
            (info.depListOffset - depBase) % sizeof(uint32_t))
            throw std::invalid_argument("Invalid static synchronization metadata");
        const uint64_t start = (info.depListOffset - depBase) / sizeof(uint32_t);
        if (start > ctx.edgeCount || info.depCount > ctx.edgeCount - start)
            throw std::invalid_argument("Invalid static synchronization notification range");
        metadata.depStarts[id] = static_cast<uint32_t>(start);
        for (uint16_t k = 0; k < info.myCount; ++k)
            validateOffset(info.myCounter[k]);
        for (uint16_t k = 0; k < info.depCount; ++k) {
            const uint32_t offset = ctx.counterDepList[start + k];
            validateOffset(offset);
            // Repeated entries and every MIX participant each decrement once.
            metadata.contributions[offset / COUNTER_INTERVAL] += metadata.lanes[id];
        }
    }
    constexpr uint32_t stride = COUNTER_INTERVAL / sizeof(int32_t);
    for (uint32_t counter = 0; counter < count; ++counter)
        if (ctx.counters[counter * stride] != metadata.contributions[counter] ||
            ctx.countersCopy[counter * stride] != metadata.contributions[counter])
            throw std::invalid_argument("Static counter contributors do not match initialization");
    return metadata;
}

} // namespace mk::detail

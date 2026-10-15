#pragma once

#include <unordered_map>

#include "launch_plan/static_sync.h"

namespace mk {

struct StaticCounterStats {
    uint64_t groupsBefore{0};
    uint64_t groupsAfter{0};
    uint64_t updatesRemoved{0};
    uint64_t waitChecksBefore{0};
    uint64_t waitChecksRemoved{0};
};

// Static consumers may own different counters with identical contributors.
// Share their completion condition without changing queues or operator calls.
// Keys are exact MULTISETS of producer tile IDs, not op IDs, measured times,
// hashes alone, or initial counter values. A MIX tile contributes on all its
// participating lanes. Only a private upload image may be modified here.
inline StaticCounterStats coalesceStaticCounters(CbCtxBase &ctx, const StaticSchedule &schedule) {
    const uint32_t count = ctx.totalTileCount;
    const uint64_t counterBytes = uint64_t(count) * COUNTER_INTERVAL;
    const uint64_t depBase = 2 * counterBytes;
    const auto metadata = detail::inspectStaticSynchronization(ctx, schedule);
    const auto &lanes = metadata.lanes;
    const auto &begin = metadata.depStarts;
    constexpr uint32_t stride = COUNTER_INTERVAL / sizeof(int32_t);
    std::vector<std::vector<uint32_t>> producers(count);
    StaticCounterStats stats;
    for (uint32_t id = 0; id < count; ++id) {
        if (ctx.tiles[id].opId == UINT16_MAX)
            continue;
        const auto &info = ctx.counterSyncInfo[id];
        stats.waitChecksBefore += uint64_t(info.myCount) * lanes[id];
        for (uint16_t k = 0; k < info.depCount; ++k)
            producers[ctx.counterDepList[begin[id] + k] / COUNTER_INTERVAL].push_back(id);
    }
    struct ProducerHash {
        size_t operator()(const std::vector<uint32_t> &key) const noexcept {
            size_t result = key.size();
            for (uint32_t producer : key)
                result ^= size_t(producer) + size_t{0x9e3779b9} + (result << 6) + (result >> 2);
            return result;
        }
    };
    std::unordered_map<std::vector<uint32_t>, uint32_t, ProducerHash> unique;
    std::vector<uint32_t> canonical(count);
    for (uint32_t counter = 0; counter < count; ++counter) {
        canonical[counter] = counter;
        if (producers[counter].empty())
            continue;
        ++stats.groupsBefore;
        auto &key = producers[counter];
        std::sort(key.begin(), key.end());
        const auto inserted = unique.emplace(key, counter);
        canonical[counter] = inserted.first->second;
        stats.groupsAfter += inserted.second;
    }
    // Construct all rewrites before touching shared source dep-list ranges.
    std::vector<std::vector<uint32_t>> waits(count), deps(count);
    uint64_t packedCount = 0;
    for (uint32_t id = 0; id < count; ++id) {
        if (ctx.tiles[id].opId == UINT16_MAX)
            continue;
        const auto &info = ctx.counterSyncInfo[id];
        for (uint16_t k = 0; k < info.myCount; ++k) {
            const uint32_t offset = canonical[info.myCounter[k] / COUNTER_INTERVAL] * COUNTER_INTERVAL;
            if (std::find(waits[id].begin(), waits[id].end(), offset) == waits[id].end())
                waits[id].push_back(offset);
            else
                stats.waitChecksRemoved += lanes[id];
        }
        for (uint16_t k = 0; k < info.depCount; ++k) {
            const uint32_t offset = ctx.counterDepList[begin[id] + k];
            // Equal multisets guarantee this producer already notifies the
            // canonical counter with the same multiplicity. Keep those
            // entries exactly, removing only notifications to alias counters.
            if (canonical[offset / COUNTER_INTERVAL] == offset / COUNTER_INTERVAL)
                deps[id].push_back(offset);
            else
                stats.updatesRemoved += lanes[id];
        }
        packedCount += deps[id].size();
    }
    if (packedCount > ctx.edgeCount || depBase + packedCount * sizeof(uint32_t) > UINT32_MAX)
        throw std::invalid_argument("Static canonical notifications exceed context capacity");
    auto *infos = const_cast<HostCounterSyncInfo *>(ctx.counterSyncInfo);
    auto *output = const_cast<uint32_t *>(ctx.counterDepList);
    uint32_t cursor = 0;
    for (uint32_t id = 0; id < count; ++id) {
        if (ctx.tiles[id].opId == UINT16_MAX)
            continue;
        auto &info = infos[id];
        info.myCount = static_cast<uint16_t>(waits[id].size());
        std::copy(waits[id].begin(), waits[id].end(), info.myCounter);
        info.depListOffset = static_cast<uint32_t>(depBase + uint64_t(cursor) * sizeof(uint32_t));
        info.depCount = static_cast<uint16_t>(deps[id].size());
        for (uint32_t offset : deps[id]) output[cursor++] = offset;
    }
    for (uint32_t counter = 0; counter < count; ++counter)
        if (canonical[counter] != counter)
            ctx.counters[counter * stride] = ctx.countersCopy[counter * stride] = 0;
    return stats;
}

} // namespace mk

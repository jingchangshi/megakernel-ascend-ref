#pragma once

#include <array>

#include "launch_plan/static_sync.h"

namespace mk {

struct StaticCompletionStats {
    uint64_t waitChecks{0};
    uint64_t waitChecksRemoved{0};
    uint64_t unreadCounters{0};
    uint64_t updatesRemoved{0};
};

// A completed single-lane tile and a fully observed counter both prove
// producer completion. Use only earlier facts on each immutable queue, and
// remove shared MIX waits only when EVERY participant has such a proof.
// Called on the private upload image after notification/counter coalescing.
inline StaticCompletionStats coalesceStaticCompletedDependencies(
    CbCtxBase &ctx, const StaticSchedule &schedule) {
    const uint32_t count = ctx.totalTileCount;
    const uint64_t counterBytes = uint64_t(count) * COUNTER_INTERVAL;
    const uint64_t depBase = 2 * counterBytes;
    const auto metadata = detail::inspectStaticSynchronization(ctx, schedule);
    const auto &lanes = metadata.lanes;
    const auto &begin = metadata.depStarts;
    constexpr uint32_t stride = COUNTER_INTERVAL / sizeof(int32_t);
    std::vector<std::vector<uint32_t>> producers(count);
    StaticCompletionStats stats;
    for (uint32_t id = 0; id < count; ++id) {
        if (ctx.tiles[id].opId == UINT16_MAX)
            continue;
        const auto &info = ctx.counterSyncInfo[id];
        stats.waitChecks += uint64_t(info.myCount) * lanes[id];
        for (uint16_t k = 0; k < info.depCount; ++k)
            producers[ctx.counterDepList[begin[id] + k] / COUNTER_INTERVAL].push_back(id);
    }
    // Completion proofs need a set, after multiplicity was validated above.
    for (auto &ids : producers) {
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    }

    std::vector<std::array<uint32_t, MY_COUNTER_MAX_NUM>> covered(count);
    std::vector<uint32_t> completed(count, 0);
    for (uint32_t cid = 0; cid + 1 < schedule.offsets.size(); ++cid) {
        const uint32_t epoch = cid + 1;
        for (uint32_t j = schedule.offsets[cid]; j < schedule.offsets[cid + 1]; ++j) {
            const uint32_t id = schedule.tiles[j];
            const auto &info = ctx.counterSyncInfo[id];
            for (uint16_t k = 0; k < info.myCount; ++k) {
                const auto &ids = producers[info.myCounter[k] / COUNTER_INTERVAL];
                // Keep empty/reset-only conditions unchanged. Each proof
                // concerns the complete producer set, never just its size.
                if (!ids.empty() && std::all_of(ids.begin(), ids.end(),
                        [&](uint32_t producer) { return completed[producer] == epoch; }))
                    ++covered[id][k];
                // Whether retained or proved earlier, this wait establishes
                // every contributor's completed kernel on the current lane.
                for (uint32_t producer : ids)
                    completed[producer] = epoch;
            }
            // ExecuteTile completes the kernel and its pipeline barrier
            // before this queue advances. A single MIX participant does NOT
            // prove the other two completed, so never mark MIX here.
            if (lanes[id] == 1)
                completed[id] = epoch;
        }
    }

    // Compute every wait/dependency rewrite before touching shared input
    // ranges. A counter may still have readers on a different lane or tile.
    std::vector<std::vector<uint32_t>> waits(count), deps(count);
    std::vector<bool> hasReader(count, false);
    for (uint32_t id = 0; id < count; ++id) {
        if (ctx.tiles[id].opId == UINT16_MAX)
            continue;
        const auto &info = ctx.counterSyncInfo[id];
        for (uint16_t k = 0; k < info.myCount; ++k) {
            if (covered[id][k] == lanes[id]) {
                stats.waitChecksRemoved += lanes[id];
            } else {
                waits[id].push_back(info.myCounter[k]);
                hasReader[info.myCounter[k] / COUNTER_INTERVAL] = true;
            }
        }
    }
    for (uint32_t counter = 0; counter < count; ++counter)
        stats.unreadCounters += !hasReader[counter] && metadata.contributions[counter] != 0;
    uint64_t packedCount = 0;
    for (uint32_t id = 0; id < count; ++id) {
        if (ctx.tiles[id].opId == UINT16_MAX)
            continue;
        const auto &info = ctx.counterSyncInfo[id];
        for (uint16_t k = 0; k < info.depCount; ++k) {
            const uint32_t offset = ctx.counterDepList[begin[id] + k];
            if (hasReader[offset / COUNTER_INTERVAL])
                deps[id].push_back(offset);
            else
                stats.updatesRemoved += lanes[id];
        }
        packedCount += deps[id].size();
    }
    if (packedCount > ctx.edgeCount || depBase + packedCount * sizeof(uint32_t) > UINT32_MAX)
        throw std::invalid_argument("Static completion notifications exceed context capacity");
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
        if (!hasReader[counter])
            ctx.counters[counter * stride] = ctx.countersCopy[counter * stride] = 0;
    return stats;
}

} // namespace mk

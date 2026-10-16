#pragma once

#include "launch_plan/static_sync.h"

namespace mk {

// A private static upload ABI. The serialized graph and dynamic counter ABI
// retain COUNTER_INTERVAL. All publishers/readers of a logical counter still
// address ONE shared slot; padding only separates distinct counters.
struct StaticCounterLayout {
    static constexpr uint32_t interval = 64;
    uint32_t counterCount{0};
    uint32_t counterBytes{0};
    std::vector<int32_t> logicalToSlot; // -1: neither referenced nor initialized
    std::vector<uint32_t> bank; // padded counters, then packed notification offsets
    std::vector<HostCounterSyncInfo> infos;
};

// Run AFTER all logical synchronization rewrites. Never deserialize this bank
// as CbCtxBase: reset storage is uploaded separately, not inserted before deps.
inline StaticCounterLayout buildStaticCounterLayout(
    const CbCtxBase &ctx, const StaticSchedule &schedule) {
    const uint32_t count = ctx.totalTileCount;
    const auto metadata = detail::inspectStaticSynchronization(ctx, schedule);
    const auto &starts = metadata.depStarts;
    StaticCounterLayout result;
    result.logicalToSlot.assign(count, -1);
    result.infos.resize(count);
    std::vector<bool> used(count, false);
    uint64_t depCount = 0;
    for (uint32_t id = 0; id < count; ++id) {
        if (ctx.tiles[id].opId == UINT16_MAX)
            continue;
        const auto &info = ctx.counterSyncInfo[id];
        for (uint16_t k = 0; k < info.myCount; ++k)
            used[info.myCounter[k] / COUNTER_INTERVAL] = true;
        for (uint16_t k = 0; k < info.depCount; ++k)
            used[ctx.counterDepList[starts[id] + k] / COUNTER_INTERVAL] = true;
        depCount += info.depCount;
    }
    for (uint32_t id = 0; id < count; ++id)
        if (used[id]) {
            if (result.counterCount >= UINT32_MAX / result.interval)
                throw std::invalid_argument("Static counter layout exceeds offset ABI");
            result.logicalToSlot[id] = static_cast<int32_t>(result.counterCount++);
        }
    constexpr uint32_t sourceStride = COUNTER_INTERVAL / sizeof(int32_t);
    // Reserve one zero line even for a dependency-free graph. ACL allocations
    // and the existing asynchronous reset path then always have nonzero size.
    const uint64_t resetBytes = uint64_t(std::max(result.counterCount, 1U)) * result.interval;
    const uint64_t bankBytes = resetBytes + depCount * sizeof(uint32_t);
    if (bankBytes > UINT32_MAX)
        throw std::invalid_argument("Static counter layout exceeds offset ABI");
    result.counterBytes = static_cast<uint32_t>(resetBytes);
    result.bank.resize(bankBytes / sizeof(int32_t), 0);
    for (uint32_t id = 0; id < count; ++id)
        if (used[id])
            result.bank[size_t(result.logicalToSlot[id]) * result.interval / sizeof(int32_t)] =
                ctx.countersCopy[id * sourceStride];
    auto physical = [&](uint32_t offset) {
        return uint32_t(result.logicalToSlot[offset / COUNTER_INTERVAL]) * result.interval;
    };
    size_t cursor = resetBytes / sizeof(int32_t);
    for (uint32_t id = 0; id < count; ++id) {
        if (ctx.tiles[id].opId == UINT16_MAX)
            continue;
        auto &info = result.infos[id];
        info = ctx.counterSyncInfo[id];
        for (uint16_t k = 0; k < info.myCount; ++k)
            info.myCounter[k] = physical(info.myCounter[k]);
        info.depListOffset = static_cast<uint32_t>(cursor * sizeof(int32_t));
        for (uint16_t k = 0; k < info.depCount; ++k)
            result.bank[cursor++] = physical(ctx.counterDepList[starts[id] + k]);
    }
    return result;
}

} // namespace mk

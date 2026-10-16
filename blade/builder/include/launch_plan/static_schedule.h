#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <vector>

#include "launch_plan/launch_plan.h"

namespace mk {

enum class StaticSchedulePolicy { CriticalPath, EarliestReady, GapFill, EarliestReadyGapFill };

inline const char *staticSchedulePolicyName(StaticSchedulePolicy policy) {
    switch (policy) {
        case StaticSchedulePolicy::CriticalPath: return "critical_path";
        case StaticSchedulePolicy::EarliestReady: return "earliest_ready";
        case StaticSchedulePolicy::GapFill: return "gap_fill";
        case StaticSchedulePolicy::EarliestReadyGapFill: return "earliest_ready_gap_fill";
    }
    throw std::invalid_argument("Invalid static schedule policy");
}

// Immutable host plan: node indices refer to the existing serialized CbCtxBase.
// MIX lanes share a node; virtual nodes participate in ordering, not execution.
struct StaticSchedule {
    uint32_t blockDim{0};
    uint32_t vectorsPerGroup{2};
    std::vector<uint32_t> offsets;
    std::vector<uint32_t> tiles;
    // Host-only cost hints, retained so the runtime can reproduce validation.
    // Empty keeps the original round-robin policy and launch ABI.
    std::vector<double> tileCosts;
    StaticSchedulePolicy policy{StaticSchedulePolicy::CriticalPath};
};

inline StaticSchedule buildStaticSchedule(const CbCtxBase &ctx,
    const std::vector<OpHandle> &ops, uint32_t blockDim, uint32_t vdc = 2,
    const std::vector<double> &tileCosts = {},
    StaticSchedulePolicy policy = StaticSchedulePolicy::CriticalPath) {
    if (!blockDim || vdc != 2 || blockDim > 64 || ops.size() != ctx.opCount ||
        ops.size() >= UINT16_MAX) {
        throw std::invalid_argument("Invalid static schedule geometry (A3/A5 require two vector lanes)");
    }
    const uint32_t count = ctx.totalTileCount;
    const bool weighted = !tileCosts.empty();
    staticSchedulePolicyName(policy); // Reject unknown policies before constructing queues.
    const bool earliestReady = policy == StaticSchedulePolicy::EarliestReady ||
                               policy == StaticSchedulePolicy::EarliestReadyGapFill;
    const bool gapFill = policy == StaticSchedulePolicy::GapFill ||
                        policy == StaticSchedulePolicy::EarliestReadyGapFill;
    if (!weighted && policy != StaticSchedulePolicy::CriticalPath)
        throw std::invalid_argument("Static scheduling alternatives require measured tile costs");
    if (weighted && tileCosts.size() != count)
        throw std::invalid_argument("Static tile costs must cover the whole graph");
    if ((count && (!ctx.tiles || !ctx.counterSyncInfo)) ||
        (ctx.opCount && !ctx.ops) || (ctx.edgeCount && !ctx.edges))
        throw std::invalid_argument("Incomplete static graph context");
    std::vector<std::vector<bool>> seen(ops.size());
    for (size_t i = 0; i < ops.size(); ++i) {
        if (ctx.ops[i].totalTiles > UINT16_MAX)
            throw std::invalid_argument("Static tile count exceeds kernel ABI");
        seen[i].resize(ctx.ops[i].totalTiles, false);
    }
    std::vector<uint32_t> indegree(count, 0);
    for (uint32_t i = 0; i < count; ++i) {
        const auto &tile = ctx.tiles[i];
        if (tile.count && (tile.offset > ctx.edgeCount || tile.count > ctx.edgeCount - tile.offset)) {
            throw std::invalid_argument("Static schedule edge range exceeds context");
        }
        for (uint32_t j = 0; j < tile.count; ++j) {
            const uint32_t dst = ctx.edges[tile.offset + j];
            if (dst >= count)
                throw std::invalid_argument("Invalid static schedule edge");
            ++indegree[dst];
        }
    }
    std::vector<double> cost(count, 0), rank(count, 0), release(count, 0);
    if (weighted) {
        auto remaining = indegree;
        std::vector<uint32_t> order;
        for (uint32_t i = 0; i < count; ++i) {
            const double value = tileCosts[i];
            if (!std::isfinite(value) || value < 0 ||
                (ctx.tiles[i].opId != UINT16_MAX && value == 0))
                throw std::invalid_argument("Static executable tile costs must be finite and positive");
            cost[i] = ctx.tiles[i].opId == UINT16_MAX ? 0 : value;
            if (!remaining[i])
                order.push_back(i);
        }
        for (size_t i = 0; i < order.size(); ++i) {
            const auto &tile = ctx.tiles[order[i]];
            for (uint32_t j = 0; j < tile.count; ++j) {
                const auto dst = ctx.edges[tile.offset + j];
                if (!--remaining[dst])
                    order.push_back(dst);
            }
        }
        if (order.size() != count)
            throw std::invalid_argument("Static tile graph contains a cycle");
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            const auto &tile = ctx.tiles[*it];
            double tail = 0;
            for (uint32_t j = 0; j < tile.count; ++j)
                tail = std::max(tail, rank[ctx.edges[tile.offset + j]]);
            rank[*it] = cost[*it] + tail;
            if (!std::isfinite(rank[*it]))
                throw std::invalid_argument("Static path cost overflow");
        }
    }
    auto lowerPriority = [&](uint32_t a, uint32_t b) {
        // release is final before a node enters ready (all its parents issued).
        if (earliestReady && release[a] != release[b])
            return release[a] > release[b];
        return rank[a] != rank[b] ? rank[a] < rank[b] : a > b;
    };
    std::priority_queue<uint32_t, std::vector<uint32_t>, decltype(lowerPriority)> ready(lowerPriority);
    for (uint32_t i = 0; i < count; ++i)
        if (!indegree[i])
            ready.push(i);
    std::vector<std::vector<uint32_t>> queues(blockDim * (1 + vdc));
    std::vector<double> available(queues.size(), 0);
    std::vector<uint32_t> producerGroup(count, UINT32_MAX);
    struct Reservation { double start, end; };
    std::vector<std::vector<Reservation>> reservations(queues.size());
    std::vector<double> mixFence(queues.size(), 0), starts(count, 0);
    std::vector<uint32_t> issueOrder(count, 0);
    uint32_t visited = 0, cube = 0, vec = 0, mix = 0;
    while (!ready.empty()) {
        const uint32_t id = ready.top();
        ready.pop();
        ++visited;
        issueOrder[id] = visited;
        const auto &tile = ctx.tiles[id];
        double finish = release[id];
        uint32_t finishGroup = producerGroup[id];
        if (tile.opId != UINT16_MAX) {
            if (tile.opId >= ops.size() || tile.tileId >= ctx.ops[tile.opId].totalTiles ||
                ctx.counterSyncInfo[id].skipPreDispatch ||
                ctx.counterSyncInfo[id].nextTileSkipPreDispatch ||
                ctx.counterSyncInfo[id].myCount > MY_COUNTER_MAX_NUM ||
                ctx.counterSyncInfo[id].depCount > COUNTER_DEP_MAX_NUM ||
                ctx.ops[tile.opId].opPrepareImplIndex != -1 || tile.tileReadyImplIndex != -1) {
                throw std::invalid_argument("Static scheduling requires complete sync metadata and fixed tiles");
            }
            if (seen[tile.opId][tile.tileId])
                throw std::invalid_argument("Duplicate static tile");
            seen[tile.opId][tile.tileId] = true;
            const auto type = static_cast<uint32_t>(ops[tile.opId].kernel_type) & OP_TYPE_MASK;
            auto startAt = [&](uint32_t cid) {
                if (gapFill &&
                    type != static_cast<uint32_t>(MK_KernelType::MIX)) {
                    // Fill holes only after this lane's last MIX. Do not move
                    // independent work across an existing AIC/AIV rendezvous.
                    double start = std::max(release[id], mixFence[cid]);
                    for (const auto &slot : reservations[cid]) {
                        if (slot.end <= start)
                            continue;
                        if (start + cost[id] <= slot.start)
                            break;
                        start = slot.end;
                    }
                    return start;
                }
                double start = std::max(release[id], available[cid]);
                if (type == static_cast<uint32_t>(MK_KernelType::MIX))
                    for (uint32_t lane = 0; lane < vdc; ++lane)
                        start = std::max(start, available[blockDim + cid * vdc + lane]);
                return start;
            };
            auto leastLoaded = [&](uint32_t begin, uint32_t end) {
                auto affinity = [&](uint32_t lane) {
                    const uint32_t group = lane < blockDim ? lane : (lane - blockDim) / vdc;
                    return earliestReady && group == producerGroup[id];
                };
                uint32_t best = begin;
                for (uint32_t cid = begin + 1; cid < end; ++cid)
                    if (startAt(cid) < startAt(best) ||
                        (startAt(cid) == startAt(best) &&
                            (affinity(cid) != affinity(best) ? affinity(cid) : available[cid] < available[best])))
                        best = cid;
                return best;
            };
            uint32_t cid;
            if (type == static_cast<uint32_t>(MK_KernelType::CUBE)) {
                cid = weighted ? leastLoaded(0, blockDim) : cube++ % blockDim;
                queues[cid].push_back(id);
            } else if (type == static_cast<uint32_t>(MK_KernelType::VEC)) {
                cid = weighted ? leastLoaded(blockDim, queues.size()) : blockDim + vec++ % (blockDim * vdc);
                queues[cid].push_back(id);
            } else if (type == static_cast<uint32_t>(MK_KernelType::MIX)) {
                // Full-width MIX may use physical group IDs for local barriers.
                // Preserve tile/group ownership even when ready nodes reorder.
                const uint32_t group = ctx.ops[tile.opId].totalTiles == blockDim
                                           ? tile.tileId
                                           : (weighted ? leastLoaded(0, blockDim) : mix++ % blockDim);
                if (group >= blockDim)
                    throw std::invalid_argument("Invalid full-width MIX tile count");
                queues[group].push_back(id);
                for (uint32_t lane = 0; lane < vdc; ++lane)
                    queues[blockDim + group * vdc + lane].push_back(id);
                cid = group;
            } else {
                throw std::invalid_argument("Unsupported static kernel type");
            }
            if (weighted) {
                finishGroup = cid < blockDim ? cid : (cid - blockDim) / vdc;
                const double start = startAt(cid);
                starts[id] = start;
                finish = start + cost[id];
                if (!std::isfinite(finish))
                    throw std::invalid_argument("Static finish time overflow");
                auto reserve = [&](uint32_t lane) {
                    available[lane] = std::max(available[lane], finish);
                    if (gapFill) {
                        auto &slots = reservations[lane];
                        auto it = std::lower_bound(slots.begin(), slots.end(), start,
                            [](const Reservation &slot, double time) { return slot.start < time; });
                        slots.insert(it, {start, finish});
                        if (type == static_cast<uint32_t>(MK_KernelType::MIX)) {
                            mixFence[lane] = finish;
                            // Future backfill cannot cross this fence.
                            slots.clear();
                        }
                    }
                };
                reserve(cid);
                if (type == static_cast<uint32_t>(MK_KernelType::MIX))
                    for (uint32_t lane = 0; lane < vdc; ++lane)
                        reserve(blockDim + cid * vdc + lane);
            }
        }
        for (uint32_t j = 0; j < tile.count; ++j) {
            const uint32_t dst = ctx.edges[tile.offset + j];
            if (finish > release[dst] || (finish == release[dst] && producerGroup[dst] == UINT32_MAX))
                producerGroup[dst] = finishGroup;
            release[dst] = std::max(release[dst], finish);
            if (!--indegree[dst])
                ready.push(dst);
        }
    }
    if (visited != count)
        throw std::invalid_argument("Static tile graph contains a cycle");
    for (const auto &tiles : seen)
        if (std::find(tiles.begin(), tiles.end(), false) != tiles.end())
            throw std::invalid_argument("Missing static tile");
    StaticSchedule result;
    result.blockDim = blockDim;
    result.vectorsPerGroup = vdc;
    result.tileCosts = tileCosts;
    result.policy = policy;
    result.offsets.push_back(0);
    for (auto &queue : queues) {
        if (gapFill)
            std::sort(queue.begin(), queue.end(), [&](uint32_t a, uint32_t b) {
                return starts[a] != starts[b] ? starts[a] < starts[b] : issueOrder[a] < issueOrder[b];
            });
        if (queue.size() > UINT32_MAX - result.tiles.size())
            throw std::overflow_error("Static queue exceeds uint32 capacity");
        result.tiles.insert(result.tiles.end(), queue.begin(), queue.end());
        result.offsets.push_back(static_cast<uint32_t>(result.tiles.size()));
    }
    return result;
}

} // namespace mk

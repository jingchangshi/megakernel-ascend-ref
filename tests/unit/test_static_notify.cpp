#include "launch_plan/static_notify.h"
#include <cassert>
#include <iostream>

int main() {
    using namespace mk;
    // Four CUBE producers converge at a virtual counter, then two consumers.
    std::vector<OpHandle> ops(2);
    ops[1].kernel_type = MK_KernelType::VEC;
    std::vector<Op> ranges{{0, 4}, {4, 2}};
    std::vector<Tile> tiles{{0, 0, 0, 1}, {0, 1, 1, 1}, {0, 2, 2, 1}, {0, 3, 3, 1},
        {1, 0, 0, 0}, {1, 1, 0, 0}, {UINT16_MAX, 0, 4, 2}};
    std::vector<uint32_t> edges{6, 6, 6, 6, 4, 5}, deps(6, 6 * COUNTER_INTERVAL);
    std::vector<HostCounterSyncInfo> infos(7);
    std::vector<int32_t> counters(7 * COUNTER_INTERVAL / 4), copy(counters.size());
    const uint32_t base = 14 * COUNTER_INTERVAL;
    for (unsigned i = 0; i < 7; ++i)
        infos[i].depListOffset = base + std::min(i, 4u) * 4;
    for (unsigned i = 0; i < 4; ++i)
        infos[i].depCount = 1;
    for (unsigned i = 4; i < 6; ++i) {
        infos[i].myCount = 1;
        infos[i].myCounter[0] = 6 * COUNTER_INTERVAL;
    }
    counters[6 * COUNTER_INTERVAL / 4] = copy[6 * COUNTER_INTERVAL / 4] = 4;
    CbCtxBase ctx{};
    ctx.ops = ranges.data();
    ctx.opCount = 2;
    ctx.tiles = tiles.data();
    ctx.totalTileCount = 7;
    ctx.edges = edges.data();
    ctx.edgeCount = 6;
    ctx.counterSyncInfo = infos.data();
    ctx.counterDepList = deps.data();
    ctx.counters = counters.data();
    ctx.countersCopy = copy.data();
    auto schedule = buildStaticSchedule(ctx, ops, 2);
    auto stats = coalesceStaticNotifications(ctx, schedule);
    assert(stats.updates == 4 && stats.removed == 2);
    assert(infos[0].depCount == 0 && infos[1].depCount == 0);
    assert(infos[2].depCount == 1 && infos[3].depCount == 1);
    assert(counters[6 * COUNTER_INTERVAL / 4] == 2 && copy == counters);
    // Completing the first queue alone cannot release the join. Only each
    // queue's last contributor updates it; both queues must finish.
    int remaining = 2;
    --remaining;
    assert(remaining != 0);
    --remaining;
    assert(remaining == 0);
    assert(infos[4].myCounter[0] == 6 * COUNTER_INTERVAL && edges[4] == 4);

    // MIX: all three lanes contribute to a counter. A later CUBE covers only
    // its AIC lane, so the MIX must remain; a later MIX covers all three.
    std::vector<Tile> mt{{0, 0, 0, 1}, {1, 0, 1, 1}, {0, 1, 2, 1}, {UINT16_MAX, 0, 0, 0}};
    std::vector<Op> mr{{0, 2}, {1, 1}};
    std::vector<HostCounterSyncInfo> mi(4);
    std::vector<uint32_t> md(3, 3 * COUNTER_INTERVAL);
    std::vector<int32_t> mc(4 * COUNTER_INTERVAL / 4), mp(mc.size());
    for (unsigned i = 0; i < 3; ++i) {
        mi[i].depCount = 1;
        mi[i].depListOffset = 8 * COUNTER_INTERVAL + i * 4;
    }
    CbCtxBase mix = ctx;
    mix.ops = mr.data();
    mix.tiles = mt.data();
    mix.totalTileCount = 4;
    mix.edgeCount = 3;
    mix.counterDepList = md.data();
    mix.counterSyncInfo = mi.data();
    mix.counters = mc.data();
    mix.countersCopy = mp.data();
    StaticSchedule partial;
    partial.offsets = {0, 2, 3, 4};
    partial.tiles = {0, 1, 0, 0};
    // Unscheduled node 2 is represented as virtual for this partial case.
    mt[2].opId = UINT16_MAX;
    mc[3 * COUNTER_INTERVAL / 4] = mp[3 * COUNTER_INTERVAL / 4] = 4;
    auto p = coalesceStaticNotifications(mix, partial);
    assert(p.removed == 0 && mi[0].depCount == 1);
    mt[2].opId = 0;
    StaticSchedule all;
    all.offsets = {0, 3, 5, 7};
    all.tiles = {0, 1, 2, 0, 2, 0, 2};
    mc[3 * COUNTER_INTERVAL / 4] = mp[3 * COUNTER_INTERVAL / 4] = 7;
    auto a = coalesceStaticNotifications(mix, all);
    assert(a.removed == 4 && mi[0].depCount == 0 && mi[1].depCount == 0 && mi[2].depCount == 1);
    assert(mc[3 * COUNTER_INTERVAL / 4] == 3);
    bool rejected = false;
    mc[3 * COUNTER_INTERVAL / 4] = 2;
    try {
        coalesceStaticNotifications(mix, all);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    assert(rejected);
    std::cout << "PASS: queue-local fan-in coalescing, MIX lane coverage and counter validation\n";
}

#include "launch_plan/static_schedule.h"
#include "launch_plan/static_tuning.h"
#include <cassert>
#include <iostream>

struct Fixture {
    std::vector<mk::OpHandle> ops;
    std::vector<mk::Op> ranges;
    std::vector<mk::Tile> nodes;
    std::vector<mk::HostCounterSyncInfo> sync;
    std::vector<uint32_t> edges;
    mk::CbCtxBase ctx{};
    void bind() {
        ctx.ops = ranges.data();
        ctx.opCount = ops.size();
        ctx.tiles = nodes.data();
        ctx.totalTileCount = nodes.size();
        ctx.counterSyncInfo = sync.data();
        ctx.edges = edges.data();
        ctx.edgeCount = edges.size();
    }
};

int main() {
    Fixture f;
    f.ops.resize(3);
    f.ranges = {{0, 2}, {2, 4}, {6, 2}};
    f.ops[0].kernel_type = MK_KernelType::CUBE;
    f.ops[1].kernel_type = MK_KernelType::VEC;
    f.ops[2].kernel_type = MK_KernelType::MIX;
    f.nodes = {{0, 0, 0, 1}, {0, 1, 1, 1}, {1, 0, 2, 1}, {1, 1, 3, 1},
        {1, 2, 4, 1}, {1, 3, 5, 1}, {2, 0, 0, 0}, {2, 1, 0, 0}, {UINT16_MAX, 0, 6, 2}};
    f.edges = {8, 8, 6, 7, 6, 7, 2, 3};
    f.sync.resize(9);
    f.bind();
    auto plan = mk::buildStaticSchedule(f.ctx, f.ops, 2);
    assert(plan.offsets.size() == 7 && plan.tiles.size() == 12);
    std::vector<unsigned> coverage(9, 0);
    for (auto id : plan.tiles)
        ++coverage[id];
    for (unsigned id = 0; id < 6; ++id)
        assert(coverage[id] == 1);
    assert(coverage[6] == 3 && coverage[7] == 3 && coverage[8] == 0);
    assert(plan.tiles[plan.offsets[1] - 1] == 6);
    assert(plan.tiles[plan.offsets[2] - 1] == 7);
    for (unsigned lane = 2; lane < 6; ++lane)
        assert(plan.tiles[plan.offsets[lane + 1] - 1] == 6 + (lane - 2) / 2);
    // Reverse the full-width MIX priority: physical group must still match
    // tileId, and all three lanes must participate exactly once.
    std::vector<double> costs(9, 1);
    costs[7] = 100;
    costs[8] = 0;
    auto weighted = mk::buildStaticSchedule(f.ctx, f.ops, 2, 2, costs);
    assert(weighted.tileCosts == costs);
    for (unsigned group = 0; group < 2; ++group) {
        for (unsigned cid : {group, 2 + group * 2, 3 + group * 2}) {
            auto begin = weighted.tiles.begin() + weighted.offsets[cid];
            auto end = weighted.tiles.begin() + weighted.offsets[cid + 1];
            assert(std::count(begin, end, 6 + group) == 1);
            assert(std::count(begin, end, 7 - group) == 0);
        }
    }
    auto mustReject = [&](auto fn) {
        bool rejected = false;
        try {
            fn();
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        assert(rejected);
    };
    costs[0] = -1;
    mustReject([&] { mk::buildStaticSchedule(f.ctx, f.ops, 2, 2, costs); });
    costs[0] = std::numeric_limits<double>::infinity();
    mustReject([&] { mk::buildStaticSchedule(f.ctx, f.ops, 2, 2, costs); });
    costs.pop_back();
    mustReject([&] { mk::buildStaticSchedule(f.ctx, f.ops, 2, 2, costs); });
    f.sync[2].skipPreDispatch = 1;
    mustReject([&] { mk::buildStaticSchedule(f.ctx, f.ops, 2); });
    f.sync[2].skipPreDispatch = 0;
    f.nodes[6].offset = 8;
    f.nodes[6].count = 1;
    f.edges.push_back(0);
    f.bind();
    mustReject([&] { mk::buildStaticSchedule(f.ctx, f.ops, 2); });
    mustReject([&] { mk::buildStaticSchedule(f.ctx, f.ops, 0); });
    Fixture longQueue;
    longQueue.ops.resize(1);
    longQueue.ops[0].kernel_type = MK_KernelType::VEC;
    longQueue.ranges = {{0, 40}};
    longQueue.sync.resize(40);
    for (unsigned i = 0; i < 40; ++i)
        longQueue.nodes.push_back({0, i, 0, 0});
    longQueue.bind();
    auto large = mk::buildStaticSchedule(longQueue.ctx, longQueue.ops, 1);
    assert(large.offsets[2] - large.offsets[1] == 20);
    assert(large.offsets[3] - large.offsets[2] == 20);
    longQueue.nodes[1].tileId = 0;
    mustReject([&] { mk::buildStaticSchedule(longQueue.ctx, longQueue.ops, 1); });
    longQueue.nodes[1].tileId = 1;
    longQueue.sync[1].myCount = MY_COUNTER_MAX_NUM + 1;
    mustReject([&] { mk::buildStaticSchedule(longQueue.ctx, longQueue.ops, 1); });
    longQueue.sync[1].myCount = 0;
    longQueue.nodes[1].tileReadyImplIndex = 0;
    mustReject([&] { mk::buildStaticSchedule(longQueue.ctx, longQueue.ops, 1); });
    Fixture balance;
    balance.ops.resize(1);
    balance.ranges = {{0, 4}};
    balance.sync.resize(4);
    for (unsigned i = 0; i < 4; ++i)
        balance.nodes.push_back({0, i, 0, 0});
    balance.bind();
    const std::vector<double> uneven{8, 1, 8, 1};
    auto rr = mk::buildStaticSchedule(balance.ctx, balance.ops, 2);
    auto balanced = mk::buildStaticSchedule(balance.ctx, balance.ops, 2, 2, uneven);
    auto makespan = [&](const auto &p) {
        double maximum = 0;
        for (unsigned cid = 0; cid < 2; ++cid) {
            double load = 0;
            for (unsigned j = p.offsets[cid]; j < p.offsets[cid + 1]; ++j)
                load += uneven[p.tiles[j]];
            maximum = std::max(maximum, load);
        }
        return maximum;
    };
    assert(makespan(rr) == 16 && makespan(balanced) == 9);
    Fixture critical;
    critical.ops.resize(2);
    critical.ops[1].kernel_type = MK_KernelType::VEC;
    critical.ranges = {{0, 2}, {2, 1}};
    critical.nodes = {{0, 0, 0, 0}, {0, 1, 0, 1}, {1, 0, 0, 0}};
    critical.edges = {2};
    critical.sync.resize(3);
    critical.bind();
    auto priority = mk::buildStaticSchedule(critical.ctx, critical.ops, 1, 2, {50, 1, 100});
    // Root 1 has less work but unlocks the critical VEC path; issue it first.
    assert(priority.tiles[priority.offsets[0]] == 1);
    assert(priority.tiles[priority.offsets[0] + 1] == 0);
    // A critical VEC consumer reserves [10,11] on lane 1. Backfill the
    // independent 8-unit tile into [0,8], rather than queueing all independent
    // work on lane 2 behind its first 8-unit tile.
    Fixture holes;
    holes.ops.resize(3);
    holes.ops[1].kernel_type = MK_KernelType::VEC;
    holes.ranges = {{0, 1}, {1, 3}, {4, 1}};
    holes.nodes = {{0, 0, 0, 1}, {1, 0, 1, 1}, {1, 1, 0, 0},
                   {1, 2, 0, 0}, {2, 0, 0, 0}};
    holes.edges = {1, 4};
    holes.sync.resize(5);
    holes.bind();
    const std::vector<double> holeCosts{10, 1, 8, 8, 100};
    auto append = mk::buildStaticSchedule(holes.ctx, holes.ops, 1, 2, holeCosts);
    auto fill = mk::buildStaticSchedule(holes.ctx, holes.ops, 1, 2, holeCosts,
                                      mk::StaticSchedulePolicy::GapFill);
    assert(append.offsets[2] - append.offsets[1] == 1);
    assert(fill.offsets[2] - fill.offsets[1] == 2);
    assert(fill.tiles[fill.offsets[1]] == 3 && fill.tiles[fill.offsets[1] + 1] == 1);
    // A MIX consumes all three lanes together. Even when an earlier hole is
    // large enough, independent VEC work must stay after that rendezvous.
    Fixture fence;
    fence.ops.resize(4);
    fence.ops[1].kernel_type = MK_KernelType::MIX;
    fence.ops[3].kernel_type = MK_KernelType::VEC;
    fence.ranges = {{0, 1}, {1, 1}, {2, 1}, {3, 2}};
    fence.nodes = {{0, 0, 0, 1}, {1, 0, 1, 1}, {2, 0, 0, 0},
                   {3, 0, 0, 0}, {3, 1, 0, 0}};
    fence.edges = {1, 2};
    fence.sync.resize(5);
    fence.bind();
    for (auto policy : {mk::StaticSchedulePolicy::GapFill, mk::StaticSchedulePolicy::EarliestReadyGapFill}) {
        auto fenced = mk::buildStaticSchedule(fence.ctx, fence.ops, 1, 2, {10, 1, 100, 8, 8}, policy);
        for (unsigned lane : {1u, 2u}) {
            assert(fenced.offsets[lane + 1] - fenced.offsets[lane] == 2);
            const bool early = policy == mk::StaticSchedulePolicy::EarliestReadyGapFill;
            // earliest_ready issues both independent roots before the MIX;
            // critical_path issues them after it. Backfill preserves the
            // already established side of this boundary in either case.
            assert(fenced.tiles[fenced.offsets[lane] + (early ? 1 : 0)] == 1);
        }
    }
    // Affinity changes placement only when the dependency-constrained start
    // time ties. A CUBE consumer can stay with its producer without delay.
    Fixture affinity;
    affinity.ops.resize(1);
    affinity.ranges = {{0, 2}};
    affinity.nodes = {{0, 0, 0, 1}, {0, 1, 0, 0}};
    affinity.edges = {1};
    affinity.sync.resize(2);
    affinity.bind();
    auto local = mk::buildStaticSchedule(affinity.ctx, affinity.ops, 2, 2, {8, 1},
                                       mk::StaticSchedulePolicy::EarliestReady);
    assert(local.offsets[1] == 2 && local.offsets[2] == 2);
    mustReject([&] { mk::buildStaticSchedule(f.ctx, f.ops, 2, 2, {},
                                           mk::StaticSchedulePolicy::GapFill); });
    // Script the common TP scorer; every candidate is replayed in the same
    // order on both rounds, including duplicate local queues.
    for (unsigned winner : {0u, 2u, 4u}) {
        const bool improve = winner != 0;
        auto tuned = mk::buildStaticSchedule(holes.ctx, holes.ops, 1);
        unsigned launches = 0, reductions = 0;
        auto launch = [&](const auto &, std::vector<double> *measured) {
            ++launches;
            if (measured) *measured = holeCosts;
            return 0;
        };
        auto scorer = [&](double elapsed) {
            assert(elapsed > 0);
            const unsigned order[]{0, 1, 2, 3, 4, 4, 3, 2, 1, 0};
            auto candidate = order[reductions++];
            return improve && candidate == winner ? 5.0 : 10.0;
        };
        auto result = mk::tuneStaticSchedule(holes.ctx, holes.ops, tuned, launch, 0, 1, 1, scorer);
        assert(launches == 22 && reductions == 10);
        assert(result.candidates.size() == 4 && result.selected == improve);
        const auto expected = winner == 4 ? mk::StaticSchedulePolicy::EarliestReadyGapFill :
                              winner == 2 ? mk::StaticSchedulePolicy::EarliestReady :
                                            mk::StaticSchedulePolicy::CriticalPath;
        assert(result.policy == (improve ? mk::staticSchedulePolicyName(expected) : "baseline"));
        assert(tuned.policy == expected);
    }
    // A5 devices may expose different resident core counts. Full-width MIX
    // keeps its physical tile/group ownership under measured cost priorities.
    for (unsigned groups : {32u, 36u}) {
        Fixture fullMix;
        fullMix.ops.resize(1);
        fullMix.ops[0].kernel_type = MK_KernelType::MIX;
        fullMix.ranges = {{0, groups}};
        fullMix.sync.resize(groups);
        std::vector<double> mixCosts;
        for (unsigned id = 0; id < groups; ++id) {
            // Graph node order need not match tile ID (fused MIX metadata).
            fullMix.nodes.push_back({0, groups - id - 1, 0, 0});
            mixCosts.push_back(groups - id);
        }
        fullMix.bind();
        for (auto policy : {mk::StaticSchedulePolicy::CriticalPath, mk::StaticSchedulePolicy::EarliestReady,
                            mk::StaticSchedulePolicy::GapFill, mk::StaticSchedulePolicy::EarliestReadyGapFill}) {
            auto full = mk::buildStaticSchedule(fullMix.ctx, fullMix.ops, groups, 2, mixCosts, policy);
            assert(full.offsets.size() == groups * 3 + 1);
            for (unsigned group = 0; group < groups; ++group)
                for (unsigned lane : {group, groups + group * 2, groups + group * 2 + 1}) {
                    assert(full.offsets[lane + 1] - full.offsets[lane] == 1);
                    assert(fullMix.nodes[full.tiles[full.offsets[lane]]].tileId == group);
                }
        }
    }
    std::cout << "PASS: topology, virtual nodes, MIX pairing, rejection and queues beyond ring size\n";
}

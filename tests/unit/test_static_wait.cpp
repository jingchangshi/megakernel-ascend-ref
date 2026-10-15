#include "launch_plan/static_wait.h"
#include <cassert>
#include <iostream>

struct WaitFixture {
    std::vector<mk::Tile> tiles;
    std::vector<mk::HostCounterSyncInfo> info;
    mk::CbCtxBase ctx{};
    explicit WaitFixture(unsigned count) : tiles(count), info(count) {
        for (auto &tile : tiles) tile.opId = 0;
        ctx.totalTileCount = count;
        ctx.tiles = tiles.data();
        ctx.counterSyncInfo = info.data();
    }
    void waits(unsigned tile, std::initializer_list<uint32_t> counters) {
        info[tile].myCount = counters.size();
        unsigned i = 0;
        for (auto counter : counters) info[tile].myCounter[i++] = counter * COUNTER_INTERVAL;
    }
};

int main() {
    using namespace mk;
    // Separate lanes must each observe zero once. Duplicates within a task
    // are removable too, but waiting on a different counter must remain.
    WaitFixture f(4);
    f.waits(0, {3, 3});
    f.waits(1, {3, 2});
    f.waits(2, {3});
    f.waits(3, {3});
    StaticSchedule queues;
    queues.offsets = {0, 2, 4};
    queues.tiles = {0, 1, 2, 3};
    auto stats = coalesceStaticWaits(f.ctx, queues);
    assert(stats.checks == 6 && stats.removed == 3);
    assert(f.info[0].myCount == 1 && f.info[0].myCounter[0] == 3 * COUNTER_INTERVAL);
    assert(f.info[1].myCount == 1 && f.info[1].myCounter[0] == 2 * COUNTER_INTERVAL);
    assert(f.info[2].myCount == 1 && f.info[3].myCount == 0);
    auto twice = coalesceStaticWaits(f.ctx, queues);
    assert(twice.checks == 3 && twice.removed == 0);

    // A prior CUBE wait only covers lane 0. The first MIX still needs its
    // shared wait; the second MIX can remove it on all three lanes.
    WaitFixture mix(3);
    for (unsigned tile = 0; tile < 3; ++tile) mix.waits(tile, {2});
    StaticSchedule paired;
    paired.offsets = {0, 3, 5, 7};
    paired.tiles = {0, 1, 2, 1, 2, 1, 2};
    auto m = coalesceStaticWaits(mix.ctx, paired);
    assert(m.checks == 7 && m.removed == 3);
    assert(mix.info[0].myCount == 1 && mix.info[1].myCount == 1 && mix.info[2].myCount == 0);

    // Conversely, each lane's independent first observer can jointly cover
    // a later MIX. No first observer on a different lane may be removed.
    WaitFixture all(4);
    for (unsigned tile = 0; tile < 4; ++tile) all.waits(tile, {3});
    paired.offsets = {0, 2, 4, 6};
    paired.tiles = {0, 3, 1, 3, 2, 3};
    auto a = coalesceStaticWaits(all.ctx, paired);
    assert(a.checks == 6 && a.removed == 3);
    for (unsigned tile = 0; tile < 3; ++tile) assert(all.info[tile].myCount == 1);
    assert(all.info[3].myCount == 0);
    // Simulate two launches: counters reset, and every retained first observer
    // must still block until its producer publishes zero on that launch.
    for (unsigned replay = 0; replay < 2; ++replay) {
        int counter = 1;
        for (unsigned tile = 0; tile < 3; ++tile) {
            assert(all.info[tile].myCount && counter != 0);
        }
        --counter;
        assert(counter == 0 && all.info[3].myCount == 0);
    }

    auto rejects = [&](auto fn) {
        bool rejected = false;
        try { fn(); } catch (const std::invalid_argument &) { rejected = true; }
        assert(rejected);
    };
    all.info[0].myCount = MY_COUNTER_MAX_NUM + 1;
    rejects([&] { coalesceStaticWaits(all.ctx, paired); });
    all.waits(0, {4}); // Outside the graph's counter allocation.
    rejects([&] { coalesceStaticWaits(all.ctx, paired); });
    all.waits(0, {3});
    all.info[0].skipPreDispatch = 1;
    rejects([&] { coalesceStaticWaits(all.ctx, paired); });
    all.info[0].skipPreDispatch = 0;
    paired.tiles[1] = 0; // A tile cannot appear twice on the same lane.
    rejects([&] { coalesceStaticWaits(all.ctx, paired); });
    std::cout << "PASS: queue-local repeated waits, MIX coverage, counter reset and validation\n";
}

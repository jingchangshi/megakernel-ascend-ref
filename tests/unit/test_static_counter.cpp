#include "launch_plan/static_counter.h"
#include "launch_plan/static_notify.h"
#include "launch_plan/static_wait.h"
#include <cassert>
#include <iostream>

struct Fixture {
    std::vector<mk::Tile> tiles;
    std::vector<mk::HostCounterSyncInfo> info;
    std::vector<uint32_t> deps;
    std::vector<int32_t> counters, initial;
    mk::StaticSchedule schedule;
    mk::CbCtxBase ctx{};
    explicit Fixture(unsigned count) : tiles(count), info(count),
        counters(count * COUNTER_INTERVAL / sizeof(int32_t)), initial(counters.size()) {
        for (auto &entry : info) entry.depListOffset = count * 2 * COUNTER_INTERVAL;
        ctx.totalTileCount = count;
    }
    void notify(unsigned tile, std::initializer_list<unsigned> targets) {
        info[tile].depListOffset = tiles.size() * 2 * COUNTER_INTERVAL + deps.size() * sizeof(uint32_t);
        info[tile].depCount = targets.size();
        for (auto target : targets) deps.push_back(target * COUNTER_INTERVAL);
    }
    void wait(unsigned tile, std::initializer_list<unsigned> targets) {
        info[tile].myCount = targets.size();
        unsigned i = 0;
        for (auto target : targets) info[tile].myCounter[i++] = target * COUNTER_INTERVAL;
    }
    void queues(std::initializer_list<std::vector<uint32_t>> lanes) {
        schedule.offsets = {0};
        for (const auto &lane : lanes) {
            schedule.tiles.insert(schedule.tiles.end(), lane.begin(), lane.end());
            schedule.offsets.push_back(schedule.tiles.size());
        }
    }
    void bind() {
        ctx.tiles = tiles.data();
        ctx.counterSyncInfo = info.data();
        ctx.counterDepList = deps.data();
        ctx.edgeCount = deps.size();
        std::fill(counters.begin(), counters.end(), 0);
        for (auto tile : schedule.tiles)
            for (auto counter : notifications(tile)) ++counters[counter * COUNTER_INTERVAL / 4];
        initial = counters;
        ctx.counters = counters.data();
        ctx.countersCopy = initial.data();
    }
    std::vector<uint32_t> notifications(unsigned tile) const {
        std::vector<uint32_t> result;
        const auto &entry = info[tile];
        auto start = (entry.depListOffset - tiles.size() * 2 * COUNTER_INTERVAL) / 4;
        for (unsigned i = 0; i < entry.depCount; ++i) result.push_back(deps[start + i] / COUNTER_INTERVAL);
        return result;
    }
    bool ready(unsigned tile, const std::vector<int32_t> &values) const {
        for (unsigned i = 0; i < info[tile].myCount; ++i)
            if (values[info[tile].myCounter[i] / 4] != 0) return false;
        return true;
    }
    void publishLane(unsigned tile, std::vector<int32_t> &values) const {
        for (auto counter : notifications(tile)) --values[counter * COUNTER_INTERVAL / 4];
    }
};

int main() {
    using namespace mk;
    Fixture same(4);
    same.notify(0, {2, 3}); same.notify(1, {2, 3});
    same.wait(2, {2}); same.wait(3, {3});
    same.queues({{0, 1}, {2}, {3}}); same.bind();
    auto stats = coalesceStaticCounters(same.ctx, same.schedule);
    assert(stats.groupsBefore == 2 && stats.groupsAfter == 1 && stats.updatesRemoved == 2);
    assert(same.notifications(0) == std::vector<uint32_t>{2});
    assert(same.notifications(1) == std::vector<uint32_t>{2});
    assert(same.info[2].myCounter[0] == same.info[3].myCounter[0]);
    // Both consumers must still wait for BOTH producers, on every launch.
    for (unsigned replay = 0; replay < 2; ++replay) {
        auto values = same.initial;
        assert(!same.ready(2, values) && !same.ready(3, values));
        same.publishLane(0, values);
        assert(!same.ready(2, values) && !same.ready(3, values));
        same.publishLane(1, values);
        assert(same.ready(2, values) && same.ready(3, values));
    }
    auto twice = coalesceStaticCounters(same.ctx, same.schedule);
    assert(twice.groupsBefore == 1 && twice.groupsAfter == 1 && twice.updatesRemoved == 0);

    // Equal initial counts and equal op IDs are insufficient: different
    // producer tile sets must remain separate completion conditions.
    Fixture different(4);
    different.notify(0, {2}); different.notify(1, {3});
    different.wait(2, {2}); different.wait(3, {3});
    different.queues({{0, 1}, {2}, {3}}); different.bind();
    auto d = coalesceStaticCounters(different.ctx, different.schedule);
    assert(d.groupsBefore == 2 && d.groupsAfter == 2 && d.updatesRemoved == 0);

    // A MIX producer contributes on three lanes. Sharing two consumers' join
    // cannot release either consumer when only AIC or one AIV finishes.
    Fixture mix(3);
    mix.notify(0, {1, 2}); mix.wait(1, {1}); mix.wait(2, {2});
    mix.queues({{0}, {0, 1}, {0, 2}}); mix.bind();
    auto m = coalesceStaticCounters(mix.ctx, mix.schedule);
    assert(m.groupsBefore == 2 && m.groupsAfter == 1 && m.updatesRemoved == 3);
    auto values = mix.initial;
    for (unsigned lane = 0; lane < 3; ++lane) {
        assert(!mix.ready(1, values) && !mix.ready(2, values));
        mix.publishLane(0, values);
    }
    assert(mix.ready(1, values) && mix.ready(2, values));
    assert(coalesceStaticWaits(mix.ctx, mix.schedule).removed == 0);

    // Preserve notification multiplicity, even after equivalent targets fold.
    Fixture multiple(5);
    multiple.notify(0, {3, 3, 4, 4}); multiple.wait(3, {3}); multiple.wait(4, {4});
    multiple.queues({{0, 1, 2, 3, 4}}); multiple.bind();
    auto mult = coalesceStaticCounters(multiple.ctx, multiple.schedule);
    assert(mult.updatesRemoved == 2 && multiple.info[0].depCount == 2);
    assert(multiple.initial[3 * COUNTER_INTERVAL / 4] == 2);

    // Full pipeline: same-lane producer coalescing, equivalent counters,
    // duplicate waits within one consumer, then queue-proven repeated waits.
    Fixture pipeline(4);
    pipeline.notify(0, {2, 3}); pipeline.notify(1, {2, 3});
    pipeline.wait(2, {2, 3}); pipeline.wait(3, {3});
    pipeline.queues({{0, 1}, {2, 3}}); pipeline.bind();
    auto n = coalesceStaticNotifications(pipeline.ctx, pipeline.schedule);
    auto c = coalesceStaticCounters(pipeline.ctx, pipeline.schedule);
    auto w = coalesceStaticWaits(pipeline.ctx, pipeline.schedule);
    assert(n.removed == 2 && c.updatesRemoved == 1);
    assert(c.waitChecksBefore == 3 && c.waitChecksRemoved == 1 && w.removed == 1);
    assert(pipeline.info[2].myCount == 1 && pipeline.info[3].myCount == 0);

    // Shared input dep-list ranges must not be overwritten before all producer
    // rewrites have been computed.
    Fixture shared(4);
    shared.notify(0, {2, 3}); shared.notify(1, {2, 3});
    shared.info[1].depListOffset = shared.info[0].depListOffset;
    shared.wait(2, {2}); shared.wait(3, {3});
    shared.queues({{0, 1}, {2}, {3}}); shared.bind();
    coalesceStaticCounters(shared.ctx, shared.schedule);
    assert(shared.notifications(0) == std::vector<uint32_t>{2});
    assert(shared.notifications(1) == std::vector<uint32_t>{2});
    // Reject inconsistent contributor counts before modifying the context.
    different.counters[2 * COUNTER_INTERVAL / 4] = 2;
    const auto saved = different.deps;
    bool rejected = false;
    try { coalesceStaticCounters(different.ctx, different.schedule); }
    catch (const std::invalid_argument &) { rejected = true; }
    assert(rejected && different.deps == saved);
    std::cout << "PASS: exact counter equivalence, MIX completion, multiplicity and composition\n";
}

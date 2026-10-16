#include "launch_plan/static_completion.h"
#include "launch_plan/static_counter.h"
#include "launch_plan/static_notify.h"
#include "launch_plan/static_wait.h"
#include <cassert>
#include <functional>
#include <iostream>
#include <set>

struct CompletionFixture {
    std::vector<mk::Tile> tiles;
    std::vector<mk::HostCounterSyncInfo> info;
    std::vector<uint32_t> deps;
    std::vector<int32_t> counters, initial;
    mk::StaticSchedule schedule;
    mk::CbCtxBase ctx{};
    explicit CompletionFixture(uint32_t count) : tiles(count), info(count),
        counters(count * COUNTER_INTERVAL / sizeof(int32_t)), initial(counters.size()) {
        for (auto &entry : info) entry.depListOffset = count * 2 * COUNTER_INTERVAL;
        ctx.totalTileCount = count;
    }
    void notify(uint32_t tile, std::initializer_list<uint32_t> targets) {
        info[tile].depListOffset = tiles.size() * 2 * COUNTER_INTERVAL + deps.size() * sizeof(uint32_t);
        info[tile].depCount = targets.size();
        for (uint32_t counter : targets) deps.push_back(counter * COUNTER_INTERVAL);
    }
    void wait(uint32_t tile, std::initializer_list<uint32_t> targets) {
        info[tile].myCount = targets.size();
        uint32_t index = 0;
        for (uint32_t counter : targets) info[tile].myCounter[index++] = counter * COUNTER_INTERVAL;
    }
    void queues(std::initializer_list<std::vector<uint32_t>> lanes) {
        schedule.offsets = {0};
        for (const auto &lane : lanes) {
            schedule.tiles.insert(schedule.tiles.end(), lane.begin(), lane.end());
            schedule.offsets.push_back(schedule.tiles.size());
        }
    }
    std::vector<uint32_t> notifications(uint32_t id) const {
        const auto &entry = info[id];
        const auto start = (entry.depListOffset - tiles.size() * 2 * COUNTER_INTERVAL) / sizeof(uint32_t);
        return {deps.begin() + start, deps.begin() + start + entry.depCount};
    }
    void bind() {
        ctx.tiles = tiles.data(); ctx.counterSyncInfo = info.data();
        ctx.counterDepList = deps.data(); ctx.edgeCount = deps.size();
        for (uint32_t id : schedule.tiles)
            for (uint32_t offset : notifications(id)) ++counters[offset / sizeof(int32_t)];
        initial = counters; ctx.counters = counters.data(); ctx.countersCopy = initial.data();
    }
};

// Explore every queue interleaving of a small transformed graph. Whenever a
// lane is allowed to execute, its ORIGINAL dependencies must also be complete.
// Repeating from reset counters checks that proofs never cross launch bounds.
static void checkInterleavings(CompletionFixture &f, const std::function<void()> &rewrite) {
    const auto originalInfo = f.info;
    const auto originalCounters = f.initial;
    std::vector<std::vector<uint32_t>> originalDeps;
    for (uint32_t id = 0; id < f.tiles.size(); ++id) originalDeps.push_back(f.notifications(id));
    rewrite();
    for (uint32_t replay = 0; replay < 2; ++replay) {
        std::set<std::vector<uint32_t>> visited;
        std::vector<uint32_t> positions(f.schedule.offsets.begin(), f.schedule.offsets.end() - 1);
        std::function<void(std::vector<uint32_t>, std::vector<int32_t>, std::vector<int32_t>)> explore;
        explore = [&](auto pos, auto values, auto reference) {
            if (!visited.insert(pos).second) return;
            bool complete = true, progressed = false;
            for (uint32_t lane = 0; lane < pos.size(); ++lane) {
                if (pos[lane] == f.schedule.offsets[lane + 1]) continue;
                complete = false;
                const uint32_t id = f.schedule.tiles[pos[lane]];
                bool ready = true;
                for (uint32_t k = 0; k < f.info[id].myCount; ++k)
                    ready &= values[f.info[id].myCounter[k] / sizeof(int32_t)] == 0;
                if (!ready) continue;
                for (uint32_t k = 0; k < originalInfo[id].myCount; ++k)
                    assert(reference[originalInfo[id].myCounter[k] / sizeof(int32_t)] == 0);
                progressed = true;
                auto nextPos = pos; auto nextValues = values; auto nextReference = reference;
                ++nextPos[lane];
                for (uint32_t offset : f.notifications(id)) --nextValues[offset / sizeof(int32_t)];
                for (uint32_t offset : originalDeps[id]) --nextReference[offset / sizeof(int32_t)];
                explore(nextPos, nextValues, nextReference);
            }
            assert(complete || progressed);
        };
        explore(positions, f.initial, originalCounters);
    }
}

int main() {
    using namespace mk;
    CompletionFixture local(2);
    local.notify(0, {1}); local.wait(1, {1}); local.queues({{0, 1}}); local.bind();
    checkInterleavings(local, [&] {
        const auto s = coalesceStaticCompletedDependencies(local.ctx, local.schedule);
        assert(s.waitChecks == 1 && s.waitChecksRemoved == 1 && s.updatesRemoved == 1);
        assert(s.unreadCounters == 1 && local.initial[COUNTER_INTERVAL / 4] == 0);
    });
    assert(coalesceStaticCompletedDependencies(local.ctx, local.schedule).waitChecksRemoved == 0);

    // A different lane's first reader still needs the publication even when
    // the local reader has a direct execution-order proof.
    CompletionFixture shared(3);
    shared.notify(0, {2}); shared.wait(1, {2}); shared.wait(2, {2});
    shared.queues({{0, 1}, {2}}); shared.bind();
    checkInterleavings(shared, [&] {
        const auto s = coalesceStaticCompletedDependencies(shared.ctx, shared.schedule);
        assert(s.waitChecksRemoved == 1 && s.updatesRemoved == 0 && s.unreadCounters == 0);
        assert(shared.info[1].myCount == 0 && shared.info[2].myCount == 1);
    });

    // Observing {A,B} proves a later {A}; merely executing A does not prove B.
    CompletionFixture subset(5);
    subset.notify(0, {3, 4}); subset.notify(1, {3});
    subset.wait(2, {3}); subset.wait(3, {4}); subset.wait(4, {3});
    subset.queues({{0, 4}, {1}, {2, 3}}); subset.bind();
    checkInterleavings(subset, [&] {
        const auto s = coalesceStaticCompletedDependencies(subset.ctx, subset.schedule);
        assert(s.waitChecksRemoved == 1 && s.updatesRemoved == 1);
        assert(subset.info[2].myCount == 1 && subset.info[4].myCount == 1);
    });

    // A MIX producer appearing on this queue proves only one of three
    // participants finished. Keep the consumer's full completion condition.
    CompletionFixture mixProducer(2);
    mixProducer.notify(0, {1}); mixProducer.wait(1, {1});
    mixProducer.queues({{0, 1}, {0}, {0}}); mixProducer.bind();
    checkInterleavings(mixProducer, [&] {
        const auto s = coalesceStaticCompletedDependencies(mixProducer.ctx, mixProducer.schedule);
        assert(s.waitChecksRemoved == 0 && s.updatesRemoved == 0);
        assert(mixProducer.initial[COUNTER_INTERVAL / 4] == 3);
    });

    // Shared MIX consumer metadata cannot drop a wait that only one lane
    // proves. Conversely, three independent prior observers can cover it.
    CompletionFixture mixConsumer(2);
    mixConsumer.notify(0, {1}); mixConsumer.wait(1, {1});
    mixConsumer.queues({{0, 1}, {1}, {1}}); mixConsumer.bind();
    checkInterleavings(mixConsumer, [&] {
        assert(coalesceStaticCompletedDependencies(mixConsumer.ctx, mixConsumer.schedule).waitChecksRemoved == 0);
    });
    CompletionFixture observers(5);
    observers.notify(0, {4});
    for (uint32_t id = 1; id < 5; ++id) observers.wait(id, {4});
    observers.queues({{0, 1, 4}, {2, 4}, {3, 4}}); observers.bind();
    checkInterleavings(observers, [&] {
        const auto s = coalesceStaticCompletedDependencies(observers.ctx, observers.schedule);
        assert(s.waitChecksRemoved == 4 && s.updatesRemoved == 0);
    });

    // End-to-end pass composition, shared source dep ranges, multiplicity,
    // and an unread counter that predated this pass.
    CompletionFixture pipeline(4);
    pipeline.notify(0, {2, 2, 3, 3}); pipeline.notify(1, {2, 2, 3, 3});
    pipeline.info[1].depListOffset = pipeline.info[0].depListOffset;
    pipeline.wait(2, {2, 3}); pipeline.wait(3, {3});
    pipeline.queues({{0, 1, 2, 3}}); pipeline.bind();
    checkInterleavings(pipeline, [&] {
        coalesceStaticNotifications(pipeline.ctx, pipeline.schedule);
        coalesceStaticCounters(pipeline.ctx, pipeline.schedule);
        coalesceStaticWaits(pipeline.ctx, pipeline.schedule);
        const auto s = coalesceStaticCompletedDependencies(pipeline.ctx, pipeline.schedule);
        assert(s.waitChecksRemoved == 1 && s.updatesRemoved == 2);
        for (const auto &entry : pipeline.info) assert(entry.myCount == 0 && entry.depCount == 0);
    });
    CompletionFixture unread(2);
    unread.notify(0, {1, 1}); unread.queues({{0}, {1}}); unread.bind();
    checkInterleavings(unread, [&] {
        const auto s = coalesceStaticCompletedDependencies(unread.ctx, unread.schedule);
        assert(s.waitChecksRemoved == 0 && s.updatesRemoved == 2 && s.unreadCounters == 1);
    });

    // Fail before mutation on malformed initial counts, ranges, waits or
    // duplicate queue ownership. Include the reset copy in validation.
    auto rejects = [&](auto mutate) {
        CompletionFixture bad(2);
        bad.notify(0, {1}); bad.wait(1, {1}); bad.queues({{0, 1}}); bad.bind();
        mutate(bad); const auto deps = bad.deps; const auto info = bad.info;
        bool rejected = false;
        try { coalesceStaticCompletedDependencies(bad.ctx, bad.schedule); }
        catch (const std::invalid_argument &) { rejected = true; }
        assert(rejected && deps == bad.deps);
        for (uint32_t id = 0; id < info.size(); ++id)
            assert(info[id].myCount == bad.info[id].myCount && info[id].depCount == bad.info[id].depCount);
    };
    rejects([](auto &f) { ++f.initial[COUNTER_INTERVAL / 4]; });
    rejects([](auto &f) { f.info[0].depCount = 2; });
    rejects([](auto &f) { f.info[1].myCounter[0] = f.tiles.size() * COUNTER_INTERVAL; });
    rejects([](auto &f) { f.info[1].myCount = MY_COUNTER_MAX_NUM + 1; });
    rejects([](auto &f) { f.info[1].skipPreDispatch = 1; });
    rejects([](auto &f) { f.schedule.tiles[1] = 0; });
    std::cout << "PASS: producer completion proofs and exhaustive small-graph interleavings\n";
}

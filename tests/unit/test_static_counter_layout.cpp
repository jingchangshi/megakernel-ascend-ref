#include "launch_plan/static_counter_layout.h"
#include <cassert>
#include <functional>
#include <iostream>
#include <set>

struct LayoutFixture {
    std::vector<mk::Tile> tiles;
    std::vector<mk::HostCounterSyncInfo> infos;
    std::vector<uint32_t> deps;
    std::vector<int32_t> counters, initial;
    mk::StaticSchedule schedule;
    mk::CbCtxBase ctx{};
    explicit LayoutFixture(uint32_t n) : tiles(n), infos(n),
        counters(size_t(n) * COUNTER_INTERVAL / 4), initial(counters.size()) {
        ctx.totalTileCount = n;
        for (auto &info : infos) info.depListOffset = 2 * n * COUNTER_INTERVAL;
    }
    void notify(uint32_t id, std::initializer_list<uint32_t> targets) {
        auto &info = infos[id];
        info.depListOffset = 2 * tiles.size() * COUNTER_INTERVAL + deps.size() * 4;
        info.depCount = targets.size();
        for (auto target : targets) deps.push_back(target * COUNTER_INTERVAL);
    }
    void wait(uint32_t id, std::initializer_list<uint32_t> targets) {
        infos[id].myCount = targets.size();
        size_t k = 0;
        for (auto target : targets) infos[id].myCounter[k++] = target * COUNTER_INTERVAL;
    }
    void queues(std::initializer_list<std::vector<uint32_t>> lanes) {
        schedule.offsets = {0};
        for (const auto &lane : lanes) {
            schedule.tiles.insert(schedule.tiles.end(), lane.begin(), lane.end());
            schedule.offsets.push_back(schedule.tiles.size());
        }
    }
    uint32_t start(uint32_t id) const {
        return (infos[id].depListOffset - 2 * tiles.size() * COUNTER_INTERVAL) / 4;
    }
    void bind() {
        ctx.tiles = tiles.data(); ctx.counterSyncInfo = infos.data();
        ctx.edgeCount = deps.size(); ctx.counterDepList = deps.data();
        std::fill(counters.begin(), counters.end(), 0);
        for (auto id : schedule.tiles)
            for (uint16_t k = 0; k < infos[id].depCount; ++k)
                ++counters[deps[start(id) + k] / 4];
        initial = counters; ctx.counters = counters.data(); ctx.countersCopy = initial.data();
    }
};

// Compare readiness and each publication under every legal queue interleaving.
// Repeat after restoring ONLY the padded counter prefix; the dependency list
// must survive replay unchanged. MIX publishes independently on all 3 lanes.
static void checkReplays(const LayoutFixture &f, const mk::StaticCounterLayout &layout) {
    auto bank = layout.bank;
    for (unsigned replay = 0; replay < 2; ++replay) {
        const size_t words = layout.counterBytes / 4;
        std::copy_n(layout.bank.begin(), words, bank.begin());
        std::set<std::vector<uint32_t>> visited;
        using Positions = std::vector<uint32_t>;
        std::function<void(Positions, std::vector<int32_t>, std::vector<uint32_t>)> explore;
        explore = [&](auto pos, auto reference, auto values) {
            if (!visited.insert(pos).second) return;
            bool complete = true, progressed = false;
            for (size_t lane = 0; lane < pos.size(); ++lane) {
                if (pos[lane] == f.schedule.offsets[lane + 1]) continue;
                complete = false;
                const uint32_t id = f.schedule.tiles[pos[lane]];
                const auto &oldInfo = f.infos[id];
                const auto &newInfo = layout.infos[id];
                bool oldReady = true, newReady = true;
                for (uint16_t k = 0; k < oldInfo.myCount; ++k) {
                    oldReady &= reference[oldInfo.myCounter[k] / 4] == 0;
                    newReady &= values[newInfo.myCounter[k] / 4] == 0;
                }
                assert(oldReady == newReady);
                if (!oldReady) continue;
                progressed = true;
                auto next = pos; auto ref = reference; auto val = values;
                ++next[lane];
                for (uint16_t k = 0; k < oldInfo.depCount; ++k) {
                    --ref[f.deps[f.start(id) + k] / 4];
                    --val[val[newInfo.depListOffset / 4 + k] / 4];
                }
                for (size_t logical = 0; logical < layout.logicalToSlot.size(); ++logical) {
                    const auto slot = layout.logicalToSlot[logical];
                    if (slot >= 0)
                        assert(ref[logical * COUNTER_INTERVAL / 4] == int32_t(val[size_t(slot) * 16]));
                }
                assert(std::equal(layout.bank.begin() + words, layout.bank.end(), val.begin() + words));
                explore(next, ref, val);
            }
            assert(complete || progressed);
            if (complete) {
                for (size_t slot = 0; slot < layout.counterCount; ++slot) assert(values[slot * 16] == 0);
                bank = values;
            }
        };
        explore({f.schedule.offsets.begin(), f.schedule.offsets.end() - 1}, f.initial, bank);
    }
}

static void rejects(const LayoutFixture &f) {
    bool rejected = false;
    try { mk::buildStaticCounterLayout(f.ctx, f.schedule); }
    catch (const std::invalid_argument &) { rejected = true; }
    assert(rejected);
}

int main() {
    LayoutFixture mix(6);
    mix.tiles[4].opId = mix.tiles[5].opId = UINT16_MAX;
    mix.notify(0, {4, 4}); mix.notify(1, {4});
    mix.wait(2, {5}); mix.wait(3, {4}); // referenced zero counter must be retained
    mix.infos[3].inlineSync = 1;
    mix.queues({{0, 1}, {0, 2}, {0, 3}}); mix.bind();
    const auto originalInfos = mix.infos;
    const auto originalDeps = mix.deps;
    const auto layout = mk::buildStaticCounterLayout(mix.ctx, mix.schedule);
    assert(layout.counterCount == 2 && layout.counterBytes == 128);
    assert(layout.logicalToSlot == std::vector<int32_t>({-1, -1, -1, -1, 0, 1}));
    assert(layout.bank[0] == 7 && layout.bank[16] == 0);
    assert(layout.infos[3].inlineSync == 1 && layout.infos[3].myCounter[0] == 0);
    assert(layout.infos[2].myCounter[0] == 64);
    for (size_t k = 0; k < layout.counterBytes / 4; ++k)
        if (k % 16) assert(layout.bank[k] == 0);
    assert(!memcmp(originalInfos.data(), mix.infos.data(), mix.infos.size() * sizeof(mix.infos[0])));
    assert(originalDeps == mix.deps && mix.counters == mix.initial);
    checkReplays(mix, layout);

    LayoutFixture distinct(6);
    distinct.tiles[4].opId = distinct.tiles[5].opId = UINT16_MAX;
    distinct.notify(0, {4, 5, 4}); distinct.notify(1, {5});
    distinct.wait(2, {4}); distinct.wait(3, {5});
    distinct.queues({{0, 2}, {1, 3}}); distinct.bind();
    const auto isolated = mk::buildStaticCounterLayout(distinct.ctx, distinct.schedule);
    assert(isolated.counterCount == 2 && isolated.bank[0] == 2 && isolated.bank[16] == 2);
    const size_t depStart = isolated.infos[0].depListOffset / 4;
    assert(isolated.bank[depStart] == 0 && isolated.bank[depStart + 1] == 64 &&
        isolated.bank[depStart + 2] == 0);
    checkReplays(distinct, isolated);

    LayoutFixture shared(4);
    shared.notify(0, {3});
    shared.infos[1] = shared.infos[0]; // input lists may share a source range
    shared.wait(2, {3}); shared.wait(3, {3});
    shared.queues({{0, 2}, {1, 3}}); shared.bind();
    const auto sharedLayout = mk::buildStaticCounterLayout(shared.ctx, shared.schedule);
    assert(sharedLayout.counterCount == 1 && sharedLayout.bank[0] == 2);
    assert(sharedLayout.infos[0].depListOffset != sharedLayout.infos[1].depListOffset);
    checkReplays(shared, sharedLayout);

    LayoutFixture empty(2);
    empty.queues({{0}, {1}}); empty.bind();
    const auto noCounters = mk::buildStaticCounterLayout(empty.ctx, empty.schedule);
    assert(noCounters.counterCount == 0 && noCounters.counterBytes == 64 && noCounters.bank.size() == 16);
    checkReplays(empty, noCounters);

    ++mix.initial[4 * COUNTER_INTERVAL / 4]; rejects(mix); --mix.initial[4 * COUNTER_INTERVAL / 4];
    mix.infos[3].myCount = MY_COUNTER_MAX_NUM + 1; rejects(mix); mix.infos[3] = originalInfos[3];
    mix.infos[3].myCounter[0] = 1; rejects(mix); mix.infos[3] = originalInfos[3];
    mix.infos[3].myCounter[0] = 6 * COUNTER_INTERVAL; rejects(mix); mix.infos[3] = originalInfos[3];
    ++mix.infos[0].depListOffset; rejects(mix); mix.infos[0] = originalInfos[0];
    mix.infos[0].depCount = UINT16_MAX; rejects(mix); mix.infos[0] = originalInfos[0];
    mix.deps[0] = 6 * COUNTER_INTERVAL; rejects(mix); mix.deps = originalDeps;
    mix.ctx.counterDepList = mix.deps.data();
    mix.schedule.tiles[1] = 0; rejects(mix);
    std::cout << "PASS: compact counter mapping, MIX/multiplicity, shared lists, zero readers, replay and validation\n";
}

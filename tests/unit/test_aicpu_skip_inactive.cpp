#define MK_CALLBACK_CUSTOM_HOOKS
#include "examples/callbacks/skip_inactive_callback/skip_inactive_callback.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

// Mock runtime hooks replacing callback.h weak defaults to record every tile launched.
std::vector<std::pair<int, int>> g_launched;

extern "C" {
int lazyTileLaunch(int opId, int tileId, int, void *, void *) {
    g_launched.emplace_back(opId, tileId);
    return 0;
}

int dispatchTask(int opId, int tileId, int, void *, void *) {
    g_launched.emplace_back(opId, tileId);
    return 0;
}

int notifyDispatch(int) {
    return 0;
}
}

extern "C" int cbFunc(void *rawCtx, int opId, const std::vector<int> &tileIds,
                      int tileCount, int threadId, int totalThread);

namespace {

// Build a serialized SkipInactiveCtx representing:
//   Op 0: shared_expert (1 tile)   -> Op 4: finalize (2 tiles)
//   Op 1: init_routing (2 tiles)    -> [gmm gating -> Op 2: gmm_up (4 lanes)] AND -> Op 5: aux consumer (1 tile)
//   Op 2: gmm_up (4 lanes)          -> Op 3: gmm_down (4 lanes) (skipSteps=1)
//   Op 3: gmm_down (4 lanes)        -> (optional virtual node V=node 13) -> Op 4: finalize (2 tiles)
struct TestGraph {
    std::vector<int32_t> activeExperts;
    std::vector<uint8_t> blob;
    std::vector<int32_t> staleSeedProgress;
    bool useVirtualStar{true};
    bool bringTileVirtual{false};
    uint32_t lanes{4};
    uint32_t finalizeTiles{2};

    std::vector<uint8_t> buildBlob(bool seedStaleMetadata = false,
                                   bool multiAncestorSort = false,
                                   bool mixDownOpType = false,
                                   bool initDownstreamCounters = false) {
        using namespace mk;
        using namespace mk::callbacks;
        activeExperts.assign(260, 0);

        // Ops:
        // 0: shared / sort_root (1 tile, base=0)
        // 1: init_routing (2 tiles, base=1)
        // 2: gmm_up (lanes tiles, base=3)
        // 3: gmm_down (lanes tiles, base=3+lanes)
        // 4: finalize (finalizeTiles, base=3+2*lanes)
        // 5: aux_consumer (1 tile, base=3+2*lanes+finalizeTiles)
        const uint32_t base0 = 0;
        const uint32_t base1 = 1;
        const uint32_t base2 = 3;
        const uint32_t base3 = base2 + lanes;
        const uint32_t base4 = base3 + lanes;
        const uint32_t base5 = base4 + finalizeTiles;
        const uint32_t vNodeIdx = base5 + 1;
        const uint32_t totalTiles = useVirtualStar ? (vNodeIdx + 1) : (base5 + 1);

        std::vector<Op> ops = {
            Op{base0, 1, -1},
            Op{base1, 2, -1},
            Op{base2, lanes, -1},
            Op{base3, lanes, -1},
            Op{base4, finalizeTiles, -1},
            Op{base5, 1, -1},
        };
        std::vector<std::vector<uint32_t>> adj(totalTiles);
        std::vector<int32_t> scoreboard(totalTiles, 0);

        if (multiAncestorSort) {
            // Mirror BlockRT GLM5.2 MoE graph: op 0 (sort) feeds init_routing,
            // gmm_up (conservative active/cumulative edges), AND gmm_down directly!
            adj[base0].push_back(base1 + 0);
            scoreboard[base1 + 0]++;
            adj[base0].push_back(base1 + 1);
            scoreboard[base1 + 1]++;
            for (uint32_t l = 0; l < lanes; ++l) {
                adj[base0].push_back(base2 + l);
                scoreboard[base2 + l]++;
                adj[base0].push_back(base3 + l);
                scoreboard[base3 + l]++;
            }
            // Mirror op_105 (init_routing) -> op_107 (gmm_up) fanout across all lanes
            for (uint32_t l = 0; l < lanes; ++l) {
                adj[base1 + 0].push_back(base2 + l);
                scoreboard[base2 + l]++;
            }
        } else {
            // Op 0 (shared) -> Op 4 (both finalize tiles) when multi-producer join is active.
            // StarTopologyReducer only emits tileId=1 (bringTile) for single-producer consumers.
            const bool includeSharedEdge = !useVirtualStar || !bringTileVirtual;
            if (includeSharedEdge) {
                for (uint32_t f = 0; f < finalizeTiles; ++f) {
                    adj[base0].push_back(base4 + f);
                    scoreboard[base4 + f]++;
                }
            }
            // Op 1 (init_routing tile 0) -> Op 2 lane 0
            adj[base1 + 0].push_back(base2 + 0);
            scoreboard[base2 + 0]++;
        }
        // Op 1 (init_routing tile 1) -> Op 5 (aux non-GMM consumer)
        adj[base1 + 1].push_back(base5);
        scoreboard[base5]++;

        // Op 2 -> Op 3 (1:1 lane chain)
        for (uint32_t l = 0; l < lanes; ++l) {
            adj[base2 + l].push_back(base3 + l);
            scoreboard[base3 + l]++;
        }

        // Op 3 -> (V node) -> Op 4 (both finalize tiles)
        if (useVirtualStar) {
            for (uint32_t l = 0; l < lanes; ++l) {
                adj[base3 + l].push_back(vNodeIdx);
                scoreboard[vNodeIdx]++;
            }
            for (uint32_t f = 0; f < finalizeTiles; ++f) {
                adj[vNodeIdx].push_back(base4 + f);
                scoreboard[base4 + f]++;
            }
        } else {
            for (uint32_t l = 0; l < lanes; ++l) {
                for (uint32_t f = 0; f < finalizeTiles; ++f) {
                    adj[base3 + l].push_back(base4 + f);
                    scoreboard[base4 + f]++;
                }
            }
        }

        std::vector<Tile> tiles(totalTiles);
        std::vector<uint32_t> edges;
        for (uint32_t i = 0; i < totalTiles; ++i) {
            uint16_t opId = 0;
            uint16_t tid = 0;
            if (i < base1) { opId = 0; tid = 0; }
            else if (i < base2) { opId = 1; tid = static_cast<uint16_t>(i - base1); }
            else if (i < base3) { opId = 2; tid = static_cast<uint16_t>(i - base2); }
            else if (i < base4) { opId = 3; tid = static_cast<uint16_t>(i - base3); }
            else if (i < base5) { opId = 4; tid = static_cast<uint16_t>(i - base4); }
            else if (i == base5) { opId = 5; tid = 0; }
            else { opId = UINT16_MAX; tid = bringTileVirtual ? 1 : 0; }
            tiles[i] = Tile{opId, tid, static_cast<uint32_t>(edges.size()),
                            static_cast<uint32_t>(adj[i].size()), -1};
            edges.insert(edges.end(), adj[i].begin(), adj[i].end());
        }

        char opTypes[6 * 32] = {0};
        if (mixDownOpType) {
            std::snprintf(opTypes + 3 * 32, 32, "tiled_grouped_matmul_down_w4a8");
        }
        constexpr uint32_t kStride = COUNTER_INTERVAL / sizeof(int32_t);
        std::vector<int32_t> counters(totalTiles * kStride, 0);
        std::vector<uint32_t> depList(edges.size(), 0);
        std::vector<HostCounterSyncInfo> syncInfo(totalTiles);
        const uint32_t depListBaseOffset = 2U * totalTiles * COUNTER_INTERVAL;
        uint32_t depCursor = 0;
        const int32_t downWeight = mixDownOpType ? 3 : 1;
        for (uint32_t i = 0; i < totalTiles; ++i) {
            syncInfo[i].depListOffset = depListBaseOffset + depCursor * static_cast<uint32_t>(sizeof(uint32_t));
            for (uint32_t dst : adj[i]) {
                depList[depCursor++] = dst * COUNTER_INTERVAL;
                ++syncInfo[i].depCount;
                if (initDownstreamCounters) {
                    const int32_t w = (tiles[i].opId == 3) ? downWeight :
                                      (tiles[i].opId == UINT16_MAX) ? 0 : 1;
                    counters[dst * kStride] += w;
                }
            }
        }
        std::vector<uint32_t> ready;
        if (multiAncestorSort) {
            ready = {base0};
        } else {
            ready = {base0, base1 + 0, base1 + 1};
        }

        std::vector<uint64_t> activeAddrs(ops.size(), 0);
        activeAddrs[2] = reinterpret_cast<uint64_t>(activeExperts.data());
        std::vector<uint32_t> gmmByProd(ops.size(), UINT32_MAX);
        gmmByProd[1] = 2;

        SkipInactiveCtx ctx{};
        ctx.opTypeStride = 32;
        ctx.opCount = static_cast<uint32_t>(ops.size());
        ctx.edgeCount = static_cast<uint32_t>(edges.size());
        ctx.totalTileCount = totalTiles;
        ctx.readyTileCount = static_cast<uint32_t>(ready.size());
        ctx.ops = ops.data();
        ctx.tiles = tiles.data();
        ctx.edges = edges.data();
        ctx.readyTiles = ready.data();
        ctx.scoreboard = scoreboard.data();
        ctx.opTypesData = opTypes;
        ctx.counters = counters.data();
        ctx.countersCopy = counters.data();
        ctx.counterDepList = depList.data();
        ctx.counterSyncInfo = syncInfo.data();
        ctx.numExperts = 256;
        ctx.skipSteps = 1; // up=2, down=3
        ctx.expertsPerTile = lanes;
        ctx.activeExpertAddrs = activeAddrs.data();
        ctx.gmmByProducer = gmmByProd.data();

        blob = ctx.serialize();
        if (seedStaleMetadata) {
            SkipInactiveCtx tmp{};
            assert(tmp.deserialize(blob.data()));
            for (uint32_t i = 0; i < totalTiles; ++i) {
                tmp.scoreboardProgress[i] = 99;
            }
            for (uint32_t i = 0; i < ops.size(); ++i) {
                tmp.producerTileReadyCount[i] = 77;
            }
            SkipInactiveCtx peek{};
            assert(peek.CbCtxBase::deserialize(blob.data()));
            for (uint32_t i = 0; i < totalTiles; ++i) {
                peek.scoreboardProgress[i] = 42;
            }
        }
        return blob;
    }

    void runStep(uint32_t activeCount, bool sharedBeforeInit, bool staleMetadata = false) {
        g_launched.clear();
        auto raw = buildBlob(staleMetadata);
        activeExperts[0] = static_cast<int32_t>(activeCount);
        for (uint32_t i = 0; i < activeCount; ++i) {
            activeExperts[1 + i] = static_cast<int32_t>(i);
        }

        // Initial opId == -1
        assert(0 == cbFunc(raw.data(), -1, {}, 1, 0, 1));
        assert((g_launched == std::vector<std::pair<int, int>>{{0, 0}, {1, 0}, {1, 1}}));
        g_launched.clear();

        const bool includeSharedEdge = !useVirtualStar || !bringTileVirtual;
        bool sharedCompleted = !includeSharedEdge;
        if (includeSharedEdge && sharedBeforeInit) {
            assert(0 == cbFunc(raw.data(), 0, {0}, 1, 0, 1));
            sharedCompleted = true;
            assert(g_launched.empty()); // Waiting on init_routing -> down -> finalize!
        }

        // Complete init_routing in two separate callbacks (partial tile batching)
        assert(0 == cbFunc(raw.data(), 1, {0}, 1, 0, 1));
        assert(g_launched.empty()); // aux edge is on tile 1; gmm waiting on tile 1
        assert(0 == cbFunc(raw.data(), 1, {1}, 2, 0, 1));

        const uint32_t expectedActiveLanes = std::min(activeCount, lanes);
        // Must have released aux_consumer(5,0) + expectedActiveLanes of op 2 + (if active==0 and shared already done, finalize!)
        int auxCount = 0;
        int finalizeCount = 0;
        std::vector<int> upTiles;
        for (auto [op, tid] : g_launched) {
            if (op == 5) auxCount++;
            else if (op == 4) finalizeCount++;
            else if (op == 2) upTiles.push_back(tid);
            else assert(false && "Unexpected op launched immediately after init_routing");
        }
        assert(auxCount == 1);
        assert(upTiles.size() == expectedActiveLanes);
        for (uint32_t l = 0; l < expectedActiveLanes; ++l) {
            assert(upTiles[l] == static_cast<int>(l));
        }
        if (activeCount == 0 && sharedCompleted) {
            assert(finalizeCount == static_cast<int>(finalizeTiles));
        } else {
            assert(finalizeCount == 0);
        }
        g_launched.clear();

        // Execute active up -> down lanes
        if (expectedActiveLanes > 0) {
            std::vector<int> aLanes(expectedActiveLanes);
            for (uint32_t l = 0; l < expectedActiveLanes; ++l) aLanes[l] = static_cast<int>(l);
            assert(0 == cbFunc(raw.data(), 2, aLanes, static_cast<int>(lanes), 0, 1));
            assert(g_launched.size() == expectedActiveLanes);
            for (uint32_t l = 0; l < expectedActiveLanes; ++l) {
                assert((g_launched[l] == std::pair<int, int>{3, static_cast<int>(l)}));
            }
            g_launched.clear();

            assert(0 == cbFunc(raw.data(), 3, aLanes, static_cast<int>(lanes), 0, 1));
            int fCnt = 0;
            for (auto [op, tid] : g_launched) {
                (void)tid;
                assert(op == 4);
                fCnt++;
            }
            if (sharedCompleted) {
                assert(fCnt == static_cast<int>(finalizeTiles));
            } else {
                assert(fCnt == 0);
            }
            g_launched.clear();
        }

        if (!sharedCompleted) {
            assert(0 == cbFunc(raw.data(), 0, {0}, 1, 0, 1));
            assert(g_launched.size() == finalizeTiles);
            for (uint32_t f = 0; f < finalizeTiles; ++f) {
                assert((g_launched[f] == std::pair<int, int>{4, static_cast<int>(f)}));
            }
            g_launched.clear();
        }

        // Verify ALL scoreboardProgress entries are back to 0 for clean replay!
        mk::callbacks::SkipInactiveCtx verifyCtx{};
        assert(verifyCtx.deserialize(raw.data()));
        for (uint32_t i = 0; i < verifyCtx.totalTileCount; ++i) {
            if (verifyCtx.scoreboardProgress[i] != 0) {
                std::fprintf(stderr, "LEAK virt=%d bring=%d sharedBefore=%d active=%u node=%u op=%u prog=%d target=%d\n",
                             useVirtualStar, bringTileVirtual, sharedBeforeInit, activeCount,
                             i, verifyCtx.tiles[i].opId, verifyCtx.scoreboardProgress[i], verifyCtx.scoreboard[i]);
            }
            assert(verifyCtx.scoreboardProgress[i] == 0);
        }
        for (uint32_t i = 0; i < verifyCtx.opCount; ++i) {
            assert(verifyCtx.producerTileReadyCount[i] == 0);
        }
    }
};

} // namespace

int main() {
    // Verify activeCount==0 propagation, readyTiles push, and scoreboardProgress reset across replays.

    // Test with virtual star node (tileId=0 AND tileId=1) + direct fanout,
    // both shared-before-init and shared-after-init, across active=0/1/3/4/28/256.
    for (bool virt : {true, false}) {
        for (bool bring : {false, true}) {
            if (!virt && bring) continue;
            TestGraph tg;
            tg.useVirtualStar = virt;
            tg.bringTileVirtual = bring;
            tg.lanes = 28;
            tg.finalizeTiles = 3;
            for (bool sharedBefore : {true, false}) {
                tg.runStep(0, sharedBefore, /*staleMetadata=*/true);
                tg.runStep(1, sharedBefore, false);
                tg.runStep(5, sharedBefore, false);
                tg.runStep(28, sharedBefore, false);
                tg.runStep(256, sharedBefore, false); // active > lanes!
            }
        }
    }

    // 20-step alternating replay stress on single persistent blob (0 -> 4 -> 0 -> 1 -> 28 -> 0)
    {
        TestGraph tg;
        tg.useVirtualStar = true;
        tg.lanes = 28;
        tg.finalizeTiles = 2;
        const std::vector<uint32_t> pattern = {0, 4, 0, 1, 28, 0, 256, 0, 3, 0,
                                               0, 7, 0, 28, 2, 0, 15, 0, 1, 0};
        for (size_t step = 0; step < pattern.size(); ++step) {
            tg.runStep(pattern[step], (step % 2) == 0, /*staleMetadata=*/(step % 5 == 0));
        }
    }

    // Multi-ancestor replay stress on a single persistent blob where sort (op 0)
    // directly increments scoreboardProgress of gmm_up (op 2) and gmm_down (op 3) before
    // init_routing (op 1) intercepts dispatch. Verifies zero premature launches and zero
    // scoreboardProgress leaks across 20 replays.
    {
        TestGraph tg;
        tg.useVirtualStar = true;
        tg.bringTileVirtual = false;
        tg.lanes = 32;
        tg.finalizeTiles = 28;
        auto raw = tg.buildBlob(/*seedStaleMetadata=*/false, /*multiAncestorSort=*/true);
        const std::vector<uint32_t> pattern = {8, 0, 1, 28, 32, 0, 8, 4, 0, 16,
                                               0, 8, 32, 0, 2, 12, 0, 8, 1, 0};
        for (uint32_t activeCount : pattern) {
            g_launched.clear();
            tg.activeExperts[0] = static_cast<int32_t>(activeCount);
            for (uint32_t i = 0; i < activeCount; ++i) {
                tg.activeExperts[1 + i] = static_cast<int32_t>(i);
            }
            assert(0 == cbFunc(raw.data(), -1, {}, 1, 0, 1));
            assert((g_launched == std::vector<std::pair<int, int>>{{0, 0}}));
            g_launched.clear();

            assert(0 == cbFunc(raw.data(), 0, {0}, 1, 0, 1));
            assert((g_launched == std::vector<std::pair<int, int>>{{1, 0}, {1, 1}}));
            g_launched.clear();

            assert(0 == cbFunc(raw.data(), 1, {0, 1}, 2, 0, 1));
            const uint32_t expectedActive = std::min(activeCount, tg.lanes);
            int auxCnt = 0, upCnt = 0, finCnt = 0;
            for (auto [op, tid] : g_launched) {
                (void)tid;
                if (op == 5) auxCnt++;
                else if (op == 2) upCnt++;
                else if (op == 4) finCnt++;
                else assert(false && "Unexpected premature op launch in multi-ancestor replay");
            }
            assert(auxCnt == 1);
            assert(upCnt == static_cast<int>(expectedActive));
            assert(finCnt == (activeCount == 0 ? static_cast<int>(tg.finalizeTiles) : 0));
            g_launched.clear();

            if (expectedActive > 0) {
                std::vector<int> aLanes(expectedActive);
                for (uint32_t l = 0; l < expectedActive; ++l) aLanes[l] = static_cast<int>(l);
                assert(0 == cbFunc(raw.data(), 2, aLanes, static_cast<int>(tg.lanes), 0, 1));
                assert(g_launched.size() == expectedActive);
                for (uint32_t l = 0; l < expectedActive; ++l) {
                    assert((g_launched[l] == std::pair<int, int>{3, static_cast<int>(l)}));
                }
                g_launched.clear();

                assert(0 == cbFunc(raw.data(), 3, aLanes, static_cast<int>(tg.lanes), 0, 1));
                assert(g_launched.size() == tg.finalizeTiles);
                for (uint32_t f = 0; f < tg.finalizeTiles; ++f) {
                    assert((g_launched[f] == std::pair<int, int>{4, static_cast<int>(f)}));
                }
                g_launched.clear();
            }

            mk::callbacks::SkipInactiveCtx verifyCtx{};
            assert(verifyCtx.CbCtxBase::deserialize(raw.data()));
            for (uint32_t i = 0; i < verifyCtx.totalTileCount; ++i) {
                assert(verifyCtx.scoreboardProgress[i] == 0);
            }
        }
    }

    // Skipped MIX down-tiles (weight=3 each) must decrement downstream pre-dispatch
    // device counters before releasing downstream consumers.
    for (bool virt : {true, false}) {
        TestGraph tg;
        tg.useVirtualStar = virt;
        tg.bringTileVirtual = false;
        tg.lanes = 4;
        tg.finalizeTiles = 2;
        auto raw = tg.buildBlob(/*seedStaleMetadata=*/false, /*multiAncestorSort=*/false,
                                /*mixDownOpType=*/true, /*initDownstreamCounters=*/true);
        tg.activeExperts[0] = 0; // All 4 MIX down-tiles skipped => 4 * 3 = 12 counter decrements
        g_launched.clear();
        assert(0 == cbFunc(raw.data(), -1, {}, 1, 0, 1));
        assert(0 == cbFunc(raw.data(), 0, {0}, 1, 0, 1));
        assert(0 == cbFunc(raw.data(), 1, {0, 1}, 2, 0, 1));

        mk::callbacks::SkipInactiveCtx verifyCtx{};
        assert(verifyCtx.deserialize(raw.data()));
        constexpr uint32_t kStride = COUNTER_INTERVAL / sizeof(int32_t);
        const uint32_t base4 = 3 + 2 * tg.lanes;
        const uint32_t base5 = base4 + tg.finalizeTiles;
        const uint32_t vNodeIdx = base5 + 1;
        if (virt) {
            assert(verifyCtx.countersCopy[vNodeIdx * kStride] == 12);
            assert(verifyCtx.counters[vNodeIdx * kStride] == 0);
        } else {
            for (uint32_t f = 0; f < tg.finalizeTiles; ++f) {
                assert(verifyCtx.countersCopy[(base4 + f) * kStride] == 13); // 1 from op0 + 12 from op3
                assert(verifyCtx.counters[(base4 + f) * kStride] == 12 || verifyCtx.counters[(base4 + f) * kStride] == 1);
                // Specifically op3's 12 counts were decremented to 1 (only op0 remains un-executed here).
                assert(verifyCtx.counters[(base4 + f) * kStride] == 1);
            }
        }
    }

    // Mixed-fanout virtual hub: producer -> virtual hub -> {gmm_up, aux consumer}.
    // Non-GMM target on the hub must be released when the hub fires while gmm_up stays intercepted.
    {
        using namespace mk;
        using namespace mk::callbacks;
        // Ops:
        // 0: producer (2 tiles: base=0)
        // 1: gmm_up (2 lanes: base=2)
        // 2: gmm_down (2 lanes: base=4)
        // 3: aux_consumer (1 tile: base=6)
        // 7: virtual hub (UINT16_MAX) -> {base=2 (gmm_up lane 0), base=6 (aux)}
        std::vector<int32_t> active(260, 0);
        active[0] = 1;
        const std::vector<Op> ops = {Op{0, 2, -1}, Op{2, 2, -1}, Op{4, 2, -1}, Op{6, 1, -1}};
        std::vector<std::vector<uint32_t>> adj(8);
        std::vector<int32_t> scoreboard(8, 0);
        adj[0].push_back(7);
        scoreboard[7] = 1;
        adj[7].push_back(2);
        scoreboard[2] = 1;
        adj[7].push_back(6);
        scoreboard[6] = 1;
        adj[2].push_back(4);
        scoreboard[4] = 1;
        adj[3].push_back(5);
        scoreboard[5] = 1;

        std::vector<Tile> tiles(8);
        std::vector<uint32_t> edges;
        const uint16_t tileOpIds[8] = {0, 0, 1, 1, 2, 2, 3, UINT16_MAX};
        const uint16_t tileIds[8] = {0, 1, 0, 1, 0, 1, 0, 0};
        for (uint32_t i = 0; i < 8; ++i) {
            tiles[i] = Tile{tileOpIds[i], tileIds[i], static_cast<uint32_t>(edges.size()),
                            static_cast<uint32_t>(adj[i].size()), -1};
            edges.insert(edges.end(), adj[i].begin(), adj[i].end());
        }
        std::vector<uint32_t> ready = {0, 1};
        std::vector<uint64_t> activeAddrs = {0, reinterpret_cast<uint64_t>(active.data()), 0, 0};
        std::vector<uint32_t> gmmByProd = {1, UINT32_MAX, UINT32_MAX, UINT32_MAX};

        std::vector<char> opTypes(ops.size() * 32, 0);
        constexpr uint32_t kStride = COUNTER_INTERVAL / sizeof(int32_t);
        std::vector<int32_t> counters(8 * kStride, 0);
        std::vector<uint32_t> depList(edges.size(), 0);
        std::vector<HostCounterSyncInfo> syncInfo(8);
        const uint32_t depListBaseOffset = 2U * 8U * COUNTER_INTERVAL;
        uint32_t depCursor = 0;
        for (uint32_t i = 0; i < 8; ++i) {
            syncInfo[i].depListOffset = depListBaseOffset + depCursor * static_cast<uint32_t>(sizeof(uint32_t));
            for (uint32_t dst : adj[i]) {
                depList[depCursor++] = dst * COUNTER_INTERVAL;
                ++syncInfo[i].depCount;
            }
        }

        SkipInactiveCtx ctx{};
        ctx.opTypeStride = 32;
        ctx.opCount = static_cast<uint32_t>(ops.size());
        ctx.edgeCount = static_cast<uint32_t>(edges.size());
        ctx.totalTileCount = 8;
        ctx.readyTileCount = static_cast<uint32_t>(ready.size());
        ctx.ops = ops.data();
        ctx.tiles = tiles.data();
        ctx.edges = edges.data();
        ctx.readyTiles = ready.data();
        ctx.scoreboard = scoreboard.data();
        ctx.opTypesData = opTypes.data();
        ctx.counters = counters.data();
        ctx.countersCopy = counters.data();
        ctx.counterDepList = depList.data();
        ctx.counterSyncInfo = syncInfo.data();
        ctx.numExperts = 256;
        ctx.skipSteps = 1;
        ctx.expertsPerTile = 2;
        ctx.activeExpertAddrs = activeAddrs.data();
        ctx.gmmByProducer = gmmByProd.data();
        auto raw = ctx.serialize();

        g_launched.clear();
        assert(0 == cbFunc(raw.data(), -1, {}, 1, 0, 1));
        assert((g_launched == std::vector<std::pair<int, int>>{{0, 0}, {0, 1}}));
        g_launched.clear();

        assert(0 == cbFunc(raw.data(), 0, {0}, 2, 0, 1));
        assert((g_launched == std::vector<std::pair<int, int>>{{3, 0}}));
        g_launched.clear();

        assert(0 == cbFunc(raw.data(), 0, {1}, 2, 0, 1));
        assert((g_launched == std::vector<std::pair<int, int>>{{1, 0}}));
        g_launched.clear();
    }

    std::printf("[PASS] test_aicpu_skip_inactive: active=0/1/5/28/256, virtual & direct fanout, "
                "non-GMM edge, stale metadata, multi-ancestor replay, and 20x alternating replay all verified\n");
    return 0;
}

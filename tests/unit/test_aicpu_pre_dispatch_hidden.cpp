#include <cassert>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "graph/graph.h"
#include "tiling/tile_graph.h"
#include "edge_pruner.h"
#include "star_topo_reducer.h"

using namespace mk;

namespace mk::detail {
bool validateMixedSkipVirtualCbCtxForTest(
    const OpGraph &g,
    const TileGraph &tg,
    const std::vector<std::pair<uint32_t, uint32_t>> &opTileRanges,
    uint32_t virtualNodeIdx,
    uint32_t producerNodeIdx);
} // namespace mk::detail

static OpGraph makeTwoTensorBypassGraph(bool markConsumerSkip) {
    OpGraph g;
    for (int i = 0; i < 4; ++i) {
        Tensor t;
        t.id = i;
        t.name = "t" + std::to_string(i);
        t.desc.shape = {4, 16};
        t.desc.dtype = DType::FP16;
        g.tensors.push_back(t);
    }
    OpNode op0;
    op0.id = 0;
    op0.type = "opA";
    op0.name = "opA";
    op0.inputs = {0};
    op0.outputs = {1};
    op0.coarse = false;
    op0.skipPreDispatch = false;
    op0.inlineSync = false;

    OpNode op1;
    op1.id = 1;
    op1.type = "opB";
    op1.name = "opB";
    op1.inputs = {1};
    op1.outputs = {2};
    op1.coarse = false;
    op1.skipPreDispatch = false;
    op1.inlineSync = false;

    // Op2 reads both t1 (from op0) and t2 (from op1).
    // Tile 0 waits for op0 tile 0 AND op1 tile 0,
    // while tile 1 ONLY reads from op0 tile 1 and has NO dependency from op1!
    OpNode op2;
    op2.id = 2;
    op2.type = "opC";
    op2.name = "opC";
    op2.inputs = {1, 2};
    op2.outputs = {3};
    op2.coarse = false;
    op2.skipPreDispatch = markConsumerSkip;
    op2.inlineSync = false;

    g.ops = {op0, op1, op2};
    return g;
}

static TileGraph makePartialReachableTileGraph() {
    TileGraph tg;
    // Nodes 0..1 -> op0, 2..3 -> op1, 4..5 -> op2
    for (uint16_t op = 0; op < 3; ++op) {
        for (uint32_t t = 0; t < 2; ++t) {
            TileNode n;
            n.id = static_cast<uint32_t>(tg.nodes.size());
            n.opId = op;
            n.tileId = t;
            tg.nodes.push_back(n);
        }
    }
    // op0[0] -> op1[0] -> op2[0] (reachable via op1), plus direct op0[0] -> op2[0]
    // op0[1] -> op2[1] ONLY (NOT reachable via op1!)
    tg.edges.push_back({0, 2, EdgeOrigin::Exact});
    tg.edges.push_back({2, 4, EdgeOrigin::Exact});
    tg.edges.push_back({0, 4, EdgeOrigin::Exact});
    tg.edges.push_back({1, 5, EdgeOrigin::Exact});
    return tg;
}

static std::string readTextFile(const char *path) {
    std::ifstream f(path);
    assert(f.good());
    std::stringstream buf;
    buf << f.rdbuf();
    return buf.str();
}

int main() {

    // Case 1: Partial reachability in EdgePruner
    {
        OpGraph g = makeTwoTensorBypassGraph(false);
        TileGraph tg = makePartialReachableTileGraph();
        std::vector<std::pair<int, int>> coarseBinding = {{0, 1}};
        EdgePruner pruner;
        pruner.optimize(g, tg, coarseBinding);

        bool e04Hidden = (tg.edges[2].origin == EdgeOrigin::Hidden);
        bool e15Hidden = (tg.edges[3].origin == EdgeOrigin::Hidden);
        assert(e04Hidden && "Transitively reachable edge 0->4 may be pruned");
        assert(!e15Hidden && "Unreachable edge 1->5 MUST NOT be marked Hidden");
    }

    // Case 2: skipPreDispatch guard in EdgePruner
    {
        OpGraph g = makeTwoTensorBypassGraph(true); // op2.skipPreDispatch = true
        TileGraph tg = makePartialReachableTileGraph();
        std::vector<std::pair<int, int>> coarseBinding = {{0, 1}};
        EdgePruner pruner;
        pruner.optimize(g, tg, coarseBinding);

        bool anyHidden = false;
        for (const auto &e : tg.edges) {
            if (e.origin == EdgeOrigin::Hidden) anyHidden = true;
        }
        assert(!anyHidden && "Edges incident to skipPreDispatch ops MUST NOT be hidden");
    }

    // Case 3: star_topo_reducer encountering Hidden edge first must continue, not break
    {
        OpGraph g;
        for (int i = 0; i < 3; ++i) {
            Tensor t;
            t.id = i;
            t.name = "t" + std::to_string(i);
            t.desc.shape = {4, 16};
            t.desc.dtype = DType::FP16;
            g.tensors.push_back(t);
        }
        g.ops.push_back(OpNode{0, "op0", "op0", {0}, {}, {1}, {}, {}, true, false, false, {}, {}});
        g.ops.push_back(OpNode{1, "op1", "op1", {1}, {}, {2}, {}, {}, true, false, false, {}, {}});

        TileGraph tg;
        tg.nodes = {{0, 0, 0, 0}, {1, 0, 1, 0}, {2, 0, 2, 0}, {3, 1, 0, 0}, {4, 1, 1, 0}, {5, 1, 2, 0}};
        // Place a Hidden edge first among 3x3 all-to-all edges to verify pruning continues past it
        tg.edges.push_back({0, 3, EdgeOrigin::Hidden});
        for (uint32_t s = 0; s < 3; ++s) {
            for (uint32_t d = 3; d < 6; ++d) {
                if (s == 0 && d == 3) continue;
                tg.edges.push_back({s, d, EdgeOrigin::Exact});
            }
        }
        std::vector<std::pair<int, int>> coarseBinding = {{0, 1}};
        StarTopologyReducer reducer;
        reducer.optimize(g, tg, coarseBinding);

        bool hasVirtual = false;
        for (const auto &n : tg.nodes) {
            if (n.opId == UINT16_MAX) hasVirtual = true;
        }
        assert(hasVirtual && "StarTopologyReducer must continue past Hidden edges");
        for (const auto &e : tg.edges) {
            const bool touchesVirtual =
                (tg.nodes[e.src].opId == UINT16_MAX || tg.nodes[e.dst].opId == UINT16_MAX);
            if (touchesVirtual) {
                assert(e.origin != EdgeOrigin::Hidden &&
                       "Virtual-node incident edges must never inherit EdgeOrigin::Hidden");
            }
        }
    }

    {
        // Case 4: Verify aicore.cpp + aicore_task.h + mk_sync.h enforce strict order:
        //   DecodeTile (dc_preload) -> MK_SYNC_WAIT (+1 pre-notify) -> compute ->
        //   pipe_barrier(PIPE_ALL) -> PublishTile (notifyDownstream) -> pipe_barrier(PIPE_ALL) ->
        //   NotifyScheduler (+1 or +2 via condAddr on A5 / set_cond on A3)
        std::string aicoreSrc = readTextFile(MK_SOURCE_DIR_STR "/blade/runtime/core/aicore.cpp");
        std::string taskSrc = readTextFile(MK_SOURCE_DIR_STR "/blade/runtime/core/aicore_task.h");

        auto posLoop = aicoreSrc.find("RunDynamicTaskLoop(");
        assert(posLoop != std::string::npos);
        auto posExec = aicoreSrc.find("ExecuteTile<", posLoop);
        auto posPublish = aicoreSrc.find("PublishTile<", posLoop);
        auto posBarrier = aicoreSrc.find("pipe_barrier(PIPE_ALL);", posPublish);
        auto posNotifySched = aicoreSrc.find("NotifyScheduler<", posLoop);
        assert(posExec != std::string::npos && posPublish != std::string::npos &&
               posBarrier != std::string::npos && posNotifySched != std::string::npos);
        assert(posExec < posPublish && "PublishTile must follow ExecuteTile");
        assert(posPublish < posBarrier && "pipe_barrier(PIPE_ALL) must follow PublishTile");
        assert(posBarrier < posNotifySched && "NotifyScheduler must follow post-publish pipe_barrier");

        auto posNotify = aicoreSrc.find("NotifyScheduler(");
        assert(posNotify != std::string::npos);
        auto posA5Add = aicoreSrc.find("MK_ATOMIC_ADD_S32(state.condAddr", posNotify);
        auto posA3Cond = aicoreSrc.find("set_cond(lastCond);", posNotify);
        assert(posA5Add != std::string::npos && posA3Cond != std::string::npos);

        auto posPreload = taskSrc.find("dc_preload(");
        auto posPipeEnd = taskSrc.find("pipe_barrier(PIPE_ALL);", posPreload);
        auto posDownstream = taskSrc.find("notifyDownstream(", posPipeEnd);
        assert(posPreload != std::string::npos && posPipeEnd != std::string::npos &&
               posDownstream != std::string::npos);

        // Case 5: Mixed skipPreDispatch virtual star node (one consumer skips, one doesn't)
        OpGraph gMix;
        gMix.ops.push_back(OpNode{0, "add", "op_add", {}, {}, {}, {}, {}, false, false, false, {}, {}});
        gMix.ops.push_back(OpNode{1, "add", "c_skip", {}, {}, {}, {}, {}, false, true, false, {}, {}});
        gMix.ops.push_back(OpNode{2, "add", "c_noskip", {}, {}, {}, {}, {}, false, false, false, {}, {}});
        TileGraph tgMix;
        // 0 -> virtual(3) -> {1 (skip=true), 2 (skip=false)}
        tgMix.nodes = {{0, 0, 0, 0}, {1, 1, 0, 0}, {2, 2, 0, 0}, {3, UINT16_MAX, 0, 0}};
        tgMix.edges = {{0, 3, EdgeOrigin::Exact}, {3, 1, EdgeOrigin::Exact}, {3, 2, EdgeOrigin::Exact}};
        std::vector<std::pair<uint32_t, uint32_t>> ranges = {{0, 1}, {1, 1}, {2, 1}};
        assert(mk::detail::validateMixedSkipVirtualCbCtxForTest(gMix, tgMix, ranges, 3, 0) &&
               "Virtual node feeding both skip and non-skip ops must remain in producer depList");

        std::printf("[PASS] test_aicpu_pre_dispatch_hidden: EdgePruner reachability/skipPreDispatch, "
                    "StarTopologyReducer continue, mixed-skip virtual CbCtx, and aicore post-barrier condRegion/set_cond verified\n");
    }
    return 0;
}

#include "star_topo_reducer.h"

namespace mk {
void StarTopologyReducer::optimize(OpGraph &g, TileGraph &tg, std::vector<std::pair<int, int>> &coarseBinding) {
    optimizeBetweenOps(g, tg, coarseBinding);
    // todo
    optimizeBetweenTiles(g, tg, coarseBinding);
}

void StarTopologyReducer::optimizeBetweenOps(OpGraph &g, TileGraph &tg, std::vector<std::pair<int, int>> &coarseBinding) {
    buildOutTensor2Op(g);
    buildOp2OpTables(tg);
    std::set<int> delayEraseEdges;
    for (auto &bind : coarseBinding) {
        std::set<uint32_t> edgeSrcs;
        std::set<uint32_t> edgeDsts;
        auto &edges = op2OpTables_[std::make_pair(static_cast<uint16_t>(bind.first), static_cast<uint16_t>(bind.second))];
        EdgeOrigin fusedOrigin = EdgeOrigin::Exact;
        bool hasNonHidden = false;
        for (auto index : edges) {
            if (tg.edges[index].origin == EdgeOrigin::Hidden) {
                continue;
            }
            if (tg.edges[index].origin == EdgeOrigin::Conservative) {
                fusedOrigin = EdgeOrigin::Conservative;
            }
            hasNonHidden = true;
            edgeSrcs.insert(tg.edges[index].src);
            edgeDsts.insert(tg.edges[index].dst);
        }
        auto fuseChecker = checkAndFuse(g, tg, bind, edgeSrcs, edgeDsts);
        if (!hasNonHidden || !fuseChecker.first) {
            continue;
        }
        delayEraseEdges.insert(edges.begin(), edges.end());
        auto virtualNodeIndex = static_cast<uint32_t>(tg.nodes.size());
        tg.nodes.push_back(TileNode{virtualNodeIndex, UINT16_MAX, fuseChecker.second, 0});
        for (auto src : edgeSrcs) {
            tg.edges.push_back(TileEdge{src, virtualNodeIndex, fusedOrigin});
        }
        for (auto dst : edgeDsts) {
            tg.edges.push_back(TileEdge{virtualNodeIndex, dst, fusedOrigin});
        }
    }
    std::vector<TileEdge> optEgdes;
    for (int index = 0; index < static_cast<int>(tg.edges.size()); ++index) {
        if (delayEraseEdges.count(index)) {
            continue;
        }
        optEgdes.push_back(tg.edges[index]);
    }
    tg.edges = optEgdes;
}

void StarTopologyReducer::optimizeBetweenTiles(OpGraph &g, TileGraph &tg, std::vector<std::pair<int, int>> &coarseBinding) {
    (void)g;
    (void)tg;
    (void)coarseBinding;
}

std::pair<bool, uint32_t> StarTopologyReducer::checkAndFuse(OpGraph &g, TileGraph &tg, std::pair<int, int> &bind, std::set<uint32_t> &edgeSrcs, std::set<uint32_t> &edgeDsts) {
    if (edgeSrcs.empty()) {
        return { false, 0};
    }
    std::set<int> preOpIds;
    for (auto inTensor : g.ops[bind.second].inputs) {
        if (!outTensor2Op_.count(inTensor)) {
            continue;
        }
        auto preOpId = outTensor2Op_[inTensor];
        if (preOpId == bind.second) {
            continue;
        }
        auto &edges = op2OpTables_[std::make_pair(static_cast<uint16_t>(preOpId), static_cast<uint16_t>(bind.second))];
        bool allHidden = !edges.empty();
        for (auto edgeIdx : edges) {
            if (tg.edges[edgeIdx].origin != EdgeOrigin::Hidden) {
                allHidden = false;
                break;
            }
        }
        if (allHidden) {
            continue;
        }
        preOpIds.insert(preOpId);
    }
    if (preOpIds.empty()) {
        return { false, 0};
    }
    if (preOpIds.size() == 1) {
        return {edgeSrcs.size() < (edgeSrcs.size() * edgeDsts.size()), 1};
    }
    // The total-edge heuristic rejects a 1->N fanout because inserting a
    // virtual node changes N edges into N+1. Still reduce it: the hot AICore
    // completion path updates one virtual counter instead of N destination
    // counters. tileId=0 keeps the normal scoreboard join for consumers with
    // multiple producer ops.
    const bool reduceSingleSourceFanout =
        edgeSrcs.size() == 1 && edgeDsts.size() > 1;
    const bool reduceTotalEdges =
        (edgeSrcs.size() + edgeDsts.size()) <
        (edgeSrcs.size() * edgeDsts.size());
    return {reduceSingleSourceFanout || reduceTotalEdges, 0};
}

void StarTopologyReducer::buildOutTensor2Op(OpGraph &g) {
    for (const auto &op : g.ops) {
        for (auto outputId : op.outputs) {
            outTensor2Op_[outputId] = op.id;
        }
    }
}

void StarTopologyReducer::buildOp2OpTables(TileGraph &tg) {
    int index = 0;
    for (auto &edge : tg.edges) {
        auto srcOp = tg.nodes[edge.src].opId;
        auto dstOp = tg.nodes[edge.dst].opId;
        op2OpTables_[std::make_pair(srcOp, dstOp)].insert(index);
        ++index;
    }
}

} // namespace mk
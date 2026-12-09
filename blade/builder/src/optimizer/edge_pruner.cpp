#include "edge_pruner.h"
#include <queue>
#include <set>
#include <map>

namespace mk {

// extern struct OpEdge;
extern std::vector<OpEdge> buildOpEdges(OpGraph &g, std::map<int, std::set<int>> hideOps);

void EdgePruner::optimize(OpGraph &g, TileGraph &tg, std::vector<std::pair<int, int>> &coarseBinding) {
    buildOutTensor2Op(g);
    buildOpLifeTables(g, coarseBinding);
    buildOp2OpTables(tg);

    auto isSkipOp = [&](uint16_t opId) -> bool {
        return opId < g.ops.size() && g.ops[opId].skipPreDispatch;
    };

    // Build tile-level adjacency for reachability proofs, excluding already-Hidden
    // edges and any edges incident to skipPreDispatch ops.
    const uint32_t nodeCount = static_cast<uint32_t>(tg.nodes.size());
    std::vector<std::vector<std::pair<uint32_t, int>>> adj(nodeCount);
    for (int edgeIdx = 0; edgeIdx < static_cast<int>(tg.edges.size()); ++edgeIdx) {
        const auto &e = tg.edges[edgeIdx];
        if (e.origin == EdgeOrigin::Hidden || e.src >= nodeCount || e.dst >= nodeCount) {
            continue;
        }
        if (isSkipOp(tg.nodes[e.src].opId) || isSkipOp(tg.nodes[e.dst].opId)) {
            continue;
        }
        adj[e.src].push_back({e.dst, edgeIdx});
    }

    auto isReachableWithout = [&](uint32_t src, uint32_t dst, int excludedEdgeIdx) -> bool {
        if (src >= nodeCount || dst >= nodeCount || src == dst) {
            return src == dst;
        }
        std::vector<uint8_t> visited(nodeCount, 0);
        std::queue<uint32_t> q;
        visited[src] = 1;
        q.push(src);
        while (!q.empty()) {
            const uint32_t cur = q.front();
            q.pop();
            for (const auto &[nxt, edgeIdx] : adj[cur]) {
                if (edgeIdx == excludedEdgeIdx || tg.edges[edgeIdx].origin == EdgeOrigin::Hidden) {
                    continue;
                }
                if (nxt == dst) {
                    return true;
                }
                if (!visited[nxt]) {
                    visited[nxt] = 1;
                    q.push(nxt);
                }
            }
        }
        return false;
    };

    std::map<int, std::set<int>> hideOpsEdges;
    for (const auto &op : g.ops) {
        if (op.skipPreDispatch) {
            continue;
        }
        std::set<int> preOpIds;
        for (auto inTensor : op.inputs) {
            if (!outTensor2Op_.count(inTensor)) {
                continue;
            }
            const int preOpId = outTensor2Op_[inTensor];
            if (preOpId == op.id) {
                continue;
            }
            preOpIds.insert(preOpId);
        }
        for (auto preOpId1 : preOpIds) {
            if (g.ops[preOpId1].skipPreDispatch) {
                continue;
            }
            for (auto preOpId2 : preOpIds) {
                if (preOpId1 == preOpId2 || g.ops[preOpId2].skipPreDispatch) {
                    continue;
                }
                if (opLifeTables_[preOpId1].count(preOpId2)) {
                    const auto &candEdges = op2OpTables_[std::make_pair(
                        static_cast<uint16_t>(preOpId2), static_cast<uint16_t>(op.id))];
                    if (candEdges.empty()) {
                        continue;
                    }
                    bool allHidden = true;
                    for (auto edgeIndex : candEdges) {
                        if (tg.edges[edgeIndex].origin == EdgeOrigin::Hidden) {
                            continue;
                        }
                        const auto &edge = tg.edges[edgeIndex];
                        if (isReachableWithout(edge.src, edge.dst, edgeIndex)) {
                            tg.edges[edgeIndex].origin = EdgeOrigin::Hidden;
                        } else {
                            allHidden = false;
                        }
                    }
                    if (allHidden) {
                        hideOpsEdges[op.id].insert(preOpId2);
                    }
                }
            }
        }
    }

    (void)buildOpEdges(g, hideOpsEdges);
}

void EdgePruner::buildOutTensor2Op(OpGraph &g) {
    for (const auto &op : g.ops) {
        for (auto outputId : op.outputs) {
            outTensor2Op_[outputId] = op.id;
        }
    }
}

void EdgePruner::buildOpLifeTables(OpGraph &g, std::vector<std::pair<int, int>> &coarseBinding) {
    for (auto &bind : coarseBinding) {
        std::queue<int> preOpIds;
        preOpIds.push(bind.first);
        while (!preOpIds.empty()) {
            auto preOpId = preOpIds.front();
            preOpIds.pop();
            if (opLifeTables_[bind.second].count(preOpId)) {
                continue;
            }
            opLifeTables_[bind.second].insert(preOpId);
            for (auto inTensor : g.ops[preOpId].inputs) {
                if (!outTensor2Op_.count(inTensor)) {
                    continue;
                }
                const int nextOpId = outTensor2Op_[inTensor];
                if (nextOpId == preOpId) {
                    continue;
                }
                preOpIds.push(nextOpId);
            }
        }
    }
    for (int id = 0; id < static_cast<int>(g.ops.size()); ++id) {
        if (!opLifeTables_.count(id)) {
            continue;
        }
        std::queue<int> preOpIds;
        preOpIds.push(id);
        std::set<int> hasVisited;
        while (!preOpIds.empty()) {
            auto preOpId = preOpIds.front();
            preOpIds.pop();
            if (hasVisited.count(preOpId)) {
                continue;
            }
            hasVisited.insert(preOpId);
            if (opLifeTables_.count(preOpId)) {
                opLifeTables_[id].insert(opLifeTables_[preOpId].begin(), opLifeTables_[preOpId].end());
            } else {
                for (auto inTensor : g.ops[preOpId].inputs) {
                    if (!outTensor2Op_.count(inTensor)) {
                        continue;
                    }
                    const int nextOpId = outTensor2Op_[inTensor];
                    if (nextOpId == preOpId) {
                        continue;
                    }
                    preOpIds.push(nextOpId);
                }
            }
        }
    }
}

void EdgePruner::buildOp2OpTables(TileGraph &tg) {
    int index = 0;
    for (auto &edge : tg.edges) {
        auto srcOp = tg.nodes[edge.src].opId;
        auto dstOp = tg.nodes[edge.dst].opId;
        op2OpTables_[std::make_pair(srcOp, dstOp)].insert(index);
        ++index;
    }
}
} // namespace mk

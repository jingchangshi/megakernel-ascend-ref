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
    std::map<int, std::set<int>> hideOpsEdges;
    for (const auto &op : g.ops) {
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
            for (auto preOpId2 : preOpIds) {
                if (preOpId1 == preOpId2) {
                    continue;
                }
                if (opLifeTables_[preOpId1].count(preOpId2)) {
                    for (auto edgeIndex : op2OpTables_[std::make_pair(static_cast<uint16_t>(preOpId2), static_cast<uint16_t>(op.id))]) {
                        tg.edges[edgeIndex].origin = EdgeOrigin::Hidden;
                  
                    }
                    hideOpsEdges[op.id].insert(preOpId2);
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

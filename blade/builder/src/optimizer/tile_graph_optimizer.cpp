#include "optimizer/tile_graph_optimizer.h"
#include <map>
#include <queue>
#include <set>

namespace mk {
class EdgePruner {
public:
    EdgePruner() = default;
    ~EdgePruner() = default;
    void optimize(OpGraph &g, TileGraph &tg, std::vector<std::pair<int, int>> &coarseBinding) {
        buildOutTensor2Op(g);
        buildOpLifeTables(g, coarseBinding);
        buildOp2OpTables(tg);
        for (const auto &op : g.ops) {
            std::set<int> preOpIds;
            for (auto inTensor : op.inputs) {
                if (!outTensor2Op_.count(inTensor)) {
                    continue;
                }
                preOpIds.insert(outTensor2Op_[inTensor]);
            }
            for (auto preOpId : preOpIds) {
                for (auto finishedId : opLifeTables_[op.id]) {
                    if (!opLifeTables_[finishedId].count(preOpId)) {
                        continue;
                    }
                    for (auto edgeIndex : op2OpTables_[std::make_pair(static_cast<uint16_t>(preOpId), static_cast<uint16_t>(op.id))]) {
                        tg.edges[edgeIndex].origin = EdgeOrigin::Hidden;
                    }
                }
            }
        }
    }

private:
    void buildOutTensor2Op(OpGraph &g) {
        for (const auto &op : g.ops) {
            for (auto outputId : op.outputs) {
                outTensor2Op_[outputId] = op.id;
            }
        }
    }

    void buildOpLifeTables(OpGraph &g, std::vector<std::pair<int, int>> &coarseBinding) {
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
                    preOpIds.push(outTensor2Op_[inTensor]);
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
                        preOpIds.push(outTensor2Op_[inTensor]);
                    }
                }
            }
        }
    }

    void buildOp2OpTables(TileGraph &tg) {
        int index = 0;
        for (auto &edge : tg.edges) {
            auto srcOp = tg.nodes[edge.src].opId;
            auto dstOp = tg.nodes[edge.dst].opId;
            op2OpTables_[std::make_pair(srcOp, dstOp)].insert(index);
            ++index;
        }
    }

    std::map<int, int> outTensor2Op_;
    std::map<int, std::set<int>> opLifeTables_;
    std::map<std::pair<uint16_t, uint16_t>, std::set<int>> op2OpTables_;
};

class StarTopologyReducer {
public:
    StarTopologyReducer() = default;
    ~StarTopologyReducer() = default;
    void optimize(OpGraph &g, TileGraph &tg, std::vector<std::pair<int, int>> &coarseBinding) {
        optimizeBetweenOps(g, tg, coarseBinding);
        // todo
        optimizeBetweenTiles(g, tg, coarseBinding);
    }

private:
    void optimizeBetweenOps(OpGraph &g, TileGraph &tg, std::vector<std::pair<int, int>> &coarseBinding) {
        buildOutTensor2Op(g);
        buildOp2OpTables(tg);
        std::set<int> delayEraseEdges;
        for (auto &bind : coarseBinding) {
            std::set<uint32_t> edgeSrcs;
            std::set<uint32_t> edgeDsts;
            auto &edges = op2OpTables_[std::make_pair(static_cast<uint16_t>(bind.first), static_cast<uint16_t>(bind.second))];
            for (auto index : edges) {
                if (tg.edges[index].origin == EdgeOrigin::Hidden) {
                    break;
                }
                edgeSrcs.insert(tg.edges[index].src);
                edgeDsts.insert(tg.edges[index].dst);
            }
            auto fuseChecker = checkAndFuse(g, tg, bind, edgeSrcs, edgeDsts);
            if (!fuseChecker.first) {
                continue;
            }
            delayEraseEdges.insert(edges.begin(), edges.end());
            auto virtualNodeIndex = static_cast<uint32_t>(tg.nodes.size());
            tg.nodes.push_back(TileNode{virtualNodeIndex, UINT16_MAX, fuseChecker.second, 0});
            auto origin = tg.edges[*edges.begin()].origin;
            for (auto src : edgeSrcs) {
                tg.edges.push_back(TileEdge{src, virtualNodeIndex, origin});
            }
            for (auto dst : edgeDsts) {
                tg.edges.push_back(TileEdge{virtualNodeIndex, dst, origin});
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

    void optimizeBetweenTiles(OpGraph &g, TileGraph &tg, std::vector<std::pair<int, int>> &coarseBinding) {
        (void)g;
        (void)tg;
        (void)coarseBinding;
    }

    std::pair<bool, uint32_t> checkAndFuse(OpGraph &g, TileGraph &tg, std::pair<int, int> &bind, std::set<uint32_t> &edgeSrcs, std::set<uint32_t> &edgeDsts) {
        if (edgeSrcs.empty()) {
            return { false, 0};
        }
        std::set<int> preOpIds;
        for (auto inTensor : g.ops[bind.second].inputs) {
            if (!outTensor2Op_.count(inTensor)) {
                continue;
            }
            auto preOpId = outTensor2Op_[inTensor];
            auto &edges = op2OpTables_[std::make_pair(static_cast<uint16_t>(preOpId), static_cast<uint16_t>(bind.second))];
            if (!edges.empty() && tg.edges[*edges.begin()].origin == EdgeOrigin::Hidden) {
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
        return { (edgeSrcs.size() + edgeDsts.size()) < (edgeSrcs.size() * edgeDsts.size()), 0};
    }

    void buildOutTensor2Op(OpGraph &g) {
        for (const auto &op : g.ops) {
            for (auto outputId : op.outputs) {
                outTensor2Op_[outputId] = op.id;
            }
        }
    }

    void buildOp2OpTables(TileGraph &tg) {
        int index = 0;
        for (auto &edge : tg.edges) {
            auto srcOp = tg.nodes[edge.src].opId;
            auto dstOp = tg.nodes[edge.dst].opId;
            op2OpTables_[std::make_pair(srcOp, dstOp)].insert(index);
            ++index;
        }
    }

    std::map<int, int> outTensor2Op_;
    std::map<std::pair<uint16_t, uint16_t>, std::set<int>> op2OpTables_;
};

void optimizeTileGraph(OpGraph &g, TileGraph &tg, std::vector<std::pair<int, int>> &coarseBinding, const TileGraphOptimizeOptions &opts) {
    EdgePruner edgePruner;
    edgePruner.optimize(g, tg, coarseBinding);
    StarTopologyReducer starTopologyReducer;
    starTopologyReducer.optimize(g, tg, coarseBinding);
    (void)opts;
}

} // namespace mk

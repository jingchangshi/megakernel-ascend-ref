#pragma once

#include <map>
#include <set>
#include <vector>
#include "tiling/tile_graph.h"
#include "graph/graph.h"

namespace mk {
class EdgePruner {
public:
    EdgePruner() = default;
    ~EdgePruner() = default;
    void optimize(OpGraph &g, TileGraph &tg, std::vector<std::pair<int, int>> &coarseBinding);

private:
    void buildOutTensor2Op(OpGraph &g);
    void buildOpLifeTables(OpGraph &g, std::vector<std::pair<int, int>> &coarseBinding);
    void buildOp2OpTables(TileGraph &tg);

    std::map<int, int> outTensor2Op_;
    std::map<int, std::set<int>> opLifeTables_;
    std::map<std::pair<uint16_t, uint16_t>, std::set<int>> op2OpTables_;
};
} // namespace mk

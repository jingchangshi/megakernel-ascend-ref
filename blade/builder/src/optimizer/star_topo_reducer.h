#pragma once

#include <map>
#include <set>
#include <vector>
#include "tiling/tile_graph.h"
#include "graph/graph.h"

namespace mk {
class StarTopologyReducer {
public:
    StarTopologyReducer() = default;
    ~StarTopologyReducer() = default;
    void optimize(OpGraph &g, TileGraph &tg, std::vector<std::pair<int, int>> &coarseBinding);

private:
    void optimizeBetweenOps(OpGraph &g, TileGraph &tg, std::vector<std::pair<int, int>> &coarseBinding);
    void optimizeBetweenTiles(OpGraph &g, TileGraph &tg, std::vector<std::pair<int, int>> &coarseBinding);
    std::pair<bool, uint32_t> checkAndFuse(OpGraph &g, TileGraph &tg, std::pair<int, int> &bind, std::set<uint32_t> &edgeSrcs, std::set<uint32_t> &edgeDsts);
    void buildOutTensor2Op(OpGraph &g);
    void buildOp2OpTables(TileGraph &tg);

    std::map<int, int> outTensor2Op_;
    std::map<std::pair<uint16_t, uint16_t>, std::set<int>> op2OpTables_;
};

} // namespace mk

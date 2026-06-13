#include "optimizer/tile_graph_optimizer.h"
#include "edge_pruner.h"
#include "star_topo_reducer.h"

namespace mk {

void optimizeTileGraph(OpGraph &g, TileGraph &tg, std::vector<std::pair<int, int>> &coarseBinding, const TileGraphOptimizeOptions &opts) {
    EdgePruner edgePruner;
    edgePruner.optimize(g, tg, coarseBinding);
    StarTopologyReducer starTopologyReducer;
    starTopologyReducer.optimize(g, tg, coarseBinding);
    (void)opts;
}

} // namespace mk

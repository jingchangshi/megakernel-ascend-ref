#pragma once

#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "atrt/graph/graph.h"
#include "atrt/tiling/tile_graph.h"
#include "atrt/tiling/tile_meta.h"
#include "atrt/tiling/tile_partition.h"

namespace mk {

struct TilingResult {
    TileGraph tile_graph;
    std::vector<TileMetaTable> tile_meta_by_op;                // indexed by op id
    std::vector<TilePartitionPlan> tile_partition_by_op;       // indexed by op id
    std::vector<std::pair<uint32_t, uint32_t>> op_tile_ranges; // start,count per op
};

using TilerFn = std::function<TilePartitionPlan(const TilePartitionContext &)>;

class TilingRegistry {
public:
    void register_tiler(const std::string &category, const TilerFn &fn);
    bool has_tiler(const std::string &category) const;
    const TilerFn *find(const std::string &category) const;

private:
    std::unordered_map<std::string, TilerFn> map_key_;
};

TilingRegistry &default_tiling_registry();

// default tilers
TilePartitionPlan tiler_linalg(const TilePartitionContext &ctx);
TilePartitionPlan tiler_map(const TilePartitionContext &ctx);
TilePartitionPlan tiler_reduce(const TilePartitionContext &ctx);
TilePartitionPlan tiler_contract(const TilePartitionContext &ctx);
TilePartitionPlan tiler_fallback(const TilePartitionContext &ctx);

} // namespace mk

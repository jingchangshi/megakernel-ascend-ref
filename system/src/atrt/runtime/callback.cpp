#include "atrt/runtime/callback.h"

#include <vector>

namespace mk {
namespace detail {

void reset_scoreboard(CbCtxBase &base) {
    if (!base.scoreboard || !base.indegree) {
        return;
    }
    for (uint32_t i = 0; i < base.tiles_all; ++i) {
        base.scoreboard[i] = static_cast<int32_t>(base.indegree[i]);
    }
}

void collect_initial_ready(const CbCtxBase &base, std::vector<uint32_t> &out_globals) {
    out_globals.clear();
    if (base.ready_tiles && base.ready_tiles_size > 0) {
        for (uint32_t i = 0; i < base.ready_tiles_size; ++i) {
            const int32_t tile = base.ready_tiles[i];
            if (tile >= 0) {
                out_globals.push_back(static_cast<uint32_t>(tile));
            }
        }
        return;
    }
    if (!base.indegree) {
        return;
    }
    for (uint32_t i = 0; i < base.tiles_all; ++i) {
        if (base.indegree[i] == 0) {
            out_globals.push_back(i);
        }
    }
}

void dispatch_launch_tiles(const std::vector<TileRef> &launch_tiles) {
    // Launch is owned by the external runtime. The callback runtime only defines
    // the boundary where filtered/reordered tiles would be handed off.
    (void)launch_tiles;
}

static void satisfy_outgoing(CbCtxBase &base, int tile_global, std::vector<uint32_t> &ready_out_globals) {
    if (!base.row_ptr || !base.col_indices || !base.scoreboard) {
        return;
    }
    const uint32_t tile_index = static_cast<uint32_t>(tile_global);
    if (tile_index + 1 > base.tiles_all) {
        return;
    }
    const uint32_t row_start = base.row_ptr[tile_index];
    const uint32_t row_end = base.row_ptr[tile_index + 1];
    for (uint32_t i = row_start; i < row_end; ++i) {
        const int to = static_cast<int>(base.col_indices[i]);
        if (to < 0 || static_cast<uint32_t>(to) >= base.tiles_all) {
            continue;
        }
        const int32_t v = --base.scoreboard[to];
        if (v == 0) {
            ready_out_globals.push_back(static_cast<uint32_t>(to));
        }
    }
}

int finalize_tile(CbCtxBase &base, std::vector<uint32_t> &op_finished_tiles,
    int tile_global, std::vector<uint32_t> &ready_out_globals) {
    if (tile_global < 0 || static_cast<uint32_t>(tile_global) >= base.tiles_all) {
        return -1;
    }

    satisfy_outgoing(base, tile_global, ready_out_globals);

    const int op_id = base.opIdOfTile(tile_global);
    if (op_id >= 0 && static_cast<uint32_t>(op_id) < base.op_num) {
        const size_t op_index = static_cast<size_t>(op_id);
        const uint32_t newv = ++op_finished_tiles[op_index];
        const uint32_t total = base.op_ranges[op_index].total_tiles;
        if (newv == total) {
            return op_id;
        }
    }
    return -1;
}

} // namespace detail

} // namespace mk

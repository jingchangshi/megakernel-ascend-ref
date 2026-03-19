#include "atrt/runtime/callback.h"
#include "skip_inactive.h"

#include <vector>

namespace {

struct SkipInactivePolicy {
    static void op_prepare(uint32_t op_id, mk::callbacks::SkipInactiveCtx &ctx) {
        if (op_id >= ctx.op_num) {
            return;
        }

        if (ctx.skip_entire_op) {
            ctx.skip_entire_op[op_id] = 0;
        }

        if (!ctx.skip_entire_op || !ctx.inactive_tiles || !ctx.opTypeIs(op_id, "custom.op")) {
            return;
        }

        const auto &range = ctx.op_ranges[op_id];
        uint8_t all_inactive = range.total_tiles > 0 ? 1 : 0;
        for (uint32_t tile_local = 0; tile_local < range.total_tiles; ++tile_local) {
            const uint32_t tile_global = range.base_index + tile_local;
            if (!ctx.inactive_tiles[tile_global]) {
                all_inactive = 0;
                break;
            }
        }
        ctx.skip_entire_op[op_id] = all_inactive;
    }

    static void tile_ready(mk::callbacks::SkipInactiveCtx &ctx,
        const std::vector<mk::TileRef> &ready_tiles,
        std::vector<mk::TileRef> &launch_tiles, std::vector<mk::TileRef> &complete_tiles) {
        for (const auto &tile : ready_tiles) {
            if (tile.op_id >= ctx.op_num) {
                continue;
            }
            if (ctx.skip_entire_op && ctx.skip_entire_op[tile.op_id]) {
                complete_tiles.push_back(tile);
                continue;
            }
            const uint32_t tile_global = ctx.op_ranges[tile.op_id].base_index + tile.tile_local;
            if (ctx.inactive_tiles && ctx.opTypeIs(tile.op_id, "custom.op") &&
                ctx.inactive_tiles[tile_global]) {
                complete_tiles.push_back(tile);
            } else {
                launch_tiles.push_back(tile);
            }
        }
    }
};

} // namespace

MK_DEFINE_CALLBACK_ENTRY(SkipInactivePolicy, mk::callbacks::SkipInactiveCtx);

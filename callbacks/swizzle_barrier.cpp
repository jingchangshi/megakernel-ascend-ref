#include "atrt/runtime/callback.h"
#include "swizzle_barrier.h"

#include <vector>

namespace {

struct SwizzleBarrierPolicy {
    static void op_prepare(uint32_t op_id, mk::callbacks::SwizzleBarrierCtx &ctx) {
        if (op_id >= ctx.op_num || !ctx.opTypeIs(op_id, "matmul") || !ctx.ready_bitmap ||
            !ctx.ready_count_by_op || !ctx.emitted_by_op) {
            return;
        }

        const mk::OpRange &range = ctx.op_ranges[op_id];
        for (uint32_t i = 0; i < range.total_tiles; ++i) {
            ctx.ready_bitmap[range.base_index + i] = 0;
        }
        ctx.ready_count_by_op[op_id] = 0;
        ctx.emitted_by_op[op_id] = 0;
    }

    static void tile_ready(mk::callbacks::SwizzleBarrierCtx &ctx,
        const std::vector<mk::TileRef> &ready_tiles,
        std::vector<mk::TileRef> &launch_tiles, std::vector<mk::TileRef> &complete_tiles) {
        (void)complete_tiles;
        std::vector<uint32_t> emit_ops;

        for (const auto &tile : ready_tiles) {
            if (tile.op_id >= ctx.op_num) {
                continue;
            }
            const mk::OpRange &range = ctx.op_ranges[tile.op_id];
            const bool barrier_enabled = ctx.opTypeIs(tile.op_id, "matmul");
            if (!barrier_enabled || !ctx.ready_bitmap || !ctx.ready_count_by_op ||
                !ctx.emitted_by_op || !ctx.swizzle_order) {
                launch_tiles.push_back(tile);
                continue;
            }

            const uint32_t tile_global = range.base_index + tile.tile_local;
            if (!ctx.ready_bitmap[tile_global]) {
                ctx.ready_bitmap[tile_global] = 1;
                ++ctx.ready_count_by_op[tile.op_id];
            }
            if (ctx.ready_count_by_op[tile.op_id] == range.total_tiles && !ctx.emitted_by_op[tile.op_id]) {
                emit_ops.push_back(tile.op_id);
            }
        }

        for (uint32_t op_id : emit_ops) {
            if (ctx.emitted_by_op[op_id]) {
                continue;
            }
            ctx.emitted_by_op[op_id] = 1;
            const mk::OpRange &range = ctx.op_ranges[op_id];
            for (uint32_t i = 0; i < range.total_tiles; ++i) {
                launch_tiles.push_back(mk::TileRef{op_id, ctx.swizzle_order[range.base_index + i]});
            }
        }
    }
};

} // namespace

MK_DEFINE_CALLBACK_ENTRY(SwizzleBarrierPolicy, mk::callbacks::SwizzleBarrierCtx);

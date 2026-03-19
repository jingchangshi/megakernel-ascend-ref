#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "atrt/runtime/cb_ctx.h"
#include "core/logger.h"

extern "C" {
__attribute__((weak)) int lazyTileLaunch(int opCode, int tileId, int tileCnt, void* data){
    return 0;
}
}

namespace mk {

using CbFunc = int (*)(void *ctx, int op_code, const std::vector<int> &tile_ids, int tile_cnt);

struct TileRef {
    uint32_t op_id{0};
    uint32_t tile_local{0};
};

static_assert(std::is_trivially_copyable_v<TileRef>, "TileRef must be trivially copyable");

namespace detail {

// void dispatch_launch_tiles(const std::vector<TileRef> &launch_tiles);

template <class Policy, class Ctx, class = void>
struct has_op_prepare : std::false_type {};

template <class Policy, class Ctx>
struct has_op_prepare<Policy, Ctx,
    std::void_t<decltype(Policy::op_prepare(std::declval<uint32_t>(), std::declval<Ctx &>()))>>
    : std::true_type {};

template <class Policy, class Ctx, class = void>
struct has_tile_ready : std::false_type {};

template <class Policy, class Ctx>
struct has_tile_ready<Policy, Ctx,
    std::void_t<decltype(Policy::tile_ready(std::declval<Ctx &>(),
        std::declval<const std::vector<TileRef> &>(), std::declval<std::vector<TileRef> &>(),
        std::declval<std::vector<TileRef> &>()))>> : std::true_type {};

template <class Policy, class Ctx, class = void>
struct has_op_complete : std::false_type {};

template <class Policy, class Ctx>
struct has_op_complete<Policy, Ctx,
    std::void_t<decltype(Policy::op_complete(std::declval<uint32_t>(), std::declval<Ctx &>()))>>
    : std::true_type {};

template <class Ctx>
struct Runtime {
    Ctx ctx{};
    std::vector<uint8_t> op_prepared;
    std::vector<uint32_t> op_finished_tiles;
    std::vector<uint32_t> ready_globals;
    std::vector<TileRef> ready_tiles;
    std::vector<TileRef> launch_tiles;
    std::vector<TileRef> complete_tiles;
    const void *active_raw_ctx{nullptr};
};

template <class Ctx>
inline bool deserialize_policy_ctx(Ctx &dst, const void *raw_ctx) {
    static_assert(std::is_base_of_v<CbCtxBase, Ctx>, "Ctx must derive from CbCtxBase");
    static_assert(std::is_trivially_copyable_v<Ctx>, "Ctx must be trivially copyable");
    return dst.deserialize(raw_ctx);
}

template <class Ctx>
inline bool deserialize_runtime(Runtime<Ctx> &runtime, const void *raw_ctx) {
    if (!deserialize_policy_ctx(runtime.ctx, raw_ctx)) {
        return false;
    }
    runtime.op_prepared.assign(static_cast<size_t>(runtime.ctx.op_num), 0);
    runtime.op_finished_tiles.assign(static_cast<size_t>(runtime.ctx.op_num), 0);
    runtime.ready_globals.clear();
    runtime.ready_tiles.clear();
    runtime.launch_tiles.clear();
    runtime.complete_tiles.clear();
    runtime.active_raw_ctx = raw_ctx;
    return true;
}

template <class Ctx>
inline bool prepare_runtime(Runtime<Ctx> &runtime, const void *raw_ctx, int op_code) {
    if (op_code == -1) {
        return deserialize_runtime(runtime, raw_ctx);
    }
    return runtime.active_raw_ctx == raw_ctx;
}

template <class Ctx>
inline void collect_initial_ready(const Ctx &ctx, std::vector<uint32_t> &out_globals) {
    out_globals.clear();
    if (ctx.ready_tiles && ctx.ready_tiles_size > 0) {
        for (uint32_t i = 0; i < ctx.ready_tiles_size; ++i) {
            const int32_t tile = ctx.ready_tiles[i];
            if (tile >= 0) {
                out_globals.push_back(static_cast<uint32_t>(tile));
            }
        }
        return;
    }
    if (!ctx.indegree) {
        return;
    }
    for (uint32_t i = 0; i < ctx.tiles_all; ++i) {
        if (ctx.indegree[i] == 0) {
            out_globals.push_back(i);
        }
    }
}

template <class Ctx>
inline bool to_global_tile(const Ctx &ctx, const TileRef &tile, uint32_t &tile_global) {
    if (!ctx.op_ranges || tile.op_id >= ctx.op_num) {
        return false;
    }
    const auto &range = ctx.op_ranges[tile.op_id];
    if (tile.tile_local >= range.total_tiles) {
        return false;
    }
    tile_global = range.base_index + tile.tile_local;
    return tile_global < ctx.tiles_all;
}

template <class Ctx>
inline bool to_tile_ref(const Ctx &ctx, uint32_t tile_global, TileRef &tile) {
    if (tile_global >= ctx.tiles_all) {
        return false;
    }
    const int op_id = ctx.opIdOfTile(static_cast<int>(tile_global));
    if (op_id < 0 || static_cast<uint32_t>(op_id) >= ctx.op_num) {
        return false;
    }
    const int tile_local = ctx.tileLocal(op_id, static_cast<int>(tile_global));
    if (tile_local < 0) {
        return false;
    }
    tile.op_id = static_cast<uint32_t>(op_id);
    tile.tile_local = static_cast<uint32_t>(tile_local);
    return true;
}

template <class Ctx>
inline void collect_ready_tile_refs(const Ctx &ctx,
    const std::vector<uint32_t> &ready_globals, std::vector<TileRef> &out_tiles) {
    out_tiles.clear();
    out_tiles.reserve(ready_globals.size());
    for (uint32_t tile_global : ready_globals) {
        if (tile_global >= ctx.tiles_all) {
            continue;
        }
        TileRef tile{};
        if (to_tile_ref(ctx, tile_global, tile)) {
            out_tiles.push_back(tile);
        }
    }
}

template <class Policy, class Ctx>
inline void maybe_op_prepare(uint32_t op_id, Ctx &ctx) {
    if constexpr (has_op_prepare<Policy, Ctx>::value) {
        Policy::op_prepare(op_id, ctx);
    }
}

template <class Policy, class Ctx>
inline void maybe_tile_ready(Ctx &ctx, const std::vector<TileRef> &ready_tiles,
    std::vector<TileRef> &launch_tiles, std::vector<TileRef> &complete_tiles) {
    if constexpr (has_tile_ready<Policy, Ctx>::value) {
        Policy::tile_ready(ctx, ready_tiles, launch_tiles, complete_tiles);
    } else {
        launch_tiles.insert(launch_tiles.end(), ready_tiles.begin(), ready_tiles.end());
    }
}

template <class Policy, class Ctx>
inline void maybe_op_complete(uint32_t op_id, Ctx &ctx) {
    if constexpr (has_op_complete<Policy, Ctx>::value) {
        Policy::op_complete(op_id, ctx);
    }
}

template <class Ctx>
inline void satisfy_outgoing(Ctx &ctx, int tile_global, std::vector<uint32_t> &ready_out_globals) {
    if (!ctx.row_ptr || !ctx.col_indices || !ctx.scoreboard) {
        return;
    }
    const uint32_t tile_index = static_cast<uint32_t>(tile_global);
    if (tile_index + 1 > ctx.tiles_all) {
        return;
    }
    const uint32_t row_start = ctx.row_ptr[tile_index];
    const uint32_t row_end = ctx.row_ptr[tile_index + 1];
    for (uint32_t i = row_start; i < row_end; ++i) {
        const int to = static_cast<int>(ctx.col_indices[i]);
        if (to < 0 || static_cast<uint32_t>(to) >= ctx.tiles_all) {
            continue;
        }
        const int32_t v = --ctx.scoreboard[to];
        if (v == 0) {
            ready_out_globals.push_back(static_cast<uint32_t>(to));
        }
    }
}

template <class Ctx>
inline int finalize_tile(Ctx &ctx, std::vector<uint32_t> &op_finished_tiles,
    int tile_global, std::vector<uint32_t> &ready_out_globals) {
    if (tile_global < 0 || static_cast<uint32_t>(tile_global) >= ctx.tiles_all) {
        return -1;
    }

    satisfy_outgoing(ctx, tile_global, ready_out_globals);

    const int op_id = ctx.opIdOfTile(tile_global);
    if (op_id >= 0 && static_cast<uint32_t>(op_id) < ctx.op_num) {
        const size_t op_index = static_cast<size_t>(op_id);
        const uint32_t newv = ++op_finished_tiles[op_index];
        const uint32_t total = ctx.op_ranges[op_index].total_tiles;
        if (newv == total) {
            return op_id;
        }
    }
    return -1;
}

template <class Ctx, class OnComplete>
inline void finalize_input_tiles(Ctx &ctx, std::vector<uint32_t> &op_finished_tiles, int op_id,
    const std::vector<int> &tile_ids, std::vector<uint32_t> &ready_globals, OnComplete &&on_complete) {
    if (op_id < 0 || static_cast<uint32_t>(op_id) >= ctx.op_num) {
        return;
    }
    const int base_index = static_cast<int>(ctx.op_ranges[op_id].base_index);
    for (int tile_local : tile_ids) {
        if (tile_local < 0) {
            continue;
        }
        const int completed_op =
            finalize_tile(ctx, op_finished_tiles, base_index + tile_local, ready_globals);
        if (completed_op >= 0) {
            on_complete(static_cast<uint32_t>(completed_op));
        }
    }
}

template <class Ctx, class OnComplete>
inline void apply_complete_tiles(Ctx &ctx, std::vector<uint32_t> &op_finished_tiles,
    const std::vector<TileRef> &complete_tiles, std::vector<uint32_t> &ready_globals,
    OnComplete &&on_complete) {
    for (const TileRef &tile : complete_tiles) {
        uint32_t tile_global = 0;
        if (!to_global_tile(ctx, tile, tile_global)) {
            continue;
        }
        const int completed_op =
            finalize_tile(ctx, op_finished_tiles, static_cast<int>(tile_global), ready_globals);
        if (completed_op >= 0) {
            on_complete(static_cast<uint32_t>(completed_op));
        }
    }
}

template <class Policy, class Ctx>
inline void seed_ready_globals(Runtime<Ctx> &runtime, int op_code, const std::vector<int> &tile_ids) {
    auto &ctx = runtime.ctx;
    runtime.ready_globals.clear();

    if (op_code == -1) {
        collect_initial_ready(ctx, runtime.ready_globals);
        return;
    }

    finalize_input_tiles(
        ctx, runtime.op_finished_tiles, op_code, tile_ids, runtime.ready_globals,
        [&](uint32_t done_op_id) { maybe_op_complete<Policy>(done_op_id, ctx); });
}

template <class Policy, class Ctx>
inline void prepare_ops_for_batch(Runtime<Ctx> &runtime) {
    for (const auto &tile : runtime.ready_tiles) {
        if (tile.op_id >= runtime.op_prepared.size() || runtime.op_prepared[tile.op_id]) {
            continue;
        }
        runtime.op_prepared[tile.op_id] = 1;
        maybe_op_prepare<Policy>(tile.op_id, runtime.ctx);
    }
}

template <class Policy, class Ctx>
inline void run_tile_ready_policy(Runtime<Ctx> &runtime) {
    runtime.launch_tiles.clear();
    runtime.complete_tiles.clear();
    maybe_tile_ready<Policy>(
        runtime.ctx, runtime.ready_tiles, runtime.launch_tiles, runtime.complete_tiles);
    // dispatch_launch_tiles(runtime.launch_tiles);
    for(auto &tile: runtime.launch_tiles) {
        p_debug("begin to launch %d-%d", tile.op_id, tile.tile_local);
        lazyTileLaunch(tile.op_id, tile.tile_local, 20, nullptr);
    }
}

template <class Policy, class Ctx>
inline void finalize_completed_tiles(Runtime<Ctx> &runtime) {
    apply_complete_tiles(
        runtime.ctx, runtime.op_finished_tiles, runtime.complete_tiles, runtime.ready_globals,
        [&](uint32_t done_op_id) { maybe_op_complete<Policy>(done_op_id, runtime.ctx); });
}

template <class Policy, class Ctx>
inline void process_ready_batch(Runtime<Ctx> &runtime) {
    collect_ready_tile_refs(runtime.ctx, runtime.ready_globals, runtime.ready_tiles);
    runtime.ready_globals.clear();
    if (runtime.ready_tiles.empty()) {
        return;
    }

    prepare_ops_for_batch<Policy>(runtime);
    run_tile_ready_policy<Policy>(runtime);
    finalize_completed_tiles<Policy>(runtime);
}

template <class Policy, class Ctx>
inline void drain_ready_batches(Runtime<Ctx> &runtime) {
    while (!runtime.ready_globals.empty()) {
        process_ready_batch<Policy>(runtime);
    }
}

} // namespace detail

template <class Policy, class Ctx>
int run_policy_callback(
    void *raw_ctx, int op_code, const std::vector<int> &tile_ids, int tile_cnt) {
    static_assert(std::is_base_of_v<CbCtxBase, Ctx>, "Ctx must derive from CbCtxBase");
    static_assert(std::is_trivially_copyable_v<Ctx>, "Ctx must be trivially copyable");

    static thread_local detail::Runtime<Ctx> runtime;
    if (!detail::prepare_runtime(runtime, raw_ctx, op_code)) {
        return -1;
    }

    detail::seed_ready_globals<Policy>(runtime, op_code, tile_ids);
    detail::drain_ready_batches<Policy>(runtime);

    return 0;
}

} // namespace mk

#define MK_DEFINE_CALLBACK_ENTRY(PolicyType, CtxType)                                            \
    extern "C" int cbFunc(                                                                       \
        void *raw_ctx, int op_code, const std::vector<int> &tile_ids, int tile_cnt) {           \
        for(int i = 0; i < tile_ids.size(); i++)                                                \
            p_debug("opId-%d tileId-%d finished", op_code, tile_ids[i]);                         \
        return ::mk::run_policy_callback<PolicyType, CtxType>(raw_ctx, op_code, tile_ids, tile_cnt); \
    }                                                                                            \
    static_assert(std::is_same_v<decltype(&cbFunc), ::mk::CbFunc>,                               \
        "plugin entry must match mk::CbFunc")

#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "atrt/runtime/cb_ctx.h"

namespace mk {

using CbFunc = int (*)(void *ctx, int op_code, const std::vector<int> &tile_ids, int tile_cnt);

struct TileRef {
    uint32_t op_id{0};
    uint32_t tile_local{0};
};

static_assert(std::is_trivially_copyable_v<TileRef>, "TileRef must be trivially copyable");

namespace detail {

void reset_scoreboard(CbCtxBase &base);
void collect_initial_ready(const CbCtxBase &base, std::vector<uint32_t> &out_globals);
void dispatch_launch_tiles(const std::vector<TileRef> &launch_tiles);
int finalize_tile(CbCtxBase &base, std::vector<uint32_t> &op_finished_tiles,
    int tile_global, std::vector<uint32_t> &ready_out_globals);

template <class Ctx>
using TileReadyHook =
    void (*)(Ctx &, const std::vector<TileRef> &, std::vector<TileRef> &, std::vector<TileRef> &);

template <class Ctx>
using OpPrepareHook = void (*)(uint32_t, Ctx &);

template <class Ctx>
using OpCompleteHook = void (*)(uint32_t, Ctx &);

template <class Policy, class = void>
struct has_named_tile_ready : std::false_type {};

template <class Policy>
struct has_named_tile_ready<Policy, std::void_t<decltype(&Policy::tile_ready)>>
    : std::true_type {};

template <class Policy, class Ctx, class = void>
struct has_valid_tile_ready : std::false_type {};

template <class Policy, class Ctx>
struct has_valid_tile_ready<Policy, Ctx, std::void_t<decltype(&Policy::tile_ready)>>
    : std::bool_constant<
          std::is_same_v<decltype(&Policy::tile_ready), TileReadyHook<Ctx>>> {};

template <class Policy, class = void>
struct has_named_op_prepare : std::false_type {};

template <class Policy>
struct has_named_op_prepare<Policy, std::void_t<decltype(&Policy::op_prepare)>>
    : std::true_type {};

template <class Policy, class Ctx, class = void>
struct has_valid_op_prepare : std::false_type {};

template <class Policy, class Ctx>
struct has_valid_op_prepare<Policy, Ctx, std::void_t<decltype(&Policy::op_prepare)>>
    : std::bool_constant<
          std::is_same_v<decltype(&Policy::op_prepare), OpPrepareHook<Ctx>>> {};

template <class Policy, class = void>
struct has_named_op_complete : std::false_type {};

template <class Policy>
struct has_named_op_complete<Policy, std::void_t<decltype(&Policy::op_complete)>>
    : std::true_type {};

template <class Policy, class Ctx, class = void>
struct has_valid_op_complete : std::false_type {};

template <class Policy, class Ctx>
struct has_valid_op_complete<Policy, Ctx, std::void_t<decltype(&Policy::op_complete)>>
    : std::bool_constant<
          std::is_same_v<decltype(&Policy::op_complete), OpCompleteHook<Ctx>>> {};

template <class Policy, class = void>
struct has_legacy_on_tile_ready : std::false_type {};

template <class Policy>
struct has_legacy_on_tile_ready<Policy, std::void_t<decltype(&Policy::on_tile_ready)>>
    : std::true_type {};

template <class Policy, class = void>
struct has_legacy_on_tiles_ready : std::false_type {};

template <class Policy>
struct has_legacy_on_tiles_ready<Policy, std::void_t<decltype(&Policy::on_tiles_ready)>>
    : std::true_type {};

template <class Policy, class = void>
struct has_legacy_on_op_prepare : std::false_type {};

template <class Policy>
struct has_legacy_on_op_prepare<Policy, std::void_t<decltype(&Policy::on_op_prepare)>>
    : std::true_type {};

template <class Policy, class = void>
struct has_legacy_on_op_complete : std::false_type {};

template <class Policy>
struct has_legacy_on_op_complete<Policy, std::void_t<decltype(&Policy::on_op_complete)>>
    : std::true_type {};

template <class Ctx, class = void>
struct has_adl_deserialize_callback_ctx : std::false_type {};

template <class Ctx>
struct has_adl_deserialize_callback_ctx<Ctx,
    std::void_t<decltype(deserialize_callback_ctx(
        std::declval<Ctx &>(), std::declval<const void *>()))>>
    : std::bool_constant<
          std::is_same_v<decltype(deserialize_callback_ctx(
                             std::declval<Ctx &>(), std::declval<const void *>())),
              bool>> {};

template <class Ctx>
struct Runtime {
    Ctx ctx{};
    std::vector<uint8_t> op_prepared;
    std::vector<uint32_t> op_finished_tiles;
    std::vector<uint32_t> ready_globals;
    std::vector<TileRef> ready_tiles;
    std::vector<TileRef> launch_tiles;
    std::vector<TileRef> complete_tiles;
    const void *bound_raw_ctx{nullptr};
    bool initialized{false};
};

template <class Ctx>
inline bool deserialize_policy_ctx(Ctx &dst, const void *raw_ctx) {
    static_assert(std::is_base_of_v<CbCtxBase, Ctx>, "Ctx must derive from CbCtxBase");
    static_assert(std::is_trivially_copyable_v<Ctx>, "Ctx must be trivially copyable");
    if constexpr (std::is_same_v<Ctx, CbCtxBase>) {
        return dst.deserialize(raw_ctx);
    } else {
        static_assert(has_adl_deserialize_callback_ctx<Ctx>::value,
            "Ctx must provide bool deserialize_callback_ctx(Ctx&, const void*) visible via ADL");
        if constexpr (has_adl_deserialize_callback_ctx<Ctx>::value) {
            return deserialize_callback_ctx(dst, raw_ctx);
        } else {
            return false;
        }
    }
}

template <class Ctx>
inline bool deserialize_runtime(Runtime<Ctx> &runtime, const void *raw_ctx) {
    if (!deserialize_policy_ctx(runtime.ctx, raw_ctx)) {
        return false;
    }
    const auto &base = static_cast<const CbCtxBase &>(runtime.ctx);
    runtime.op_prepared.assign(static_cast<size_t>(base.op_num), 0);
    runtime.op_finished_tiles.assign(static_cast<size_t>(base.op_num), 0);
    runtime.ready_globals.clear();
    runtime.ready_tiles.clear();
    runtime.launch_tiles.clear();
    runtime.complete_tiles.clear();
    runtime.bound_raw_ctx = raw_ctx;
    runtime.initialized = true;
    return true;
}

inline bool to_global_tile(const CbCtxBase &base, const TileRef &tile, uint32_t &tile_global) {
    if (!base.op_ranges || tile.op_id >= base.op_num) {
        return false;
    }
    const auto &range = base.op_ranges[tile.op_id];
    if (tile.tile_local >= range.total_tiles) {
        return false;
    }
    tile_global = range.base_index + tile.tile_local;
    return tile_global < base.tiles_all;
}

inline bool to_tile_ref(const CbCtxBase &base, uint32_t tile_global, TileRef &tile) {
    if (tile_global >= base.tiles_all) {
        return false;
    }
    const int op_id = base.opIdOfTile(static_cast<int>(tile_global));
    if (op_id < 0 || static_cast<uint32_t>(op_id) >= base.op_num) {
        return false;
    }
    const int tile_local = base.tileLocal(op_id, static_cast<int>(tile_global));
    if (tile_local < 0) {
        return false;
    }
    tile.op_id = static_cast<uint32_t>(op_id);
    tile.tile_local = static_cast<uint32_t>(tile_local);
    return true;
}

inline void collect_ready_tile_refs(const CbCtxBase &base,
    const std::vector<uint32_t> &ready_globals, std::vector<TileRef> &out_tiles) {
    out_tiles.clear();
    out_tiles.reserve(ready_globals.size());
    for (uint32_t tile_global : ready_globals) {
        if (tile_global >= base.tiles_all) {
            continue;
        }
        TileRef tile{};
        if (to_tile_ref(base, tile_global, tile)) {
            out_tiles.push_back(tile);
        }
    }
}

template <class Policy, class Ctx>
inline void maybe_op_prepare(uint32_t op_id, Ctx &ctx) {
    if constexpr (has_valid_op_prepare<Policy, Ctx>::value) {
        Policy::op_prepare(op_id, ctx);
    }
}

template <class Policy, class Ctx>
inline void maybe_tile_ready(Ctx &ctx, const std::vector<TileRef> &ready_tiles,
    std::vector<TileRef> &launch_tiles, std::vector<TileRef> &complete_tiles) {
    if constexpr (has_valid_tile_ready<Policy, Ctx>::value) {
        Policy::tile_ready(ctx, ready_tiles, launch_tiles, complete_tiles);
    } else {
        launch_tiles.insert(launch_tiles.end(), ready_tiles.begin(), ready_tiles.end());
    }
}

template <class Policy, class Ctx>
inline void maybe_op_complete(uint32_t op_id, Ctx &ctx) {
    if constexpr (has_valid_op_complete<Policy, Ctx>::value) {
        Policy::op_complete(op_id, ctx);
    }
}

template <class OnComplete>
inline void finalize_input_tiles(CbCtxBase &base, std::vector<uint32_t> &op_finished_tiles, int op_id,
    const std::vector<int> &tile_ids, std::vector<uint32_t> &ready_globals, OnComplete &&on_complete) {
    if (op_id < 0 || static_cast<uint32_t>(op_id) >= base.op_num) {
        return;
    }
    const int base_index = static_cast<int>(base.op_ranges[op_id].base_index);
    for (int tile_local : tile_ids) {
        if (tile_local < 0) {
            continue;
        }
        const int completed_op =
            finalize_tile(base, op_finished_tiles, base_index + tile_local, ready_globals);
        if (completed_op >= 0) {
            on_complete(static_cast<uint32_t>(completed_op));
        }
    }
}

template <class OnComplete>
inline void apply_complete_tiles(CbCtxBase &base, std::vector<uint32_t> &op_finished_tiles,
    const std::vector<TileRef> &complete_tiles, std::vector<uint32_t> &ready_globals,
    OnComplete &&on_complete) {
    for (const TileRef &tile : complete_tiles) {
        uint32_t tile_global = 0;
        if (!to_global_tile(base, tile, tile_global)) {
            continue;
        }
        const int completed_op =
            finalize_tile(base, op_finished_tiles, static_cast<int>(tile_global), ready_globals);
        if (completed_op >= 0) {
            on_complete(static_cast<uint32_t>(completed_op));
        }
    }
}

} // namespace detail

template <class Policy, class Ctx>
int run_policy_callback(
    void *raw_ctx, int op_code, const std::vector<int> &tile_ids, int tile_cnt) {
    static_assert(std::is_base_of_v<CbCtxBase, Ctx>, "Ctx must derive from CbCtxBase");
    static_assert(std::is_trivially_copyable_v<Ctx>, "Ctx must be trivially copyable");
    static_assert(!detail::has_named_tile_ready<Policy>::value ||
            detail::has_valid_tile_ready<Policy, Ctx>::value,
        "Policy::tile_ready must have signature static void tile_ready("
        "Ctx&, const std::vector<mk::TileRef>&, std::vector<mk::TileRef>&, "
        "std::vector<mk::TileRef>&)");
    static_assert(!detail::has_named_op_prepare<Policy>::value ||
            detail::has_valid_op_prepare<Policy, Ctx>::value,
        "Policy::op_prepare must have signature static void op_prepare(uint32_t, Ctx&)");
    static_assert(!detail::has_named_op_complete<Policy>::value ||
            detail::has_valid_op_complete<Policy, Ctx>::value,
        "Policy::op_complete must have signature static void op_complete(uint32_t, Ctx&)");
    static_assert(!detail::has_legacy_on_tile_ready<Policy>::value,
        "Policy::on_tile_ready is not supported; use static tile_ready");
    static_assert(!detail::has_legacy_on_tiles_ready<Policy>::value,
        "Policy::on_tiles_ready is not supported; use static tile_ready");
    static_assert(!detail::has_legacy_on_op_prepare<Policy>::value,
        "Policy::on_op_prepare is not supported; use static op_prepare");
    static_assert(!detail::has_legacy_on_op_complete<Policy>::value,
        "Policy::on_op_complete is not supported; use static op_complete");

    static thread_local detail::Runtime<Ctx> runtime;
    if (op_code == -1) {
        if (!detail::deserialize_runtime(runtime, raw_ctx)) {
            return -1;
        }
    } else if (!runtime.initialized || runtime.bound_raw_ctx != raw_ctx) {
        return -1;
    }

    auto &base = static_cast<CbCtxBase &>(runtime.ctx);
    runtime.ready_globals.clear();

    if (op_code == -1) {
        detail::reset_scoreboard(base);
        detail::collect_initial_ready(base, runtime.ready_globals);
    } else {
        detail::finalize_input_tiles(
            base, runtime.op_finished_tiles, op_code, tile_ids, runtime.ready_globals,
            [&](uint32_t done_op_id) { detail::maybe_op_complete<Policy>(done_op_id, runtime.ctx); });
    }

    while (!runtime.ready_globals.empty()) {
        detail::collect_ready_tile_refs(base, runtime.ready_globals, runtime.ready_tiles);
        runtime.ready_globals.clear();
        if (runtime.ready_tiles.empty()) {
            continue;
        }

        for (const auto &tile : runtime.ready_tiles) {
            if (tile.op_id >= runtime.op_prepared.size() || runtime.op_prepared[tile.op_id]) {
                continue;
            }
            runtime.op_prepared[tile.op_id] = 1;
            detail::maybe_op_prepare<Policy>(tile.op_id, runtime.ctx);
        }

        runtime.launch_tiles.clear();
        runtime.complete_tiles.clear();
        detail::maybe_tile_ready<Policy>(
            runtime.ctx, runtime.ready_tiles, runtime.launch_tiles, runtime.complete_tiles);

        detail::dispatch_launch_tiles(runtime.launch_tiles);
        detail::apply_complete_tiles(
            base, runtime.op_finished_tiles, runtime.complete_tiles, runtime.ready_globals,
            [&](uint32_t done_op_id) { detail::maybe_op_complete<Policy>(done_op_id, runtime.ctx); });
    }

    (void)tile_cnt;
    return 0;
}

} // namespace mk

#define MK_DEFINE_CALLBACK_ENTRY(PolicyType, CtxType)                                            \
    extern "C" int cbFunc(                                                                       \
        void *raw_ctx, int op_code, const std::vector<int> &tile_ids, int tile_cnt) {           \
        return ::mk::run_policy_callback<PolicyType, CtxType>(raw_ctx, op_code, tile_ids, tile_cnt); \
    }                                                                                            \
    static_assert(std::is_same_v<decltype(&cbFunc), ::mk::CbFunc>,                               \
        "plugin entry must match mk::CbFunc")

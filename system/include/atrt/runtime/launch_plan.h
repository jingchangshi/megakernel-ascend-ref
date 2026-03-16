#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "atrt/memory_planner.h"
#include "atrt/registry/tile_op.h"
#include "atrt/runtime/cb_ctx.h"
#include "atrt/tiling/tile_graph.h"
#include "atrt/tiling/tile_meta.h"
#include "atrt/tiling/tile_partition.h"

namespace mk {

struct LaunchPlan {
    TileGraph tile_graph;
    std::vector<TileMetaTable> tile_meta_by_op;
    MemoryPlan memory_plan;
    std::vector<TilePartitionPlan> tile_partition_by_op;
    std::vector<std::vector<uint8_t>> tile_op_args_by_op;
    std::vector<TileOpIoPlan> tile_op_io_by_op;
    CbCtxBase cb_ctx;
    CbCtxStorage cb_ctx_storage;

    LaunchPlan() = default;

    LaunchPlan(const LaunchPlan &other)
        : tile_graph(other.tile_graph),
          tile_meta_by_op(other.tile_meta_by_op),
          memory_plan(other.memory_plan),
          tile_partition_by_op(other.tile_partition_by_op),
          tile_op_args_by_op(other.tile_op_args_by_op),
          tile_op_io_by_op(other.tile_op_io_by_op),
          cb_ctx(other.cb_ctx),
          cb_ctx_storage(other.cb_ctx_storage) {
        rebind_cb_ctx_host();
    }

    LaunchPlan &operator=(const LaunchPlan &other) {
        if (this != &other) {
            tile_graph = other.tile_graph;
            tile_meta_by_op = other.tile_meta_by_op;
            memory_plan = other.memory_plan;
            tile_partition_by_op = other.tile_partition_by_op;
            tile_op_args_by_op = other.tile_op_args_by_op;
            tile_op_io_by_op = other.tile_op_io_by_op;
            cb_ctx = other.cb_ctx;
            cb_ctx_storage = other.cb_ctx_storage;
            rebind_cb_ctx_host();
        }
        return *this;
    }

    LaunchPlan(LaunchPlan &&other) noexcept
        : tile_graph(std::move(other.tile_graph)),
          tile_meta_by_op(std::move(other.tile_meta_by_op)),
          memory_plan(std::move(other.memory_plan)),
          tile_partition_by_op(std::move(other.tile_partition_by_op)),
          tile_op_args_by_op(std::move(other.tile_op_args_by_op)),
          tile_op_io_by_op(std::move(other.tile_op_io_by_op)),
          cb_ctx(other.cb_ctx),
          cb_ctx_storage(std::move(other.cb_ctx_storage)) {
        rebind_cb_ctx_host();
    }

    LaunchPlan &operator=(LaunchPlan &&other) noexcept {
        if (this != &other) {
            tile_graph = std::move(other.tile_graph);
            tile_meta_by_op = std::move(other.tile_meta_by_op);
            memory_plan = std::move(other.memory_plan);
            tile_partition_by_op = std::move(other.tile_partition_by_op);
            tile_op_args_by_op = std::move(other.tile_op_args_by_op);
            tile_op_io_by_op = std::move(other.tile_op_io_by_op);
            cb_ctx = other.cb_ctx;
            cb_ctx_storage = std::move(other.cb_ctx_storage);
            rebind_cb_ctx_host();
        }
        return *this;
    }

    void rebind_cb_ctx_host() {
        bind_cb_ctx_host(cb_ctx, cb_ctx_storage);
    }

    void rebind_cb_ctx_host() const {
        bind_cb_ctx_host(const_cast<CbCtxBase &>(cb_ctx), cb_ctx_storage);
    }
};

namespace detail {

template <class Ctx, class = void>
struct has_rebind_custom : std::false_type {};

template <class Ctx>
struct has_rebind_custom<Ctx, std::void_t<decltype(std::declval<Ctx &>().rebind_custom())>>
    : std::true_type {};

template <class Ctx>
inline void maybe_rebind_custom(Ctx &ctx) {
    if constexpr (has_rebind_custom<Ctx>::value) {
        ctx.rebind_custom();
    }
}

} // namespace detail

template <class Ctx = CbCtxBase>
struct LaunchPlanWithCtx : LaunchPlan {
    static_assert(std::is_base_of_v<CbCtxBase, Ctx>, "Ctx must derive from CbCtxBase");
    static_assert(std::is_trivially_copyable_v<Ctx>, "Ctx must be trivially copyable");

    Ctx ctx{};

    void bind_ctx_host() {
        bind_cb_ctx(ctx, cb_ctx);
        detail::maybe_rebind_custom(ctx);
    }

    void bind_ctx_device(const CbCtxBase &device_view) {
        bind_cb_ctx_device(ctx, device_view);
        detail::maybe_rebind_custom(ctx);
    }

    void bind_base_ctx() {
        bind_ctx_host();
    }

    LaunchPlanWithCtx() = default;

    LaunchPlanWithCtx(const LaunchPlanWithCtx &other)
        : LaunchPlan(other), ctx(other.ctx) {
        bind_ctx_host();
    }

    LaunchPlanWithCtx &operator=(const LaunchPlanWithCtx &other) {
        if (this != &other) {
            LaunchPlan::operator=(other);
            ctx = other.ctx;
            bind_ctx_host();
        }
        return *this;
    }

    LaunchPlanWithCtx(LaunchPlanWithCtx &&other) noexcept
        : LaunchPlan(std::move(other)), ctx(other.ctx) {
        bind_ctx_host();
    }

    LaunchPlanWithCtx &operator=(LaunchPlanWithCtx &&other) noexcept {
        if (this != &other) {
            LaunchPlan::operator=(std::move(other));
            ctx = other.ctx;
            bind_ctx_host();
        }
        return *this;
    }
};

} // namespace mk

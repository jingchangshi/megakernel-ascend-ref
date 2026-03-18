#pragma once

#include <cstddef>
#include <cstring>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "atrt/memory_planner.h"
#include "atrt/registry/tile_op.h"
#include "atrt/runtime/cb_ctx.h"
#include "atrt/tiling/tile_graph.h"

namespace mk {

struct OpHandle {
    static constexpr size_t kNameCapacity = 256;

    char kernel_name[kNameCapacity]{};
    char obj_name[kNameCapacity]{};
    void *args{nullptr};
    size_t args_size{0};
    int type{0}; // 0:cube, 1:vec, 2:mix

    OpHandle() = default;

    OpHandle(std::string kName, std::string oName, void *argPtr, size_t argSize, int typeIn)
        : args(argPtr), args_size(argSize), type(typeIn) {
        assign_name(kernel_name, std::move(kName), "kernel_name");
        assign_name(obj_name, std::move(oName), "obj_name");
    }

private:
    static void assign_name(
        char (&dst)[kNameCapacity], std::string src, const char *field_name) {
        if (src.size() >= kNameCapacity) {
            throw std::runtime_error(std::string(field_name) + " exceeds OpHandle capacity");
        }
        std::memset(dst, 0, sizeof(dst));
        std::memcpy(dst, src.c_str(), src.size() + 1);
    }
};

struct LaunchPlan {
    TileGraph tile_graph;
    MemoryPlan memory_plan;
    std::vector<std::vector<uint8_t>> tile_op_args_by_op;
    // Compile-time per-op metadata. `args` is populated later by BufferManager.
    std::vector<OpHandle> op_handles;
    std::vector<TileOpIoPlan> tile_op_io_by_op;
    // Serialized default callback context blob. This is the single source of truth for cbctx.
    SerializedCbCtx serialized_cb_ctx;

    LaunchPlan() = default;

    LaunchPlan(const LaunchPlan &other)
        : tile_graph(other.tile_graph),
          memory_plan(other.memory_plan),
          tile_op_args_by_op(other.tile_op_args_by_op),
          op_handles(other.op_handles),
          tile_op_io_by_op(other.tile_op_io_by_op),
          serialized_cb_ctx(other.serialized_cb_ctx) {
        reset_op_handles();
    }

    LaunchPlan &operator=(const LaunchPlan &other) {
        if (this != &other) {
            tile_graph = other.tile_graph;
            memory_plan = other.memory_plan;
            tile_op_args_by_op = other.tile_op_args_by_op;
            op_handles = other.op_handles;
            tile_op_io_by_op = other.tile_op_io_by_op;
            serialized_cb_ctx = other.serialized_cb_ctx;
            reset_op_handles();
        }
        return *this;
    }

    LaunchPlan(LaunchPlan &&other) noexcept
        : tile_graph(std::move(other.tile_graph)),
          memory_plan(std::move(other.memory_plan)),
          tile_op_args_by_op(std::move(other.tile_op_args_by_op)),
          op_handles(std::move(other.op_handles)),
          tile_op_io_by_op(std::move(other.tile_op_io_by_op)),
          serialized_cb_ctx(std::move(other.serialized_cb_ctx)) {
        reset_op_handles();
    }

    LaunchPlan &operator=(LaunchPlan &&other) noexcept {
        if (this != &other) {
            tile_graph = std::move(other.tile_graph);
            memory_plan = std::move(other.memory_plan);
            tile_op_args_by_op = std::move(other.tile_op_args_by_op);
            op_handles = std::move(other.op_handles);
            tile_op_io_by_op = std::move(other.tile_op_io_by_op);
            serialized_cb_ctx = std::move(other.serialized_cb_ctx);
            reset_op_handles();
        }
        return *this;
    }

    void reset_op_handles() {
        if (op_handles.size() != tile_op_args_by_op.size()) {
            throw std::runtime_error("op_handles and tile_op_args_by_op size mismatch");
        }
        for (size_t op_id = 0; op_id < op_handles.size(); ++op_id) {
            auto &handle = op_handles[op_id];
            handle.args = nullptr;
            handle.args_size = tile_op_args_by_op[op_id].size();
        }
    }
};

template <class Ctx = CbCtxBase>
struct LaunchPlanWithCtx : LaunchPlan {
    static_assert(std::is_base_of_v<CbCtxBase, Ctx>, "Ctx must derive from CbCtxBase");
    static_assert(std::is_trivially_copyable_v<Ctx>, "Ctx must be trivially copyable");

    Ctx ctx{};

    void bind_base_ctx() {
        if (serialized_cb_ctx.blob.empty()) {
            static_cast<CbCtxBase &>(ctx) = CbCtxBase{};
            return;
        }

        CbCtxBase base{};
        if (!base.deserialize(serialized_cb_ctx.data())) {
            throw std::runtime_error("failed to deserialize LaunchPlan serialized cbctx");
        }
        bind_cb_ctx(ctx, base);
    }

    LaunchPlanWithCtx() = default;

    LaunchPlanWithCtx(const LaunchPlanWithCtx &other)
        : LaunchPlan(other), ctx(other.ctx) {
        bind_base_ctx();
    }

    LaunchPlanWithCtx &operator=(const LaunchPlanWithCtx &other) {
        if (this != &other) {
            LaunchPlan::operator=(other);
            ctx = other.ctx;
            bind_base_ctx();
        }
        return *this;
    }

    LaunchPlanWithCtx(LaunchPlanWithCtx &&other) noexcept
        : LaunchPlan(std::move(other)), ctx(other.ctx) {
        bind_base_ctx();
    }

    LaunchPlanWithCtx &operator=(LaunchPlanWithCtx &&other) noexcept {
        if (this != &other) {
            LaunchPlan::operator=(std::move(other));
            ctx = other.ctx;
            bind_base_ctx();
        }
        return *this;
    }
};

} // namespace mk

#pragma once

#include <cstddef>
#include <cstring>
#include <cstdint>
#include <new>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <stdexcept>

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

    OpHandle(const OpHandle &other)
        : args_size(other.args_size),
          type(other.type),
          args_storage_align_(other.args_storage_align_),
          bound_input_ptrs_(other.bound_input_ptrs_),
          bound_output_ptrs_(other.bound_output_ptrs_) {
        std::memcpy(kernel_name, other.kernel_name, sizeof(kernel_name));
        std::memcpy(obj_name, other.obj_name, sizeof(obj_name));
        clone_args_storage_from(other);
        rebind_runtime_args();
    }

    OpHandle &operator=(const OpHandle &other) {
        if (this != &other) {
            reset_args_storage();
            std::memcpy(kernel_name, other.kernel_name, sizeof(kernel_name));
            std::memcpy(obj_name, other.obj_name, sizeof(obj_name));
            args = nullptr;
            args_size = other.args_size;
            type = other.type;
            args_storage_align_ = other.args_storage_align_;
            bound_input_ptrs_ = other.bound_input_ptrs_;
            bound_output_ptrs_ = other.bound_output_ptrs_;
            clone_args_storage_from(other);
            rebind_runtime_args();
        }
        return *this;
    }

    ~OpHandle() { reset_args_storage(); }

    template <class Args = TileOpArgsBase>
    Args *op_args() {
        static_assert(std::is_base_of_v<TileOpArgsBase, Args>,
            "Args must derive from TileOpArgsBase");
        return reinterpret_cast<Args *>(args);
    }

    template <class Args = TileOpArgsBase>
    const Args *op_args() const {
        static_assert(std::is_base_of_v<TileOpArgsBase, Args>,
            "Args must derive from TileOpArgsBase");
        return reinterpret_cast<const Args *>(args);
    }

    template <class Args>
    void assign_args(const Args &value) {
        static_assert(std::is_base_of_v<TileOpArgsBase, Args>,
            "Args must derive from TileOpArgsBase");
        static_assert(std::is_trivially_copyable_v<Args>, "Args must be trivially copyable");
        reset_args_storage();
        args_storage_align_ = alignof(Args);
        allocate_args_storage(sizeof(Args));
        std::memcpy(args_storage_, &value, sizeof(Args));
        args_size = sizeof(Args);
        rebind_runtime_args();
    }

    void set_kernel_info(const std::string &kName, const std::string &oName, int typeIn) {
        assign_name(kernel_name, kName, "kernel_name");
        assign_name(obj_name, oName, "obj_name");
        type = typeIn;
    }

    void bind_runtime_ptrs(
        std::vector<void *> input_ptrs,
        std::vector<void *> output_ptrs) {
        bound_input_ptrs_ = std::move(input_ptrs);
        bound_output_ptrs_ = std::move(output_ptrs);
        rebind_runtime_args();
    }

private:
    static void assign_name(
        char (&dst)[kNameCapacity], const std::string &src, const char *field_name) {
        if (src.size() >= kNameCapacity) {
            throw std::runtime_error(std::string(field_name) + " exceeds OpHandle capacity");
        }
        std::memset(dst, 0, sizeof(dst));
        std::memcpy(dst, src.c_str(), src.size() + 1);
    }

    void allocate_args_storage(size_t size) {
        args_storage_ = ::operator new(size, std::align_val_t(args_storage_align_));
    }

    void reset_args_storage() {
        if (args_storage_) {
            ::operator delete(args_storage_, std::align_val_t(args_storage_align_));
        }
        args_storage_ = nullptr;
        args_storage_align_ = alignof(std::max_align_t);
        bound_input_ptrs_.clear();
        bound_output_ptrs_.clear();
        args = nullptr;
        args_size = 0;
    }

    void clone_args_storage_from(const OpHandle &other) {
        if (other.args_storage_) {
            allocate_args_storage(other.args_size);
            std::memcpy(args_storage_, other.args_storage_, other.args_size);
        }
    }

    void rebind_runtime_args() {
        args = args_storage_;
        auto *base = op_args<TileOpArgsBase>();
        base->input_ptrs = bound_input_ptrs_.empty() ? nullptr : bound_input_ptrs_.data();
        base->output_ptrs = bound_output_ptrs_.empty() ? nullptr : bound_output_ptrs_.data();
    }

    void *args_storage_{nullptr};
    size_t args_storage_align_{alignof(std::max_align_t)};
    std::vector<void *> bound_input_ptrs_;
    std::vector<void *> bound_output_ptrs_;
};

template <class Ctx = CbCtxBase>
struct LaunchPlan {
    static_assert(std::is_base_of_v<CbCtxBase, Ctx>, "Ctx must derive from CbCtxBase");
    static_assert(std::is_trivially_copyable_v<Ctx>, "Ctx must be trivially copyable");

    TileGraph tile_graph;
    MemoryPlan memory_plan;
    std::vector<OpHandle> op_handles;
    std::vector<TileOpIoPlan> tile_op_io_by_op;
    // Runtime callback context blob consumed by callback plugins.
    SerializedCbCtx serialized_cb_ctx;
    Ctx ctx{};

    void bind_ctx_from_serialized_cb_ctx() {
        if (serialized_cb_ctx.blob.empty()) {
            ctx = Ctx{};
            return;
        }
        ctx.deserialize(serialized_cb_ctx.data());
    }

    void sync_serialized_cb_ctx() {
        serialized_cb_ctx.blob = ctx.serialize();
        bind_ctx_from_serialized_cb_ctx();
    }

    LaunchPlan() = default;

    LaunchPlan(const LaunchPlan &other)
        : tile_graph(other.tile_graph),
          memory_plan(other.memory_plan),
          op_handles(other.op_handles),
          tile_op_io_by_op(other.tile_op_io_by_op),
          serialized_cb_ctx(other.serialized_cb_ctx) {
        bind_ctx_from_serialized_cb_ctx();
    }

    LaunchPlan &operator=(const LaunchPlan &other) {
        if (this != &other) {
            tile_graph = other.tile_graph;
            memory_plan = other.memory_plan;
            op_handles = other.op_handles;
            tile_op_io_by_op = other.tile_op_io_by_op;
            serialized_cb_ctx = other.serialized_cb_ctx;
            bind_ctx_from_serialized_cb_ctx();
        }
        return *this;
    }

    LaunchPlan(LaunchPlan &&other) noexcept
        : tile_graph(std::move(other.tile_graph)),
          memory_plan(std::move(other.memory_plan)),
          op_handles(std::move(other.op_handles)),
          tile_op_io_by_op(std::move(other.tile_op_io_by_op)),
          serialized_cb_ctx(std::move(other.serialized_cb_ctx)) {
        bind_ctx_from_serialized_cb_ctx();
    }

    LaunchPlan &operator=(LaunchPlan &&other) noexcept {
        if (this != &other) {
            tile_graph = std::move(other.tile_graph);
            memory_plan = std::move(other.memory_plan);
            op_handles = std::move(other.op_handles);
            tile_op_io_by_op = std::move(other.tile_op_io_by_op);
            serialized_cb_ctx = std::move(other.serialized_cb_ctx);
            bind_ctx_from_serialized_cb_ctx();
        }
        return *this;
    }
};

} // namespace mk

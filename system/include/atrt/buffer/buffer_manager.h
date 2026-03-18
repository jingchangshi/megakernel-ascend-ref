#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "atrt/graph/graph.h"
#include "atrt/memory_planner.h"
#include "atrt/registry/tile_op.h"
#include "atrt/runtime/launch_plan.h"
#include "atrt/buffer/tensor_bindings.h"

namespace mk {

struct HostTensor {
    int tensor_id{-1};
    void *host_ptr{nullptr};
    size_t bytes{0};
};

struct DeviceBuffers {
    std::vector<void *> base_ptrs;

    DeviceBuffers() = default;
    DeviceBuffers(const DeviceBuffers &) = delete;
    DeviceBuffers &operator=(const DeviceBuffers &) = delete;

    DeviceBuffers(DeviceBuffers &&other) noexcept
        : base_ptrs(std::move(other.base_ptrs)) {
        other.base_ptrs.clear();
    }

    DeviceBuffers &operator=(DeviceBuffers &&other) noexcept {
        if (this != &other) {
            reset();
            base_ptrs = std::move(other.base_ptrs);
            other.base_ptrs.clear();
        }
        return *this;
    }

    ~DeviceBuffers() { reset(); }

    void reset();
};

struct BoundTileOpArgs {
    std::vector<std::vector<uint8_t>> args_by_op;
    std::vector<std::vector<const void *>> input_ptrs_by_op;
    std::vector<std::vector<void *>> output_ptrs_by_op;
    // Runtime-ready handles. `args` points into `args_by_op`.
    std::vector<OpHandle> op_handles;

    template <class Args = TileOpArgsBase>
    Args *op_args(size_t op_id) {
        static_assert(std::is_base_of_v<TileOpArgsBase, Args>,
            "Args must derive from TileOpArgsBase");
        auto &blob = args_by_op.at(op_id);
        return blob.empty() ? nullptr : reinterpret_cast<Args *>(blob.data());
    }

    template <class Args = TileOpArgsBase>
    const Args *op_args(size_t op_id) const {
        static_assert(std::is_base_of_v<TileOpArgsBase, Args>,
            "Args must derive from TileOpArgsBase");
        const auto &blob = args_by_op.at(op_id);
        return blob.empty() ? nullptr : reinterpret_cast<const Args *>(blob.data());
    }

    OpHandle *op_handle(size_t op_id) {
        return op_id < op_handles.size() ? &op_handles[op_id] : nullptr;
    }

    const OpHandle *op_handle(size_t op_id) const {
        return op_id < op_handles.size() ? &op_handles[op_id] : nullptr;
    }
};

class BufferManager {
public:
    static DeviceBuffers allocate(const LaunchPlan &plan);

    static BoundTileOpArgs materialize_tile_op_args(const LaunchPlan &plan,
        const DeviceBuffers &dev,
        const TensorBindings *bindings = nullptr);
    static BoundTileOpArgs materialize_tile_op_args(const LaunchPlan &plan,
        const std::vector<void *> &base_ptrs,
        const TensorBindings *bindings = nullptr);

    static void *device_ptr(const LaunchPlan &plan, const DeviceBuffers &dev, int tensor_id);
    static void *resolve_device_ptr(const LaunchPlan &plan, const DeviceBuffers &dev,
        const TensorBindings *bindings, int tensor_id);
    static void *resolve_device_ptr(const LaunchPlan &plan,
        const std::vector<void *> &base_ptrs,
        const TensorBindings *bindings,
        int tensor_id);

    static void upload_inputs(const LaunchPlan &plan, const DeviceBuffers &dev,
        const std::vector<HostTensor> &inputs,
        const TensorBindings *bindings = nullptr);

    static void download_outputs(const LaunchPlan &plan, const DeviceBuffers &dev,
        const std::vector<HostTensor> &outputs,
        const TensorBindings *bindings = nullptr);
};

} // namespace mk

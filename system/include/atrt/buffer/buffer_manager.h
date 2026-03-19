#pragma once

#include <cstddef>
#include <cstring>
#include <cstdint>
#include <stdexcept>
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

class BufferManager {
public:
    template <class Ctx>
    static DeviceBuffers allocate(const LaunchPlan<Ctx> &plan) {
        DeviceBuffers dev;
        constexpr size_t kPoolCount = static_cast<size_t>(MemoryPool::Recyclable) + 1;
        dev.base_ptrs.resize(kPoolCount, nullptr);

        const size_t persistent_bytes = pool_size(plan.memory_plan, MemoryPool::Persistent);
        const size_t recyclable_bytes = pool_size(plan.memory_plan, MemoryPool::Recyclable);
        dev.base_ptrs[static_cast<size_t>(MemoryPool::Persistent)] =
            persistent_bytes > 0 ? new uint8_t[persistent_bytes] : nullptr;
        dev.base_ptrs[static_cast<size_t>(MemoryPool::Recyclable)] =
            recyclable_bytes > 0 ? new uint8_t[recyclable_bytes] : nullptr;
        return dev;
    }

    template <class Ctx>
    static void bind_op_handles(LaunchPlan<Ctx> &plan,
        const DeviceBuffers &dev,
        const TensorBindings *bindings = nullptr) {
        bind_op_handles(plan, dev.base_ptrs, bindings);
    }

    template <class Ctx>
    static void bind_op_handles(LaunchPlan<Ctx> &plan,
        const std::vector<void *> &base_ptrs,
        const TensorBindings *bindings = nullptr) {
        for (size_t op_id = 0; op_id < plan.op_handles.size(); ++op_id) {
            auto &handle = plan.op_handles[op_id];
            const auto &io = plan.tile_op_io_by_op[op_id];

            std::vector<void *> input_ptrs(io.input_tensor_ids.size(), nullptr);
            for (size_t i = 0; i < io.input_tensor_ids.size(); ++i) {
                input_ptrs[i] = resolve_device_ptr(plan, base_ptrs, bindings, io.input_tensor_ids[i]);
            }

            std::vector<void *> output_ptrs(io.output_tensor_ids.size(), nullptr);
            for (size_t i = 0; i < io.output_tensor_ids.size(); ++i) {
                output_ptrs[i] = resolve_device_ptr(plan, base_ptrs, bindings, io.output_tensor_ids[i]);
            }

            handle.bind_runtime_ptrs(std::move(input_ptrs), std::move(output_ptrs));
        }
    }

    template <class Ctx>
    static void *device_ptr(const LaunchPlan<Ctx> &plan, const DeviceBuffers &dev, int tensor_id) {
        return resolve_device_ptr(plan, dev.base_ptrs, nullptr, tensor_id);
    }

    template <class Ctx>
    static void *resolve_device_ptr(const LaunchPlan<Ctx> &plan, const DeviceBuffers &dev,
        const TensorBindings *bindings, int tensor_id) {
        return resolve_device_ptr(plan, dev.base_ptrs, bindings, tensor_id);
    }

    template <class Ctx>
    static void *resolve_device_ptr(const LaunchPlan<Ctx> &plan,
        const std::vector<void *> &base_ptrs,
        const TensorBindings *bindings,
        int tensor_id) {
        const auto &addr = plan.memory_plan.addr_by_tensor[static_cast<size_t>(tensor_id)];

        if (addr.kind == TensorAddrKind::ExternalBinding) {
            return bindings ? bindings->lookup(tensor_id) : nullptr;
        }

        auto *base = static_cast<uint8_t *>(base_ptrs[static_cast<size_t>(addr.pool)]);
        return base + addr.offset;
    }

    template <class Ctx>
    static void upload_inputs(const LaunchPlan<Ctx> &plan, const DeviceBuffers &dev,
        const std::vector<HostTensor> &inputs,
        const TensorBindings *bindings = nullptr) {
        for (const auto &t : inputs) {
            if (!t.host_ptr || t.bytes == 0)
                continue;
            void *dst = resolve_device_ptr(plan, dev, bindings, t.tensor_id);
            if (!dst)
                throw std::runtime_error("device buffer not allocated for tensor");
            std::memcpy(dst, t.host_ptr, t.bytes);
        }
    }

    template <class Ctx>
    static void download_outputs(const LaunchPlan<Ctx> &plan, const DeviceBuffers &dev,
        const std::vector<HostTensor> &outputs,
        const TensorBindings *bindings = nullptr) {
        for (const auto &t : outputs) {
            if (!t.host_ptr || t.bytes == 0)
                continue;
            void *src = resolve_device_ptr(plan, dev, bindings, t.tensor_id);
            if (!src)
                throw std::runtime_error("device buffer not allocated for tensor");
            std::memcpy(t.host_ptr, src, t.bytes);
        }
    }

private:
    static size_t pool_size(const MemoryPlan &plan, MemoryPool pool) {
        switch (pool) {
        case MemoryPool::Persistent:
            return plan.pool_bytes_persistent;
        case MemoryPool::Recyclable:
            return plan.pool_bytes_recyclable;
        default:
            return 0;
        }
    }
};

} // namespace mk

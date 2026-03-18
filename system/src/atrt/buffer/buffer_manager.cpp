#include "atrt/buffer/buffer_manager.h"

#include <cstring>
#include <stdexcept>
#include <string>

namespace mk {

void DeviceBuffers::reset() {
    for (void *ptr : base_ptrs) {
        delete[] static_cast<uint8_t *>(ptr);
    }
    base_ptrs.clear();
}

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

DeviceBuffers BufferManager::allocate(const LaunchPlan &plan) {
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

BoundTileOpArgs BufferManager::materialize_tile_op_args(const LaunchPlan &plan,
    const DeviceBuffers &dev,
    const TensorBindings *bindings) {
    return materialize_tile_op_args(plan, dev.base_ptrs, bindings);
}

BoundTileOpArgs BufferManager::materialize_tile_op_args(const LaunchPlan &plan,
    const std::vector<void *> &base_ptrs,
    const TensorBindings *bindings) {
    if (plan.tile_op_args_by_op.size() != plan.tile_op_io_by_op.size()) {
        throw std::runtime_error("tile_op_args_by_op and tile_op_io_by_op size mismatch");
    }

    BoundTileOpArgs bound;
    bound.args_by_op = plan.tile_op_args_by_op;
    bound.input_ptrs_by_op.resize(plan.tile_op_io_by_op.size());
    bound.output_ptrs_by_op.resize(plan.tile_op_io_by_op.size());
    bound.op_handles = plan.op_handles;

    if (bound.op_handles.size() != bound.args_by_op.size()) {
        throw std::runtime_error("op_handles and tile_op_args_by_op size mismatch");
    }

    for (size_t op_idx = 0; op_idx < plan.tile_op_io_by_op.size(); ++op_idx) {
        auto &blob = bound.args_by_op[op_idx];
        auto &handle = bound.op_handles[op_idx];
        if (blob.empty()) {
            handle.args = nullptr;
            handle.args_size = 0;
            continue;
        }
        if (blob.size() < sizeof(TileOpArgsBase)) {
            throw std::runtime_error("tile op args blob too small for op_id=" +
                                     std::to_string(op_idx));
        }

        TileOpArgsBase *args = reinterpret_cast<TileOpArgsBase *>(blob.data());
        const auto &io = plan.tile_op_io_by_op[op_idx];
        if (args->input_count != io.input_tensor_ids.size()) {
            throw std::runtime_error("input_count mismatch for op_id=" + std::to_string(op_idx));
        }
        if (args->output_count != io.output_tensor_ids.size()) {
            throw std::runtime_error("output_count mismatch for op_id=" + std::to_string(op_idx));
        }

        auto &input_ptrs = bound.input_ptrs_by_op[op_idx];
        input_ptrs.resize(io.input_tensor_ids.size(), nullptr);
        for (size_t i = 0; i < io.input_tensor_ids.size(); ++i) {
            input_ptrs[i] = resolve_device_ptr(plan, base_ptrs, bindings, io.input_tensor_ids[i]);
        }

        auto &output_ptrs = bound.output_ptrs_by_op[op_idx];
        output_ptrs.resize(io.output_tensor_ids.size(), nullptr);
        for (size_t i = 0; i < io.output_tensor_ids.size(); ++i) {
            output_ptrs[i] = resolve_device_ptr(plan, base_ptrs, bindings, io.output_tensor_ids[i]);
        }

        args->input_ptrs = input_ptrs.empty() ? nullptr : input_ptrs.data();
        args->output_ptrs = output_ptrs.empty() ? nullptr : output_ptrs.data();
        handle.args = args;
        handle.args_size = blob.size();
    }

    return bound;
}

void *BufferManager::resolve_device_ptr(const LaunchPlan &plan,
    const std::vector<void *> &base_ptrs,
    const TensorBindings *bindings,
    int tensor_id) {
    if (tensor_id < 0 || static_cast<size_t>(tensor_id) >= plan.memory_plan.addr_by_tensor.size()) {
        throw std::runtime_error("invalid tensor_id");
    }
    const auto &addr = plan.memory_plan.addr_by_tensor[static_cast<size_t>(tensor_id)];
    void *bound = bindings ? bindings->lookup(tensor_id) : nullptr;

    if (addr.kind == TensorAddrKind::ExternalBinding) {
        if (!bound) {
            throw std::runtime_error("missing external binding for tensor_id=" +
                                     std::to_string(tensor_id));
        }
        return bound;
    }

    if (bound) {
        throw std::runtime_error("external binding provided for managed tensor_id=" +
                                 std::to_string(tensor_id));
    }

    size_t pool_idx = static_cast<size_t>(addr.pool);
    if (pool_idx >= base_ptrs.size()) {
        throw std::runtime_error("invalid memory pool");
    }
    auto *base = static_cast<uint8_t *>(base_ptrs[pool_idx]);
    if (!base)
        return nullptr;
    return base + addr.offset;
}

void *BufferManager::resolve_device_ptr(const LaunchPlan &plan,
    const DeviceBuffers &dev,
    const TensorBindings *bindings,
    int tensor_id) {
    return resolve_device_ptr(plan, dev.base_ptrs, bindings, tensor_id);
}

void *BufferManager::device_ptr(const LaunchPlan &plan, const DeviceBuffers &dev, int tensor_id) {
    return resolve_device_ptr(plan, dev.base_ptrs, nullptr, tensor_id);
}

void BufferManager::upload_inputs(const LaunchPlan &plan, const DeviceBuffers &dev,
    const std::vector<HostTensor> &inputs,
    const TensorBindings *bindings) {
    for (const auto &t : inputs) {
        if (!t.host_ptr || t.bytes == 0)
            continue;
        void *dst = resolve_device_ptr(plan, dev, bindings, t.tensor_id);
        if (!dst)
            throw std::runtime_error("device buffer not allocated for tensor");
        std::memcpy(dst, t.host_ptr, t.bytes);
    }
}

void BufferManager::download_outputs(const LaunchPlan &plan, const DeviceBuffers &dev,
    const std::vector<HostTensor> &outputs,
    const TensorBindings *bindings) {
    for (const auto &t : outputs) {
        if (!t.host_ptr || t.bytes == 0)
            continue;
        void *src = resolve_device_ptr(plan, dev, bindings, t.tensor_id);
        if (!src)
            throw std::runtime_error("device buffer not allocated for tensor");
        std::memcpy(t.host_ptr, src, t.bytes);
    }
}

} // namespace mk

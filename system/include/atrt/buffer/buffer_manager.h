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
    int tensorId{-1};
    void *hostPtr{nullptr};
    size_t bytes{0};
};

struct DeviceBuffers {
    std::vector<void *> basePtrs;

    DeviceBuffers() = default;
    DeviceBuffers(const DeviceBuffers &) = delete;
    DeviceBuffers &operator=(const DeviceBuffers &) = delete;

    DeviceBuffers(DeviceBuffers &&other) noexcept
        : basePtrs(std::move(other.basePtrs)) {
        other.basePtrs.clear();
    }

    DeviceBuffers &operator=(DeviceBuffers &&other) noexcept {
        if (this != &other) {
            reset();
            basePtrs = std::move(other.basePtrs);
            other.basePtrs.clear();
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
        dev.basePtrs.resize(kPoolCount, nullptr);

        const size_t persistentBytes = poolSize(plan.memoryPlan, MemoryPool::Persistent);
        const size_t recyclableBytes = poolSize(plan.memoryPlan, MemoryPool::Recyclable);
        dev.basePtrs[static_cast<size_t>(MemoryPool::Persistent)] =
            persistentBytes > 0 ? new uint8_t[persistentBytes] : nullptr;
        dev.basePtrs[static_cast<size_t>(MemoryPool::Recyclable)] =
            recyclableBytes > 0 ? new uint8_t[recyclableBytes] : nullptr;
        return dev;
    }

    template <class Ctx>
    static void bindOpHandles(LaunchPlan<Ctx> &plan,
        const DeviceBuffers &dev,
        const TensorBindings *bindings = nullptr) {
        bindOpHandles(plan, dev.basePtrs, bindings);
    }

    template <class Ctx>
    static void bindOpHandles(LaunchPlan<Ctx> &plan,
        const std::vector<void *> &basePtrs,
        const TensorBindings *bindings = nullptr) {
        for (size_t opId = 0; opId < plan.opHandles.size(); ++opId) {
            auto &handle = plan.opHandles[opId];
            const auto &io = plan.tileOpIoByOp[opId];
            handle.clearIo();
            size_t slot = 0;
            for (size_t i = 0; i < io.inputTensorIds.size(); ++i) {
                handle.io[slot++] =
                    resolveDevicePtr(plan, basePtrs, bindings, io.inputTensorIds[i]);
            }
            for (size_t i = 0; i < io.outputTensorIds.size(); ++i) {
                handle.io[slot++] =
                    resolveDevicePtr(plan, basePtrs, bindings, io.outputTensorIds[i]);
            }
        }
    }

    template <class Ctx>
    static void *devicePtr(const LaunchPlan<Ctx> &plan, const DeviceBuffers &dev, int tensorId) {
        return resolveDevicePtr(plan, dev.basePtrs, nullptr, tensorId);
    }

    template <class Ctx>
    static void *resolveDevicePtr(const LaunchPlan<Ctx> &plan, const DeviceBuffers &dev,
        const TensorBindings *bindings, int tensorId) {
        return resolveDevicePtr(plan, dev.basePtrs, bindings, tensorId);
    }

    template <class Ctx>
    static void *resolveDevicePtr(const LaunchPlan<Ctx> &plan,
        const std::vector<void *> &basePtrs,
        const TensorBindings *bindings,
        int tensorId) {
        const auto &addr = plan.memoryPlan.addrByTensor[static_cast<size_t>(tensorId)];

        if (addr.kind == TensorAddrKind::ExternalBinding) {
            return bindings ? bindings->lookup(tensorId) : nullptr;
        }

        auto *base = static_cast<uint8_t *>(basePtrs[static_cast<size_t>(addr.pool)]);
        return base + addr.offset;
    }

    template <class Ctx>
    static void uploadInputs(const LaunchPlan<Ctx> &plan, const DeviceBuffers &dev,
        const std::vector<HostTensor> &inputs,
        const TensorBindings *bindings = nullptr) {
        for (const auto &t : inputs) {
            if (!t.hostPtr || t.bytes == 0)
                continue;
            void *dst = resolveDevicePtr(plan, dev, bindings, t.tensorId);
            if (!dst)
                throw std::runtime_error("device buffer not allocated for tensor");
            std::memcpy(dst, t.hostPtr, t.bytes);
        }
    }

    template <class Ctx>
    static void downloadOutputs(const LaunchPlan<Ctx> &plan, const DeviceBuffers &dev,
        const std::vector<HostTensor> &outputs,
        const TensorBindings *bindings = nullptr) {
        for (const auto &t : outputs) {
            if (!t.hostPtr || t.bytes == 0)
                continue;
            void *src = resolveDevicePtr(plan, dev, bindings, t.tensorId);
            if (!src)
                throw std::runtime_error("device buffer not allocated for tensor");
            std::memcpy(t.hostPtr, src, t.bytes);
        }
    }

private:
    static size_t poolSize(const MemoryPlan &plan, MemoryPool pool) {
        switch (pool) {
        case MemoryPool::Persistent:
            return plan.poolBytesPersistent;
        case MemoryPool::Recyclable:
            return plan.poolBytesRecyclable;
        default:
            return 0;
        }
    }
};

} // namespace mk

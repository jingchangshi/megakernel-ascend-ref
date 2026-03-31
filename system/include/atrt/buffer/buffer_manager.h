#pragma once

#include <acl/acl.h>
#include <cstddef>
#include <cstring>
#include <cstdint>
#include <string>
#include <string_view>

#include "atrt/buffer/tensor_bindings.h"
#include "atrt/memory_planner.h"
#include "atrt/registry/tile_op.h"
#include "atrt/runtime/launch_plan.h"

namespace mk {

template <class Ctx = CbCtxBase>
class BufferManager {
public:
    explicit BufferManager(LaunchPlan<Ctx> &plan) : plan_(plan) {}

    void allocate() {
        memoryState_.reset();
        constexpr size_t kPoolCount = static_cast<size_t>(MemoryPool::Recyclable) + 1;
        memoryState_.managedBasePtrs.resize(kPoolCount, nullptr);
        memoryState_.externalPtrByTensor.resize(plan_.memoryPlan.addrByTensor.size(), nullptr);

        const size_t persistentBytes = poolSize(plan_.memoryPlan, MemoryPool::Persistent);
        const size_t recyclableBytes = poolSize(plan_.memoryPlan, MemoryPool::Recyclable);
        // memoryState_.managedBasePtrs[static_cast<size_t>(MemoryPool::Persistent)] =
        //     persistentBytes > 0 ? new uint8_t[persistentBytes] : nullptr;
        // memoryState_.managedBasePtrs[static_cast<size_t>(MemoryPool::Recyclable)] =
        //     recyclableBytes > 0 ? new uint8_t[recyclableBytes] : nullptr;
        void *Pptr, *Rptr;
        aclrtMalloc(&Pptr, persistentBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&Rptr, recyclableBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        memoryState_.managedBasePtrs[static_cast<size_t>(MemoryPool::Persistent)] = Pptr;
        memoryState_.managedBasePtrs[static_cast<size_t>(MemoryPool::Recyclable)] = Rptr;
    }

    void updateTensorAddress(std::string_view tensorName, void *devicePtr) {
        const int tensorId = plan_.tensorIdByName.at(std::string(tensorName));
        memoryState_.externalPtrByTensor[static_cast<size_t>(tensorId)] = devicePtr;
    }

    void copyToTensor(int tensorId, const void *dataPtr) {
        const size_t bytes = plan_.memoryPlan.addrByTensor.at(static_cast<size_t>(tensorId)).bytes;
        if (bytes == 0) {
            return;
        }
        // std::memcpy(resolveManagedPtr(tensorId), dataPtr, bytes);
        aclrtMemcpy(resolveManagedPtr(tensorId), bytes, dataPtr, bytes, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE);
    }

    void copyToTensor(std::string_view tensorName, const void *dataPtr) {
        const int tensorId = plan_.tensorIdByName.at(std::string(tensorName));
        copyToTensor(tensorId, dataPtr);
    }

    void copyFromTensor(int tensorId, void *dataPtr) {
        const size_t bytes = plan_.memoryPlan.addrByTensor.at(static_cast<size_t>(tensorId)).bytes;
        if (bytes == 0) {
            return;
        }
        // std::memcpy(dataPtr, resolveManagedPtr(tensorId), bytes);
        aclrtMemcpy(dataPtr, bytes, resolveManagedPtr(tensorId), bytes, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST);
    }

    void copyFromTensor(std::string_view tensorName, void *dataPtr) {
        const int tensorId = plan_.tensorIdByName.at(std::string(tensorName));
        copyFromTensor(tensorId, dataPtr);
    }

    void bindOpHandles() {
        for (size_t opId = 0; opId < plan_.opHandles.size(); ++opId) {
            auto &handle = plan_.opHandles[opId];
            const auto &io = plan_.tileOpIoByOp[opId];
            handle.clearIo();
            size_t slot = 0;
            for (int tensorId : io.inputTensorIds) {
                handle.io[slot++] = resolveDevicePtr(tensorId);
            }
            for (int tensorId : io.outputTensorIds) {
                handle.io[slot++] = resolveDevicePtr(tensorId);
            }
        }
    }

    void *devicePtr(int tensorId) const {
        return resolveDevicePtr(tensorId);
    }

    void *devicePtr(std::string_view tensorName) const {
        const int tensorId = plan_.tensorIdByName.at(std::string(tensorName));
        return resolveDevicePtr(tensorId);
    }

    void *resolveDevicePtr(int tensorId) const {
        const auto &addr = plan_.memoryPlan.addrByTensor.at(static_cast<size_t>(tensorId));
        if (addr.kind == TensorAddrKind::ExternalBinding) {
            return memoryState_.externalPtrByTensor.at(static_cast<size_t>(tensorId));
        }
        return resolveManagedPtr(tensorId);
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

    void *resolveManagedPtr(int tensorId) const {
        const auto &addr = plan_.memoryPlan.addrByTensor.at(static_cast<size_t>(tensorId));
        auto *base =
            static_cast<uint8_t *>(memoryState_.managedBasePtrs.at(static_cast<size_t>(addr.pool)));
        if (!base) {
            return nullptr;
        }
        return base + addr.offset;
    }

    LaunchPlan<Ctx> &plan_;
    TensorMemoryState memoryState_;
};

template <class Ctx>
BufferManager(LaunchPlan<Ctx> &) -> BufferManager<Ctx>;

} // namespace mk

#pragma once

#include <cstddef>
#include <cstring>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <iostream>
#include <acl/acl.h>

#include "buffer/tensor_bindings.h"
#include "memory_planner.h"
#include "launch_plan/launch_plan.h"
#include "logger.h"

namespace mk {

template <class Ctx = CbCtxBase>
class BufferManager {
public:
    explicit BufferManager(LaunchPlan<Ctx> &plan) : plan_(plan) {}

    void allocate()
    {
        memoryState_.reset();
        constexpr size_t kPoolCount = static_cast<size_t>(MemoryPool::External) + 1;
        memoryState_.managedBasePtrs.resize(kPoolCount, nullptr);
        memoryState_.externalPtrByTensor.resize(plan_.memoryPlan.addrByTensor.size(), nullptr);
        memoryState_.shmemPtrByTensor.resize(plan_.memoryPlan.addrByTensor.size(), nullptr);

        const size_t persistentBytes = poolSize(plan_.memoryPlan, MemoryPool::Persistent);
        const size_t recyclableBytes = poolSize(plan_.memoryPlan, MemoryPool::Recyclable);
        const size_t shmemPersistentBytes = poolSize(plan_.memoryPlan, MemoryPool::ShmemPersistent);
        const size_t shmemRecyclableBytes = poolSize(plan_.memoryPlan, MemoryPool::ShmemRecyclable);
        // Layout: [0, persistentReserve) per-op sync/flags;
        //         [persistentReserve, ...) shared stage workspace.
        // persistentBytes is the fixed reserve (see kShmemPersistentReserve),
        // not the sum of live sync tensors ¡ª keeps stage base stable for MTP.
        const size_t totalShmemBytes = shmemPersistentBytes + shmemRecyclableBytes;
        void *Pptr = nullptr, *Rptr = nullptr;
        if (persistentBytes) {
            MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&Pptr, persistentBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        }
        if (recyclableBytes) {
            MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&Rptr, recyclableBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        }
        if (totalShmemBytes) {
            MK_ASSERT(memoryState_.shmemBasePtr != nullptr);
            if (totalShmemBytes > memoryState_.shmemSize) {
                mk_err(
                    "[allocate]Total SHMEM bytes %d exceeds available size %d", totalShmemBytes, memoryState_.shmemSize
                );
            }
            MK_ASSERT(totalShmemBytes <= memoryState_.shmemSize);
        }

        memoryState_.shmemRecyclableBaseOffset = shmemPersistentBytes;

        memoryState_.managedBasePtrs[static_cast<size_t>(MemoryPool::Persistent)] = Pptr;
        memoryState_.managedBasePtrs[static_cast<size_t>(MemoryPool::Recyclable)] = Rptr;

        // Auto-initialize special tensors (e.g., fusion scoreboards).
        for (const auto &[tensorId, initData] : plan_.tensorInitData) {
            void *ptr = resolveManagedPtr(tensorId);
            if (ptr && !initData.empty()) {
                MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(ptr, initData.size(), initData.data(), initData.size(), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
            }
        }

        // Auto-fill External tensor addresses from LaunchPlan.externalAddrs
        for (size_t i = 0; i < memoryState_.externalPtrByTensor.size(); ++i) {
            if (plan_.memoryPlan.addrByTensor[i].pool == MemoryPool::External) {
                memoryState_.externalPtrByTensor[i] = plan_.externalAddrs[i];
            }
        }
    }

    void setShmemMemory(void *shmemBase, size_t shmemSize)
    {
        memoryState_.shmemBasePtr = shmemBase;
        memoryState_.shmemSize = shmemSize;
    }

    void updateTensorAddress(std::string_view tensorName, void *devicePtr)
    {
        const int tensorId = plan_.tensorIdByName.at(std::string(tensorName));
        const auto &addr = plan_.memoryPlan.addrByTensor.at(static_cast<size_t>(tensorId));
        if (addr.pool != MemoryPool::External) {
            throw std::runtime_error(
                "updateTensorAddress requires External tensor: " + std::string(tensorName));
        }
        memoryState_.externalPtrByTensor[static_cast<size_t>(tensorId)] = devicePtr;
    }

    void updateTensorAddress(int tensorId, void *devicePtr)
    {
        memoryState_.externalPtrByTensor[static_cast<size_t>(tensorId)] = devicePtr;
    }

    void updateShmemTensorAddress(int tensorId, void *devicePtr)
    {
        memoryState_.shmemPtrByTensor[static_cast<size_t>(tensorId)] = devicePtr;
    }

    void updateShmemTensorAddress(std::string_view tensorName, void *devicePtr)
    {
        const int tensorId = plan_.tensorIdByName.at(std::string(tensorName));
        memoryState_.shmemPtrByTensor[static_cast<size_t>(tensorId)] = devicePtr;
    }

    void copyToTensor(int tensorId, const void *dataPtr)
    {
        const auto &addr = plan_.memoryPlan.addrByTensor.at(static_cast<size_t>(tensorId));
        if (addr.pool == MemoryPool::External) {
            throw std::runtime_error(
                "copyToTensor is not allowed for External tensor id: " + std::to_string(tensorId));
        }
        const size_t bytes = addr.bytes;
        MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(resolveManagedPtr(tensorId), bytes, dataPtr, bytes, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    }

    void copyToTensor(std::string_view tensorName, const void *dataPtr)
    {
        const int tensorId = plan_.tensorIdByName.at(std::string(tensorName));
        copyToTensor(tensorId, dataPtr);
    }

    void copyFromTensor(void *dataPtr, int tensorId)
    {
        const size_t bytes = plan_.memoryPlan.addrByTensor.at(static_cast<size_t>(tensorId)).bytes;
        if (bytes == 0) {
            return;
        }
        MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(dataPtr, bytes, resolveDevicePtr(tensorId), bytes, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    }

    void copyFromTensor(void *dataPtr, std::string_view tensorName)
    {
        const int tensorId = plan_.tensorIdByName.at(std::string(tensorName));
        copyFromTensor(dataPtr, tensorId);
    }

    void bindOpHandles()
    {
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
            for (int tensorId : io.workspaceTensorIds) {
                handle.io[slot++] = resolveDevicePtr(tensorId);
            }
        }
    }


    void *devicePtr(int tensorId) const
    {
        return resolveDevicePtr(tensorId);
    }

    void *devicePtr(std::string_view tensorName) const
    {
        const int tensorId = plan_.tensorIdByName.at(std::string(tensorName));
        return resolveDevicePtr(tensorId);
    }

    void *resolveDevicePtr(int tensorId) const
    {
        const auto &addr = plan_.memoryPlan.addrByTensor.at(static_cast<size_t>(tensorId));
        if (addr.pool == MemoryPool::External) {
            return resolveExternalPtr(tensorId);
        } else if ((addr.pool == MemoryPool::Recyclable) || (addr.pool == MemoryPool::Persistent)) {
            return resolveManagedPtr(tensorId);
        } else if (addr.pool == MemoryPool::ShmemRecyclable) {
            return resolveShmemRecyclablePtr(tensorId);
        } else if (addr.pool == MemoryPool::ShmemPersistent) {
            return resolveShmemPersistentPtr(tensorId);
        }
        return nullptr;
    }

private:
    static size_t poolSize(const MemoryPlan &plan, MemoryPool pool)
    {
        switch (pool) {
        case MemoryPool::Persistent:
            return plan.poolBytesPersistent;
        case MemoryPool::Recyclable:
            return plan.poolBytesRecyclable;
        case MemoryPool::ShmemRecyclable:
            return plan.poolBytesShmemRecyclable;
        case MemoryPool::ShmemPersistent:
            return plan.poolBytesShmemPersistent;
        default:
            return 0;
        }
    }

    void *resolveManagedPtr(int tensorId) const
    {
        const auto &addr = plan_.memoryPlan.addrByTensor.at(static_cast<size_t>(tensorId));
        auto *base =
            static_cast<uint8_t *>(memoryState_.managedBasePtrs.at(static_cast<size_t>(addr.pool)));
        if (!base) {
            return nullptr;
        }
        return base + addr.offset;
    }

    void *resolveExternalPtr(int tensorId) const {
        void *ptr = memoryState_.externalPtrByTensor.at(static_cast<size_t>(tensorId));
        if (!ptr) {
            throw std::runtime_error(
                "External tensor address is not bound for tensor id: " +
                std::to_string(tensorId));
        }
        return ptr;
    }

    void *resolveShmemRecyclablePtr(int tensorId) const {
        const auto &addr = plan_.memoryPlan.addrByTensor.at(static_cast<size_t>(tensorId));
        auto *base = static_cast<uint8_t *>(memoryState_.shmemBasePtr);
        if (!base) {
            return nullptr;
        }
        return base + memoryState_.shmemRecyclableBaseOffset + addr.offset;
    }

    void *resolveShmemPersistentPtr(int tensorId) const {
        const auto &addr = plan_.memoryPlan.addrByTensor.at(static_cast<size_t>(tensorId));
        auto *base = static_cast<uint8_t *>(memoryState_.shmemBasePtr);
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

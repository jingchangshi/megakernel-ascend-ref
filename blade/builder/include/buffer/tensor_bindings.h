#pragma once

#include <cstddef>
#include <vector>

namespace mk {

struct TensorMemoryState {
    std::vector<void *> managedBasePtrs;
    std::vector<void *> externalPtrByTensor;
    void *shmemBasePtr{nullptr};
    std::vector<void *> shmemPtrByTensor;
    size_t shmemSize = 0;

    TensorMemoryState() = default;
    TensorMemoryState(const TensorMemoryState &) = delete;
    TensorMemoryState &operator=(const TensorMemoryState &) = delete;

    TensorMemoryState(TensorMemoryState &&other) noexcept
        : managedBasePtrs(std::move(other.managedBasePtrs)),
          externalPtrByTensor(std::move(other.externalPtrByTensor)),
          shmemBasePtr(other.shmemBasePtr),
          shmemPtrByTensor(std::move(other.shmemPtrByTensor)) {
        other.managedBasePtrs.clear();
        other.externalPtrByTensor.clear();
        other.shmemBasePtr = nullptr;
        other.shmemPtrByTensor.clear();
    }

    TensorMemoryState &operator=(TensorMemoryState &&other) noexcept {
        if (this != &other) {
            reset();
            managedBasePtrs = std::move(other.managedBasePtrs);
            externalPtrByTensor = std::move(other.externalPtrByTensor);
            shmemBasePtr = other.shmemBasePtr;
            shmemPtrByTensor = std::move(other.shmemPtrByTensor);
            other.managedBasePtrs.clear();
            other.externalPtrByTensor.clear();
            other.shmemBasePtr = nullptr;
            other.shmemPtrByTensor.clear();
        }
        return *this;
    }

    ~TensorMemoryState() { reset(); }

    void reset();
};

} // namespace mk

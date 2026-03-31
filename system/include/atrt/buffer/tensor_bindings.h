#pragma once

#include <cstddef>
#include <vector>

namespace mk {

struct TensorMemoryState {
    std::vector<void *> managedBasePtrs;
    std::vector<void *> externalPtrByTensor;

    TensorMemoryState() = default;
    TensorMemoryState(const TensorMemoryState &) = delete;
    TensorMemoryState &operator=(const TensorMemoryState &) = delete;

    TensorMemoryState(TensorMemoryState &&other) noexcept
        : managedBasePtrs(std::move(other.managedBasePtrs)),
          externalPtrByTensor(std::move(other.externalPtrByTensor)) {
        other.managedBasePtrs.clear();
        other.externalPtrByTensor.clear();
    }

    TensorMemoryState &operator=(TensorMemoryState &&other) noexcept {
        if (this != &other) {
            reset();
            managedBasePtrs = std::move(other.managedBasePtrs);
            externalPtrByTensor = std::move(other.externalPtrByTensor);
            other.managedBasePtrs.clear();
            other.externalPtrByTensor.clear();
        }
        return *this;
    }

    ~TensorMemoryState() { reset(); }

    void reset();
};

} // namespace mk

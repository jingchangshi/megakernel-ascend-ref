#pragma once

#include <cstddef>
#include <vector>

namespace mk {

struct ExternalTensorBinding {
    int tensorId{-1};
    void *devicePtr{nullptr};
};

struct TensorBindings {
    std::vector<void *> externalPtrByTensor;

    explicit TensorBindings(size_t tensorCount = 0)
        : externalPtrByTensor(tensorCount, nullptr) {}

    void bind(int tensorId, void *devicePtr) {
        if (tensorId < 0)
            return;
        size_t idx = static_cast<size_t>(tensorId);
        if (idx >= externalPtrByTensor.size()) {
            externalPtrByTensor.resize(idx + 1, nullptr);
        }
        externalPtrByTensor[idx] = devicePtr;
    }

    void *lookup(int tensorId) const {
        if (tensorId < 0)
            return nullptr;
        size_t idx = static_cast<size_t>(tensorId);
        if (idx >= externalPtrByTensor.size())
            return nullptr;
        return externalPtrByTensor[idx];
    }
};

} // namespace mk

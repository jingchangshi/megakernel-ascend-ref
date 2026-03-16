#pragma once

#include <cstddef>
#include <vector>

namespace mk {

struct ExternalTensorBinding {
    int tensor_id{-1};
    void *device_ptr{nullptr};
};

struct TensorBindings {
    std::vector<void *> external_ptr_by_tensor;

    explicit TensorBindings(size_t tensor_count = 0)
        : external_ptr_by_tensor(tensor_count, nullptr) {}

    void bind(int tensor_id, void *device_ptr) {
        if (tensor_id < 0)
            return;
        size_t idx = static_cast<size_t>(tensor_id);
        if (idx >= external_ptr_by_tensor.size()) {
            external_ptr_by_tensor.resize(idx + 1, nullptr);
        }
        external_ptr_by_tensor[idx] = device_ptr;
    }

    void *lookup(int tensor_id) const {
        if (tensor_id < 0)
            return nullptr;
        size_t idx = static_cast<size_t>(tensor_id);
        if (idx >= external_ptr_by_tensor.size())
            return nullptr;
        return external_ptr_by_tensor[idx];
    }
};

} // namespace mk

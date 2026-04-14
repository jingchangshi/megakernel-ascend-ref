#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "atrt/graph/graph.h"

namespace mk {

enum class TensorAddrKind : uint8_t {
    ManagedPool,
    ExternalBinding,
};

struct TensorAddr {
    TensorAddrKind kind{TensorAddrKind::ManagedPool};
    MemoryPool pool{MemoryPool::Persistent};
    size_t offset{0};
    size_t bytes{0};
};

struct MemoryPlan {
    std::vector<TensorAddr> addrByTensor; // indexed by tensor id
    size_t poolBytesPersistent{0};
    size_t poolBytesRecyclable{0};
};

MemoryPlan planMemory(const OpGraph &g, const std::vector<std::pair<int, int>> &coarseBinding);

} // namespace mk

#pragma once

#include <vector>

#include "graph/graph.h"

namespace mk {

struct TensorAddr {
    MemoryPool pool{MemoryPool::Persistent};
    size_t offset{0};
    size_t bytes{0};
};

struct MemoryPlan {
    std::vector<TensorAddr> addrByTensor; // indexed by tensor id
    size_t poolBytesPersistent{0};
    size_t poolBytesRecyclable{0};
    size_t poolBytesShmemPersistent{0};
    size_t poolBytesShmemRecyclable{0};
};

MemoryPlan planMemory(const OpGraph &g, const std::vector<std::pair<int, int>> &coarseBinding);

} // namespace mk

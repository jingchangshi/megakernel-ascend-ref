#include "atrt/memory_planner.h"

namespace mk {

MemoryPlan planMemory(const OpGraph &g) {
    MemoryPlan plan;
    plan.addrByTensor.resize(g.tensors.size());
    size_t curPersistent = 0;
    size_t curRecyclable = 0;

    for (const auto &t : g.tensors) {
        TensorAddr addr;
        addr.bytes = t.desc.bytes();
        if (t.desc.storageKind == TensorStorageKind::External) {
            addr.kind = TensorAddrKind::ExternalBinding;
            plan.addrByTensor[static_cast<size_t>(t.id)] = addr;
            continue;
        }

        addr.kind = TensorAddrKind::ManagedPool;
        addr.pool = t.desc.poolHint;

        if (addr.pool == MemoryPool::Recyclable) {
            addr.offset = curRecyclable;
            curRecyclable += addr.bytes;
        } else {
            addr.offset = curPersistent;
            curPersistent += addr.bytes;
        }
        plan.addrByTensor[static_cast<size_t>(t.id)] = addr;
    }

    plan.poolBytesPersistent = curPersistent;
    plan.poolBytesRecyclable = curRecyclable;
    return plan;
}

} // namespace mk

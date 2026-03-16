#include "atrt/memory_planner.h"

namespace mk {

MemoryPlan plan_memory(const OpGraph &g) {
    MemoryPlan plan;
    plan.addr_by_tensor.resize(g.tensors.size());
    size_t cur_persistent = 0;
    size_t cur_recyclable = 0;

    for (const auto &t : g.tensors) {
        TensorAddr addr;
        addr.bytes = t.desc.bytes();
        if (t.desc.storage_kind == TensorStorageKind::External) {
            addr.kind = TensorAddrKind::ExternalBinding;
            plan.addr_by_tensor[static_cast<size_t>(t.id)] = addr;
            continue;
        }

        addr.kind = TensorAddrKind::ManagedPool;
        addr.pool = t.desc.pool_hint;

        if (addr.pool == MemoryPool::Recyclable) {
            addr.offset = cur_recyclable;
            cur_recyclable += addr.bytes;
        } else {
            addr.offset = cur_persistent;
            cur_persistent += addr.bytes;
        }
        plan.addr_by_tensor[static_cast<size_t>(t.id)] = addr;
    }

    plan.pool_bytes_persistent = cur_persistent;
    plan.pool_bytes_recyclable = cur_recyclable;
    return plan;
}

} // namespace mk

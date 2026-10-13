#include "buffer/buffer_manager.h"

namespace mk {

void TensorMemoryState::reset() {
    // for (void *ptr : managedBasePtrs) {
    //     if (ptr != nullptr) {
    //         MK_ASSERT(ACL_ERROR_NONE == aclrtFree(ptr));
    //     }
    // }
    managedBasePtrs.clear();
    externalPtrByTensor.clear();
    // shmemBasePtr / shmemSize 不重置：setShmemMemory 的结果需跨 allocate() 保留。
    shmemPtrByTensor.clear();
    shmemRecyclableBaseOffset = 0;
}

} // namespace mk

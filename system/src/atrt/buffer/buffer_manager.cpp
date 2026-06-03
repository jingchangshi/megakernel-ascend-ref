#include "atrt/buffer/buffer_manager.h"

namespace mk {

void TensorMemoryState::reset() {
    // for (void *ptr : managedBasePtrs) {
    //     if (ptr != nullptr) {
    //         MK_ASSERT(ACL_ERROR_NONE == aclrtFree(ptr));
    //     }
    // }
    managedBasePtrs.clear();
    externalPtrByTensor.clear();
    // shmemBasePtr = nullptr; 不重置shmemBasePtr!!!
    shmemPtrByTensor.clear();
}

} // namespace mk

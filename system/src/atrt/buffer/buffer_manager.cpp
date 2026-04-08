#include "atrt/buffer/buffer_manager.h"

namespace mk {

void TensorMemoryState::reset() {
    // for (void *ptr : managedBasePtrs) {
    //     if (ptr != nullptr) {
    //         CHECK_ACL(aclrtFree(ptr));
    //     }
    // }
    managedBasePtrs.clear();
    externalPtrByTensor.clear();
}

} // namespace mk

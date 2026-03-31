#include "atrt/buffer/buffer_manager.h"

namespace mk {

void TensorMemoryState::reset() {
    for (void *ptr : managedBasePtrs) {
        // delete[] static_cast<uint8_t *>(ptr);
        aclrtFree(ptr);
    }
    managedBasePtrs.clear();
    externalPtrByTensor.clear();
}

} // namespace mk

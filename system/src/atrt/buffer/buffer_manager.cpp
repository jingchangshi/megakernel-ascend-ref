#include "atrt/buffer/buffer_manager.h"

namespace mk {

void DeviceBuffers::reset() {
    for (void *ptr : base_ptrs) {
        delete[] static_cast<uint8_t *>(ptr);
    }
    base_ptrs.clear();
}

} // namespace mk

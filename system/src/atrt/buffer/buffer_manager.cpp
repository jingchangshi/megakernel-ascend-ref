#include "atrt/buffer/buffer_manager.h"

namespace mk {

void DeviceBuffers::reset() {
    for (void *ptr : basePtrs) {
        delete[] static_cast<uint8_t *>(ptr);
    }
    basePtrs.clear();
}

} // namespace mk

#include <cstdint>
#include "blade.h"

namespace mk::operators {
    
struct AddOpArgs {
    uint64_t blockLength;
};

}

MK_DECLARE_OP(Add, 1);
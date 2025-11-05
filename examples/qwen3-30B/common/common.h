//
// Created by x00464572 on 2025/10/23.
//

#ifndef MEGAKERNEL_COMMON_H
#define MEGAKERNEL_COMMON_H
#include <vector>
#include <cstdint>
namespace Mega {
using OpsInputAddr = std::vector<void*>;
using OpsOutputAddr = std::vector<void*>;
using Result = int32_t;
enum ErrorCode : int32_t {
    MEGA_OK = 0,
    MEGA_ERROR = -1,
};

}

#endif //MEGAKERNEL_COMMON_H

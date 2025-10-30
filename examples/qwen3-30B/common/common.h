//
// Created by x00464572 on 2025/10/23.
//

#ifndef MEGAKERNEL_COMMON_H
#define MEGAKERNEL_COMMON_H
#include <vector>
namespace Mega {
using OpsInputAddr = std::vector<void*>;
using OpsOutputAddr = std::vector<void*>;
using Result = unsigned int;
}

#endif //MEGAKERNEL_COMMON_H

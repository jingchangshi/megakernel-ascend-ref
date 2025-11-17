//
// Created by x00464572 on 2025/10/23.
//

#ifndef MEGAKERNEL_COMMON_H
#define MEGAKERNEL_COMMON_H
#include <vector>
#include <cstdint>
#include <map>
#include <string>
namespace Mega {
using OpsInputAddr = std::vector<void*>;
using OpsOutputAddr = std::vector<void*>;
using Result = int32_t;

struct OpWorkSpace {
    OpsInputAddr workSpace_;
    OpsOutputAddr outputAddr_;
    OpWorkSpace (OpsInputAddr &inputAddr, OpsOutputAddr &outputAddr)
    {
        workSpace_ = inputAddr;
        outputAddr_ = outputAddr;
    }
};
using LayerWorkSpace = std::map<std::string, OpWorkSpace>;
using GroupWorkSpace = std::map<uint32_t, LayerWorkSpace>;

enum ErrorCode : int32_t {
    MEGA_OK = 0,
    MEGA_ERROR = -1,
};



}

#endif //MEGAKERNEL_COMMON_H

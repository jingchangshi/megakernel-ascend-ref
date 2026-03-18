#pragma once
#include <acl/acl.h>
#include <string>
#include <cstring>
#include <vector>

#include "atrt/runtime/launch_plan.h"
using OpHandle = mk::OpHandle;

typedef int (*TileCallback)(void* cbCtx, int opCode, const std::vector<int> &tileIds, int tileCnt);

#ifdef __cplusplus
extern "C"{
#endif

// struct OpHandle{
//     char kernel_name[256];
//     char obj_name[256];
//     void *args;
//     size_t args_size;
//     int type; //0:cube, 1:vec, 2:mix
//     OpHandle(std::string kName, std::string oName, void *argPtr, size_t arg_size, int typeIn) : args(argPtr), args_size(arg_size), type(typeIn) {
//         memcpy(kernel_name, kName.c_str(),  kName.length() + 1);
//         memcpy(obj_name, oName.c_str(),  oName.length() + 1);
//     }
// };

/*
 * oh[opLen]：tile op数组
 * blockDim：aicore使用数量
 * aicpuBlockDim：aicpu调度器使用cpu数量
 * aicpuStream：megakernel执行流
 * cb：动态链接库路径，包含cbFunc作为回调函数名
 * cbCtx：传给cbFunc的参数
 */
//__attribute__((visibility("default"))) int aclrtLaunchMega(OpHandle oh[], size_t opLen,
//                    uint32_t blockDim, uint32_t aicpuBlockDim,
//                    aclrtStream aicpuStream, const std::string &cb, void *cbCtx, size_t cbCtxSize,
//                    uint32_t flags);
__attribute__((visibility("default"))) int aclrtLaunchMega(OpHandle oh[], size_t opLen,
                   uint32_t blockDim, uint32_t aicpuBlockDim,
                   aclrtStream aicpuStream, const std::string &cb, void *cbCtx, size_t cbCtxSize,
                    uint32_t flags);

__attribute__((visibility("default"))) int aclrtLaunchMegaTask(aclrtStream aicpuStream, void *data);

#ifdef __cplusplus
};
#endif

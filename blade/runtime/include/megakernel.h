#pragma once
#include <acl/acl.h>
#include <string>
#include <cstring>
#include <vector>

#include "launch_plan/launch_plan.h"
using OpHandle = mk::OpHandle;

typedef int (*TileCallback)(void* cbCtx, int opCode, const std::vector<int> &tileIds, int tileCnt);

#ifdef __cplusplus
extern "C"{
#endif

/*
 * oh[opLen]：tile op数组
 * blockDim：aicore使用数量
 * aicpuBlockDim：aicpu调度器使用cpu数量
 * aicpuStream：megakernel执行流
 * cb：动态链接库路径，包含cbFunc作为回调函数名
 * cbCtx：传给cbFunc的参数
 */
__attribute__((visibility("default"))) int aclrtLaunchMega(OpHandle oh[], size_t opLen,
                   uint32_t blockDim, uint32_t aicpuBlockDim,
                   aclrtStream aicpuStream, const std::string &cb, void *cbCtx, size_t cbCtxSize,
                    uint32_t flags, bool refreshCtx = false);

__attribute__((visibility("default"))) int aclrtLaunchMegaTask(aclrtStream aicpuStream, void *data);

#ifdef __cplusplus
};
#endif

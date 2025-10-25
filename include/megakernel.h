#pragma once
#include <acl/acl.h>
#include <string>
#ifdef __cplusplus
extern "C"{
#endif

struct OpHandle{
    const char *kernel_name;
    const char *obj_name;
    void *args;
    size_t args_size;
    int type; //0:cube, 1:vec, 2:mix
};
typedef int (*TileCallback)(void *cbCtx, int opCode, int tileId, int tileCnt);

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
                    uint32_t flags, uint64_t &timeS);

__attribute__((visibility("default"))) int aclrtLaunchMegaTask(aclrtStream aicpuStream, void *data);

#ifdef __cplusplus
};
#endif

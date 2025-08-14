#pragma once
#include <acl/acl.h>
#ifdef __cplusplus
extern "C"{
#endif

struct OpHandle{
    void *tmp;
};
typedef int (*TileCallback)(void *cbCtx, int opCode, int tileId, int tileCnt);

__attribute__((visibility("default"))) int aclrtLaunchMega(OpHandle oh[], size_t opLen,
                    uint32_t blockDim, uint32_t aicpuBlockDim,
                    aclrtStream aicpuStream, TileCallback cb, void *cbCtx);

#ifdef __cplusplus
};
#endif
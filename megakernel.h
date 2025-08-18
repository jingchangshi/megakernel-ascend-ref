#pragma once
#include <acl/acl.h>
#include <string>
#ifdef __cplusplus
extern "C"{
#endif

struct OpHandle{
    const char *kernel_name;
    void *args;
    size_t args_size;
};
typedef int (*TileCallback)(void *cbCtx, int opCode, int tileId, int tileCnt);

__attribute__((visibility("default"))) int aclrtLaunchMega(OpHandle oh[], size_t opLen,
                    uint32_t blockDim, uint32_t aicpuBlockDim,
                    aclrtStream aicpuStream, const std::string &cb, void *cbCtx);

#ifdef __cplusplus
};
#endif
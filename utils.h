#pragma once

#ifndef __CCE_AICORE__
#define __gm__
#endif

#define MEGA_MAX_AIC_CTX_SIZE (2UL<<20)
#define DFX_AIV_FLAG (1<<16)
#define DFX_AIC_FLAG (2<<16)
#define DFX_STS_MASK 0xffff
enum AicDfxSts{
    STAGE_INIT = 0,
    STAGE_START,
    STAGE_AICPU_HS,
    STAGE_READY,
};
struct __attribute__((aligned(64))) AicLocal{
    uint16_t blockID;
    uint16_t coreID;
    uint16_t subBlockID;
    uint16_t globalBlockID;
    volatile uint32_t dfxSts; //for dfx and handshake
    uint64_t _tmp;
};
struct OpCtx{
    void *addr;
    uint32_t args_offset;
    char _end_pos[0];
};
struct AicCtx{
    __gm__ struct AicLocal* local;
    size_t cbHash;
    uint16_t opLen;
    uint16_t blockDim;
    uint16_t aicCnt, aivCnt;
    uint16_t devId;
    struct OpCtx opCtx[0];
};

#ifndef __CCE_AICORE__
#include <stdint.h>
#include <execinfo.h>
#include <stddef.h>

#define BUILD_BUG_ON(condition) ((void)sizeof(char[1 - 2 * !!(condition)]))
#define likely(x) __builtin_expect(!!(x), 1)
#define unlikely(x) __builtin_expect(!!(x), 0)
#define UNUSED(x) ((void)(x))
#define ALIGN_DOWN(val, align)                                                 \
  (decltype(val))((val) & (~((decltype(val))((align)-1))))
#define ALIGN_UP(val, align)                                                   \
  ALIGN_DOWN(((val) + ((decltype(val))(align)-1)), align)

#define p_err_assert(b, fmt, ...)                                              \
  {                                                                            \
    if (unlikely(!(b))) {                                                      \
      fflush(stdout);                                                          \
      fprintf(stderr, "MEGA Error " " %s:%d " fmt "\n",          \
               __FILE__, __LINE__, ##__VA_ARGS__);         \
      abort();                                                                 \
    }                                                                          \
  }

#define p_assert(b) p_err_assert(b, "")

struct CbLoadArgs{
    char kernelName[32];
    char soName[32];
    size_t hash;
    size_t bufSize;
    char soBuf[0];
};

struct AicpuCtxArgs{
    char kernelName[32];
    char soName[32];
    void *cbData;
    int32_t aicpuDim;
    AicCtx *ctx;
};

#endif
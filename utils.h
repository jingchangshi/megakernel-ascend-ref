#pragma once

#ifndef __CCE_AICORE__
#define __gm__
#endif

#define MEGA_MAX_AIC_CTX_SIZE (2UL<<20)
enum AicDfsSts{
    STAGE_INIT = 0,
    STAGE_START,
};
struct AicLocal{
    uint32_t dfsSts;
};
struct OpCtx{
    void *addr;
    uint32_t args_offset;
    char _end_pos[0];
};
struct AicCtx{
    __gm__ struct AicLocal* local;
    uint32_t opLen;
    uint32_t cbId;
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
      fprintf(stderr, "MEGA" " %s:%d " fmt "\n",          \
               __FILE__, __LINE__, ##__VA_ARGS__);         \
      abort();                                                                 \
    }                                                                          \
  }

#define p_assert(b) p_err_assert(b, "")

struct CbLoadArgs{
    char kernelName[32];
    char soName[32];
    char cbName[32];
    size_t bufSize;
    char soBuf[0];
};

#endif
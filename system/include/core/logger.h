/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 */

#ifndef MK_LOGGER_H
#define MK_LOGGER_H

#include <time.h>
#include <cstdio>
extern FILE *g_logfp;

#define TM_STR_LEN 30
static inline void get_now_time_str(char ts[TM_STR_LEN])
{
    time_t now_time;
    time(&now_time);
    ctime_r(&now_time, ts);
    for (int i = 0; i < TM_STR_LEN; i++)
        if (ts[i] == '\n')
            ts[i] = '\0';
}

#ifdef p_err_assert
#undef p_err_assert
#endif
#define p_err_assert(b, fmt, ...)                           \
    {                                                       \
        if (unlikely(!(b))) {                               \
            if (g_logfp) {                                  \
                char ts[TM_STR_LEN] = "";                   \
                get_now_time_str(ts);                       \
                fprintf(g_logfp,                            \
                    "PK Error %s  "                         \
                    " %s:%d " fmt "\n",                     \
                    ts, __FILE__, __LINE__, ##__VA_ARGS__); \
                fflush(g_logfp);                            \
            }                                               \
            abort();                                        \
        }                                                   \
    }

#ifdef p_assert
#undef p_assert
#endif

#define p_assert(b) p_err_assert(b, "")
#define p_info(fmt, ...)
#define p_debug(fmt, ...)                               \
    {                                                   \
        if (g_logfp) {                                  \
            char ts[TM_STR_LEN];                        \
            get_now_time_str(ts);                       \
            fprintf(g_logfp,                            \
                "PK debug %s  "                         \
                "%s:%d     " fmt "\n",                  \
                ts, __FILE__, __LINE__, ##__VA_ARGS__); \
            fflush(g_logfp);                            \
        }                                               \
    }
#define p_err(fmt, ...)                                                                       \
    {                                                                                         \
        if (g_logfp)                                                                          \
            fprintf(g_logfp, "PK Error %s:%d  " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    }

#endif // MK_LOGGER_H
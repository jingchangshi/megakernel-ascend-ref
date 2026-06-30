/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 */

#ifndef MK_UTIL_LOGGER_H
#define MK_UTIL_LOGGER_H

/*
 * Unified logger for both host (atrt) and device (AICore) side.
 *
 * Host side:  uses fprintf/printf, writes to file or screen.
 * Device side: uses AscendC::printf() which prints to host stdout.
 *
 * Log path is controlled by environment variable MK_LOG_PATH.
 * If MK_LOG_PATH is set:
 *   - Host logs are written to that file via g_logfp.
 *   - stdout is also redirected to that file via freopen,
 *     so AscendC::printf() output from device side is captured too.
 * If not set, all logs are printed to screen (stdout/stderr).
 */

// #ifdef __CCE_AICORE__
// /* ======================== Device side (AICore) ======================== */

// #define mk_info(fmt, ...)  AscendC::printf("[MK_INFO] " fmt "\n", ##__VA_ARGS__)
// #define mk_debug(fmt, ...) AscendC::printf("[MK_DEBUG] " fmt "\n", ##__VA_ARGS__)
// #define mk_err(fmt, ...)   AscendC::printf("[MK_ERROR] " fmt "\n", ##__VA_ARGS__)

// #else
/* ======================== Host side (atrt/core) ======================== */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

inline FILE* &mk_logfp() { static FILE* fp = nullptr; return fp; }
#define g_logfp (mk_logfp())

#define MK_TM_STR_LEN 30

static inline void mk_get_now_time_str(char ts[MK_TM_STR_LEN])
{
    time_t now_time;
    time(&now_time);
    ctime_r(&now_time, ts);
    for (int i = 0; i < MK_TM_STR_LEN; i++)
        if (ts[i] == '\n')
            ts[i] = '\0';
}

static inline void mk_logger_init_with_path(const char *log_path)
{
    if (g_logfp) return;
    if (log_path && log_path[0] != '\0') {
        g_logfp = fopen(log_path, "a+");
    }
}

static inline void mk_logger_init()
{
    if (g_logfp) return;
    const char *log_path = getenv("MK_LOG_PATH");
    if (log_path && log_path[0] != '\0') {
        g_logfp = fopen(log_path, "a+");
        if (g_logfp) {
            auto _ret = freopen(log_path, "a+", stdout); (void)_ret;
        }
    }
}

static inline void mk_logger_close()
{
    if (g_logfp) {
        fflush(g_logfp);
        fclose(g_logfp);
        g_logfp = nullptr;
    }
}

#ifndef unlikely
#define unlikely(x) (__builtin_expect(!!(x), 0))
#endif

#ifdef DEBUG_ENABLE

#define mk_info(fmt, ...)                                                    \
    do {                                                                     \
        if (g_logfp) {                                                       \
            char ts[MK_TM_STR_LEN];                                          \
            mk_get_now_time_str(ts);                                         \
            fprintf(g_logfp, "[MK_INFO] %s %s:%d " fmt "\n",                 \
                ts, __FILE__, __LINE__, ##__VA_ARGS__);                      \
            fflush(g_logfp);                                                 \
        } else {                                                             \
            printf("[MK_INFO] %s:%d " fmt "\n",                              \
                __FILE__, __LINE__, ##__VA_ARGS__);                          \
            fflush(stdout);                                                  \
        }                                                                    \
    } while (0)

#define mk_debug(fmt, ...)                                                   \
    do {                                                                     \
        if (g_logfp) {                                                       \
            char ts[MK_TM_STR_LEN];                                          \
            mk_get_now_time_str(ts);                                         \
            fprintf(g_logfp, "[MK_DEBUG] %s %s:%d " fmt "\n",                \
                ts, __FILE__, __LINE__, ##__VA_ARGS__);                      \
            fflush(g_logfp);                                                 \
        } else {                                                             \
            printf("[MK_DEBUG] %s:%d " fmt "\n",                             \
                __FILE__, __LINE__, ##__VA_ARGS__);                          \
            fflush(stdout);                                                  \
        }                                                                    \
    } while (0)

#else

#define mk_info(fmt, ...)
#define mk_debug(fmt, ...)

#endif

#define mk_err(fmt, ...)                                                     \
    do {                                                                     \
        if (g_logfp) {                                                       \
            fprintf(g_logfp, "[MK_ERROR] %s:%d " fmt "\n",                   \
                __FILE__, __LINE__, ##__VA_ARGS__);                          \
            fflush(g_logfp);                                                 \
        } else {                                                             \
            fprintf(stderr, "[MK_ERROR] %s:%d " fmt "\n",                    \
                __FILE__, __LINE__, ##__VA_ARGS__);                          \
            fflush(stderr);                                                  \
        }                                                                    \
    } while (0)

// #endif /* __CCE_AICORE__ */

/* Include error_code.h for MK_ERR_ASSERT/MK_ASSERT/MK_ERR_RETURN macros.
 * Circular include is safe: error_code.h includes logger.h, but MK_UTIL_LOGGER_H
 * is already defined at this point so the include is a no-op. */
#include "error_code.h"

#endif /* MK_UTIL_LOGGER_H */

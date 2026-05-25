/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 */

#ifndef MK_UTIL_ERROR_CODE_H
#define MK_UTIL_ERROR_CODE_H

#include <cstdint>
#include "util/logger.h"

#ifndef unlikely
#define unlikely(x) (x)
#endif

namespace mk {

enum class MErrorCode : int32_t {
    SUCCESS = 0,

    // General errors (1xxx)
    ERR_UNKNOWN = -1001,
    ERR_INVALID_PARAM = -1002,
    ERR_INVALID_HANDLE = -1003,
    ERR_NOT_SUPPORTED = -1004,
    ERR_TIMEOUT = -1005,
    ERR_BUSY = -1006,

    // Device errors (2xxx)
    ERR_DEVICE_ERROR = -2001,
    ERR_DEVICE_NOT_READY = -2002,
    ERR_DEVICE_OUT_OF_MEMORY = -2003,

    // Memory errors (3xxx)
    ERR_MEM_ALLOC_FAILED = -3001,
    ERR_MEM_COPY_FAILED = -3002,
    ERR_MEM_FREE_FAILED = -3003,
    ERR_MEM_INVALID_PTR = -3004,

    // Kernel errors (4xxx)
    ERR_KERNEL_NOT_FOUND = -4001,
    ERR_KERNEL_LOAD_FAILED = -4002,
    ERR_KERNEL_LAUNCH_FAILED = -4003,
    ERR_KERNEL_EXEC_FAILED = -4004,

    // AICPU/AICore errors (5xxx)
    ERR_AICPU_INIT_FAILED = -5001,
    ERR_AICPU_LAUNCH_FAILED = -5002,
    ERR_AICORE_INIT_FAILED = -5003,
    ERR_AICORE_LAUNCH_FAILED = -5004,

    // Graph/Op errors (6xxx)
    ERR_GRAPH_BUILD_FAILED = -6001,
    ERR_GRAPH_OPTIMIZE_FAILED = -6002,
    ERR_OP_NOT_FOUND = -6003,
    ERR_OP_REG_FAILED = -6004,

    // Callback errors (7xxx)
    ERR_CB_LOAD_FAILED = -7001,
    ERR_CB_NOT_FOUND = -7002,
    ERR_CB_EXEC_FAILED = -7003,

    // Config errors (8xxx)
    ERR_CONFIG_INVALID = -8001,
    ERR_CONFIG_NOT_FOUND = -8002,

    // File/IO errors (9xxx)
    ERR_FILE_OPEN_FAILED = -9001,
    ERR_FILE_READ_FAILED = -9002,
    ERR_FILE_WRITE_FAILED = -9003,

    // AICore device kernel errors (10xxx)
    ERR_DEV_TILING_MISMATCH = -10001,
    ERR_DEV_IO_INVALID = -10002,
    ERR_DEV_ADDR_INVALID = -10003,
    ERR_DEV_COMPUTE_FAILED = -10004,
};

inline const char* error_string(MErrorCode err) {
    switch (err) {
        case MErrorCode::SUCCESS:                  return "Success";
        case MErrorCode::ERR_UNKNOWN:              return "Unknown error";
        case MErrorCode::ERR_INVALID_PARAM:        return "Invalid parameter";
        case MErrorCode::ERR_INVALID_HANDLE:       return "Invalid handle";
        case MErrorCode::ERR_NOT_SUPPORTED:        return "Operation not supported";
        case MErrorCode::ERR_TIMEOUT:              return "Operation timeout";
        case MErrorCode::ERR_BUSY:                 return "Device or resource busy";
        case MErrorCode::ERR_DEVICE_ERROR:         return "Device error";
        case MErrorCode::ERR_DEVICE_NOT_READY:     return "Device not ready";
        case MErrorCode::ERR_DEVICE_OUT_OF_MEMORY: return "Device out of memory";
        case MErrorCode::ERR_MEM_ALLOC_FAILED:     return "Memory allocation failed";
        case MErrorCode::ERR_MEM_COPY_FAILED:      return "Memory copy failed";
        case MErrorCode::ERR_MEM_FREE_FAILED:      return "Memory free failed";
        case MErrorCode::ERR_MEM_INVALID_PTR:      return "Invalid memory pointer";
        case MErrorCode::ERR_KERNEL_NOT_FOUND:     return "Kernel not found";
        case MErrorCode::ERR_KERNEL_LOAD_FAILED:   return "Kernel load failed";
        case MErrorCode::ERR_KERNEL_LAUNCH_FAILED: return "Kernel launch failed";
        case MErrorCode::ERR_KERNEL_EXEC_FAILED:   return "Kernel execution failed";
        case MErrorCode::ERR_AICPU_INIT_FAILED:    return "AICPU initialization failed";
        case MErrorCode::ERR_AICPU_LAUNCH_FAILED:  return "AICPU launch failed";
        case MErrorCode::ERR_AICORE_INIT_FAILED:   return "AICore initialization failed";
        case MErrorCode::ERR_AICORE_LAUNCH_FAILED:  return "AICore launch failed";
        case MErrorCode::ERR_GRAPH_BUILD_FAILED:   return "Graph build failed";
        case MErrorCode::ERR_GRAPH_OPTIMIZE_FAILED: return "Graph optimize failed";
        case MErrorCode::ERR_OP_NOT_FOUND:         return "Operator not found";
        case MErrorCode::ERR_OP_REG_FAILED:        return "Operator registration failed";
        case MErrorCode::ERR_CB_LOAD_FAILED:       return "Callback library load failed";
        case MErrorCode::ERR_CB_NOT_FOUND:         return "Callback function not found";
        case MErrorCode::ERR_CB_EXEC_FAILED:       return "Callback execution failed";
        case MErrorCode::ERR_CONFIG_INVALID:       return "Invalid configuration";
        case MErrorCode::ERR_CONFIG_NOT_FOUND:     return "Configuration not found";
        case MErrorCode::ERR_FILE_OPEN_FAILED:     return "Failed to open file";
        case MErrorCode::ERR_FILE_READ_FAILED:     return "Failed to read file";
        case MErrorCode::ERR_FILE_WRITE_FAILED:    return "Failed to write file";
        case MErrorCode::ERR_DEV_TILING_MISMATCH:  return "Device tiling mismatch";
        case MErrorCode::ERR_DEV_IO_INVALID:       return "Device IO invalid";
        case MErrorCode::ERR_DEV_ADDR_INVALID:     return "Device address invalid";
        case MErrorCode::ERR_DEV_COMPUTE_FAILED:   return "Device compute failed";
        default:                                   return "Unknown error code";
    }
}

inline MErrorCode acl_error_to_mk_error(int aclErr) {
    switch (aclErr) {
        case 0:      return MErrorCode::SUCCESS;
        case 100001: return MErrorCode::ERR_INVALID_PARAM;
        case 100002: return MErrorCode::ERR_NOT_SUPPORTED;
        case 100003: return MErrorCode::ERR_MEM_ALLOC_FAILED;
        case 100004: return MErrorCode::ERR_DEVICE_OUT_OF_MEMORY;
        case 100005: return MErrorCode::ERR_FILE_OPEN_FAILED;
        case 100006: return MErrorCode::ERR_FILE_READ_FAILED;
        case 100007: return MErrorCode::ERR_FILE_WRITE_FAILED;
        case 100008: return MErrorCode::ERR_TIMEOUT;
        case 100009: return MErrorCode::ERR_BUSY;
        case 100010: return MErrorCode::ERR_DEVICE_NOT_READY;
        default:     return MErrorCode::ERR_UNKNOWN;
    }
}

}  // namespace mk

/* ======================== Check macros ======================== */

#ifdef __CCE_AICORE__

/*
 * MK_ERR_ASSERT (CCEC): CCEC compiler cannot use fprintf/abort/AscendC in host code.
 * Just halt with __builtin_trap(). Device kernel code should use AscendC::printf directly.
 */
#define MK_ERR_ASSERT(b, fmt, ...)                  \
    do {                                            \
        if (!(b)) {                                 \
            __builtin_trap();                       \
        }                                           \
    } while (0)

#else

/*
 * MK_ERR_ASSERT (GCC): Full logging with timestamp + abort.
 */
#define MK_ERR_ASSERT(b, fmt, ...)                                           \
    do {                                                                     \
        if (unlikely(!(b))) {                                                \
            if (g_logfp) {                                                   \
                char ts[MK_TM_STR_LEN] = "";                                 \
                mk_get_now_time_str(ts);                                     \
                fprintf(g_logfp, "[MK_ASSERT] %s %s:%d " fmt "\n",          \
                    ts, __FILE__, __LINE__, ##__VA_ARGS__);                  \
                fflush(g_logfp);                                             \
            } else {                                                         \
                fprintf(stderr, "[MK_ASSERT] %s:%d " fmt "\n",              \
                    __FILE__, __LINE__, ##__VA_ARGS__);                      \
            }                                                                \
            abort();                                                         \
        }                                                                    \
    } while (0)

#endif /* __CCE_AICORE__ */

#define MK_ASSERT(b) MK_ERR_ASSERT(b, "")

/*
 * MK_ERR_RETURN: Check condition, log error and return errCode on failure.
 *
 * Usage 1 - validate expression:
 *   MK_ERR_RETURN(result.opId >= 0, mk::MErrorCode::ERR_GRAPH_BUILD_FAILED, "op register");
 *
 * Usage 2 - propagate error code:
 *   auto err = buildGraph();
 *   MK_ERR_RETURN(err == mk::MErrorCode::SUCCESS, err, "buildGraph");
 */
#define MK_ERR_RETURN(cond, errCode, msg)                                     \
    do {                                                                      \
        if (!(cond)) {                                                        \
            mk_err(msg " failed, error code: %d",                            \
                static_cast<int32_t>(errCode));                               \
            return errCode;                                                   \
        }                                                                     \
    } while (0)

#endif /* MK_UTIL_ERROR_CODE_H */

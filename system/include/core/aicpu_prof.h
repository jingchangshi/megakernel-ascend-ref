/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 */

#ifndef AICPU_PROF_H
#define AICPU_PROF_H

#include "string.h"
#include "tracer.h"
#ifdef __cplusplus
extern "C"{
#endif

#define PROFILE_SPACE (100UL<<20)     // 每个AICPU申请10M空间存储profile数据
#define MAX_EVENT_NUMS 100000         // 每核最多纪录10000个profile数据
#define MAX_CPU_DIM 6                // 最多配置6个aicpu
#define LONG_STRIPE 8

struct trace_event {
    char phase;
    char cat[31];
    char name[32];
    int32_t pid;
    int32_t tid;
    uint64_t ts;
    uint64_t dur;
};

typedef enum{
    LOG_LEVEL_0 = 0, // prepare, firstcb, work
    LOG_LEVEL_1 = 1, // in work: checkComplete, doLaunch（对应上发和下发通路）
    LOG_LEVEL_2 = 2, // in checkComplete and doLaunch: readCond, getTask, writeTask, updateDMB
    LOG_LEVEL_3 = 3, // in checkComplete: callback
    LOG_LEVEL_4 = 4, // in callback: updateScoreboard, tileLaunch
    LOG_LEVEL_5 = 5  // in callback: updateScoreboard, tileLaunch
} profile_level_t;

// enum{
//     prepare          = 1u << 0,
//     firstCB          = 1u << 1,
//     work             = 1u << 2,
//     checkComplete    = 1u << 3,
//     doLaunch         = 1u << 4,
//     readCond         = 1u << 5,
//     getTask          = 1u << 6,
//     writeTask        = 1u << 7,
//     updateDMB        = 1u << 8,
//     updateScoreboard = 1u << 9,
//     launchTile       = 1u << 10
// };

extern void *g_profile_base;
extern unsigned long int g_cur_event_id[MAX_CPU_DIM * LONG_STRIPE];
extern int g_cpu_dim;

int profile_init(int cpu_dim);
STATIC_INLINE void profile_record(uint64_t offset, const char phase, const char *cat, const char *name, int32_t pid, int32_t tid, uint64_t ts, uint64_t dur);
void profile_dump(int cpuid);

STATIC_INLINE void profile_record(uint64_t offset, const char phase, const char *cat, const char *name, int32_t pid, int32_t tid, uint64_t ts, uint64_t dur)
{
    if (offset >= PROFILE_SPACE * g_cpu_dim) {
        return;
        //p_debug("profile_record offset %d space %d event %s %s pid %d tid %d\n", offset, PROFILE_SPACE * g_cpu_dim, cat, name, pid, tid);
    }
//    p_assert(offset < PROFILE_SPACE * g_cpu_dim);
    struct trace_event *te = (struct trace_event *)((char *)g_profile_base + offset);
    te->phase = phase;
    strcpy(te->cat, cat);
    strcpy(te->name, name);
    te->pid = pid;
    te->tid = tid;
    te->ts = ts;
    te->dur = dur;
}

#ifndef PROFILE_FILTER_LEVEL
    #define PROFILE_FILTER_LEVEL 0
#endif

#ifdef ENABLE_PROFILE

#define INIT_PROFILE(cpudim) \
    MK_ASSERT(0 == profile_init(cpudim));

#define PROFILE_BEGIN_L(EVENT_ID, LEVEL) \
    uint64_t tpBegin##EVENT_ID; \
    if (LEVEL <= PROFILE_FILTER_LEVEL) { \
        TRACE_BEGIN(EVENT_ID) \
    }

#define PROFILE_END_L(EVENT_ID, LEVEL, cpuid) \
    uint64_t tpEnd##EVENT_ID; \
    if (LEVEL <= PROFILE_FILTER_LEVEL) { \
        TRACE_END(EVENT_ID) \
        profile_record((PROFILE_SPACE * cpuid) + (g_cur_event_id[cpuid * LONG_STRIPE] * sizeof(struct trace_event)), \
            'X', "aicpu_op", #EVENT_ID, 1234, cpuid, \
            rdtsc_elapsed_ns(0, tpBegin##EVENT_ID), rdtsc_elapsed_ns(tpBegin##EVENT_ID, tpEnd##EVENT_ID)); \
        g_cur_event_id[cpuid * LONG_STRIPE]++; \
    }

#define PROFILE_BEGIN(EVENT_ID) PROFILE_BEGIN_L(EVENT_ID, LOG_LEVEL_0)
#define PROFILE_END(EVENT_ID, cpuid) PROFILE_END_L(EVENT_ID, LOG_LEVEL_0, cpuid)

#define PROFILE_DUMP(cpuid) \
profile_dump(cpuid);

#else

#define INIT_PROFILE(cpudim)
#define PROFILE_BEGIN(EVENT_ID)
#define PROFILE_END(EVENT_ID, cpuid)
#define PROFILE_BEGIN_L(EVENT_ID, LEVEL)
#define PROFILE_END_L(EVENT_ID, LEVEL, cpuid)
#define PROFILE_DUMP(cpuid)

#endif // ENABLE_PROFILE

#ifdef __cplusplus
};
#endif

#endif  // AICPU_PROF_H
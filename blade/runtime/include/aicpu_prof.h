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
    uint64_t graph_id;  /* 0 = legacy/unset; >0 = graph identity from aclrtLaunchMegaWithGraphId */
};

#define PROFILE_EVENTS_PER_CPU (PROFILE_SPACE / sizeof(struct trace_event))

typedef enum{
    LOG_LEVEL_0 = 0, // reserved: AICPU detail disabled, AICore profiling remains independent
    LOG_LEVEL_1 = 1, // per-forward skeleton: prepare, firstCB, work, quitLoop
    LOG_LEVEL_2 = 2, // scheduler detail: checkComplete, doLaunch, readCond, getTask, writeTask
    LOG_LEVEL_3 = 3, // dispatched-task handling
    LOG_LEVEL_4 = 4, // reserved for finer-grained AICPU events
    LOG_LEVEL_5 = 5  // reserved for finer-grained AICPU events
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
extern bool g_profile_enabled;
extern int g_profile_filter_level;
/* Per-thread current graph identity. Set by SET_PROFILE_GRAPH_ID() before
 * PROFILE_BEGIN/END within a launch scope so every recorded event carries the
 * graph that produced it. 0 = legacy/unset (target model by convention).
 * Thread-local because each AICPU scheduler thread services one launch at a
 * time and draft/target may run on different threads in future. */
extern thread_local uint64_t g_current_graph_id;

int profile_init(int cpu_dim, bool enabled, int filter_level);
STATIC_INLINE void profile_record(uint64_t offset, const char phase, const char *cat, const char *name, int32_t pid, int32_t tid, uint64_t ts, uint64_t dur, uint64_t graph_id);
void profile_dump(int cpuid);

STATIC_INLINE void profile_record(uint64_t offset, const char phase, const char *cat, const char *name, int32_t pid, int32_t tid, uint64_t ts, uint64_t dur, uint64_t graph_id)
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
    te->graph_id = graph_id;
}

#define INIT_PROFILE(cpudim, enabled, filter_level) \
    MK_ASSERT(0 == profile_init(cpudim, enabled, filter_level));

/* Set the current graph identity for all subsequent PROFILE_BEGIN/END events
 * on this thread. Call this once per launch scope, before any PROFILE_BEGIN.
 *   graphId  graph identity from aclrtLaunchMegaWithGraphId (0 = legacy/unset)
 * Convention: target model uses graphId=1, draft/MTP uses graphId=2.
 * Pass 0 to reset (legacy behavior — events tagged graph_id=0). */
#define SET_PROFILE_GRAPH_ID(graphId) \
    g_current_graph_id = (graphId);

#define PROFILE_BEGIN_L(EVENT_ID, LEVEL) \
    uint64_t tpBegin##EVENT_ID = 0; \
    if (unlikely(g_profile_enabled)) { \
        if (LEVEL <= g_profile_filter_level) { \
            TRACE_BEGIN(EVENT_ID) \
        } \
    }

#define PROFILE_END_L(EVENT_ID, LEVEL, cpuid) \
    uint64_t tpEnd##EVENT_ID = 0; \
    if (unlikely(g_profile_enabled)) { \
        if (LEVEL <= g_profile_filter_level) { \
            TRACE_END(EVENT_ID) \
            unsigned long int *eventId = &g_cur_event_id[(cpuid) * LONG_STRIPE]; \
            if (*eventId < PROFILE_EVENTS_PER_CPU) { \
                profile_record((PROFILE_SPACE * (cpuid)) + (*eventId * sizeof(struct trace_event)), \
                    'X', "aicpu_op", #EVENT_ID, 1234, cpuid, \
                    rdtsc_elapsed_ns(0, tpBegin##EVENT_ID), rdtsc_elapsed_ns(tpBegin##EVENT_ID, tpEnd##EVENT_ID), \
                    g_current_graph_id); \
                ++(*eventId); \
            } \
        } \
    }

#define PROFILE_BEGIN(EVENT_ID) PROFILE_BEGIN_L(EVENT_ID, LOG_LEVEL_0)
#define PROFILE_END(EVENT_ID, cpuid) PROFILE_END_L(EVENT_ID, LOG_LEVEL_0, cpuid)

#define PROFILE_DUMP(cpuid) \
if (unlikely(g_profile_enabled)) { profile_dump(cpuid); }

#ifdef __cplusplus
};
#endif

#endif  // AICPU_PROF_H

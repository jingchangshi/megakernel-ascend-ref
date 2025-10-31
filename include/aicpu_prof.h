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

#define PROFILE_SPACE (10UL<<20)     // 每个AICPU申请10M空间存储profile数据
#define MAX_EVENT_NUMS 10000         // 每核最多纪录10000个profile数据
#define MAX_CPU_DIM 6                // 最多配置6个aicpu

struct trace_event {
    char phase;
    char cat[31];
    char name[32];
    int32_t pid;
    int32_t tid;
    uint64_t ts;
    uint64_t dur;
};


extern void *g_profile_base;
extern int g_cur_event_id[MAX_CPU_DIM];
extern int g_cpu_dim;

STATIC_INLINE int profile_init(int cpu_dim);
STATIC_INLINE void profile_record(uint64_t offset, const char phase, const char *cat, const char *name, int32_t pid, int32_t tid, uint64_t ts, uint64_t dur);
STATIC_INLINE void profile_dump(int cpuid);


STATIC_INLINE int profile_init(int cpu_dim)
{
    p_assert(0 == rdtsc_init());
    
    g_profile_base = malloc(PROFILE_SPACE * cpu_dim);
    p_assert(g_profile_base != nullptr);

    g_cpu_dim = cpu_dim;
    return 0;
}

STATIC_INLINE void profile_record(uint64_t offset, const char phase, const char *cat, const char *name, int32_t pid, int32_t tid, uint64_t ts, uint64_t dur)
{
    p_assert(offset < PROFILE_SPACE * g_cpu_dim);
    struct trace_event *te = (struct trace_event *)((char *)g_profile_base + offset);
    te->phase = phase;
    strcpy(te->cat, cat);
    strcpy(te->name, name);
    te->pid = pid;
    te->tid = tid;
    te->ts = ts;
    te->dur = dur;
}

STATIC_INLINE void profile_dump(int cpuid)
{
    p_assert(cpuid < g_cpu_dim);
    char filename[256];
    sprintf(filename, "/tmp/raw_profile_%d.data", cpuid);

    FILE *fp = fopen(filename, "w");
    if (fp == nullptr) return;

    struct trace_event *te = (struct trace_event *)((char *)g_profile_base + PROFILE_SPACE * cpuid);
    for (int i = 0; i < g_cur_event_id[cpuid]; ++i) {
        // p_debug("========= trace_event %c %s %s %d %d %llu %llu", te->phase, te->cat, te->name, te->pid, te->tid, te->ts, te->dur);
        fprintf(fp, "%c %s %s %d %d %llu %llu\n", \
                te->phase, te->cat, te->name, te->pid, te->tid, te->ts, te->dur);
        te++;
    }
    fclose(fp);
}
// #define ENABLE_DEBUG
// #define PROFILE_LEVEL_0
#ifdef ENABLE_PROFILE
#define INIT_PROFILE(cpudim) \
p_assert(0 == profile_init(cpudim));
#define PROFILE_BEGIN(EVENT_ID) TRACE_BEGIN(EVENT_ID)
#define PROFILE_END(EVENT_ID, cpuid) \
TRACE_END(EVENT_ID) \
profile_record(PROFILE_SPACE * cpuid + g_cur_event_id[cpuid] * sizeof(struct trace_event), \
'X', "aicpu_op", #EVENT_ID, 1234, cpuid, \
rdtsc_elapsed_ns(0, tpBegin##EVENT_ID), rdtsc_elapsed_ns(tpBegin##EVENT_ID, tpEnd##EVENT_ID)); \
g_cur_event_id[cpuid]++;

#define PROFILE_DUMP(cpuid) \
profile_dump(cpuid);

#else
#define INIT_PROFILE(cpudim)
#define PROFILE_BEGIN(EVENT_ID)
#define PROFILE_END(EVENT_ID, cpuid)
#define PROFILE_DUMP(cpuid)
#endif

#ifdef __cplusplus
};
#endif

#endif  // AICPU_PROF_H
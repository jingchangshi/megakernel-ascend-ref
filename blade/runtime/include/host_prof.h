/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 */

#ifndef HOST_PROF_H
#define HOST_PROF_H

/*
 * Host-side hierarchical profiling mechanism.
 *
 * Mirrors the aicpu_prof.h device-side design but adapted for host:
 *   - Self-contained header-only implementation (static inline + static globals).
 *   - cpuid is obtained internally via sched_getcpu() — callers never pass it.
 *   - HOST_PROF_BEGIN_L / HOST_PROF_END_L take only (EVENT_ID, LEVEL),
 *     matching the existing 2-arg call sites in megakernel.cpp.
 *   - Single shared buffer with atomic write index (robust against thread
 *     migration, no need to pre-declare CPU count).
 *   - Distinct cat ("host_op") and pid (9999) to separate host events from
 *     AICPU (1234) / AICore (5678) in the trace viewer swimlanes.
 *   - Dump file: session host directory/raw_host_profile_{pid}.data (host-local,
 *     PID-suffixed to avoid collision when multiple instances run concurrently).
 *
 * Usage:
 *   1. Set ENABLE_PROFILE=ON when launching the workload.
 *   2. Call HOST_PROF_INIT(max_events) once before any profiling begins.
 *   3. Wrap code regions with HOST_PROF_BEGIN_L(name, level) / HOST_PROF_END_L(name, level).
 *   4. Call HOST_PROF_DUMP() at program exit.
 *   5. SGLang converts records automatically on stop_profile.
 */

#include <stdio.h>
#include <string.h>
#include <strings.h>
#include <stdlib.h>
#include <sched.h>          /* sched_getcpu() */
#include <unistd.h>         /* getpid() */
#include <signal.h>         /* sigaction, SIGINT, SIGTERM */
#include <filesystem>
#include <string>
#include "securec.h"
#include "tracer.h"         /* rdtsc(), rdtsc_elapsed_ns(), rdtsc_init() */

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------- */
/* Constants                                                                  */
/* ------------------------------------------------------------------------- */

#define HOST_PROF_PID             9999    /* distinguish Host from AICPU(1234)/AICore(5678) */
#define HOST_PROF_DEFAULT_MAX_EVENTS  1000000   /* ~88 MB at 88 bytes/event */

/* ------------------------------------------------------------------------- */
/* Data structure (binary-compatible with aicpu_prof trace_event)             */
/* ------------------------------------------------------------------------- */

struct host_trace_event {
    char     phase;      /* always 'X' (Trace Event Format complete event) */
    char     cat[32];    /* category: "host_op" */
    char     name[64];   /* event name (stringified macro arg) */
    int32_t  pid;        /* HOST_PROF_PID */
    int32_t  tid;        /* sched_getcpu() result — displayed as swimlane */
    uint64_t ts;         /* absolute timestamp in nanoseconds from rdtsc epoch */
    uint64_t dur;        /* duration in nanoseconds */
    uint64_t graph_id;   /* 0 = legacy/unset; >0 = graph identity from aclrtLaunchMegaWithGraphId */
};

/* ------------------------------------------------------------------------- */
/* Hierarchical levels (runtime filtering via PROFILE_FILTER_LEVEL)           */
/* ------------------------------------------------------------------------- */

typedef enum {
    LOG_LEVEL_0 = 0,  /* aclrtLaunchMega top-level stages */
    LOG_LEVEL_1 = 1,  /* in aclrtLaunchMega: aclrtGetDevice, mega_init_*, mega_launch_* */
    LOG_LEVEL_2 = 2,  /* in mega_init_ctx: refreshCtx, cbDataCopy, copyAllCtx, ... */
    LOG_LEVEL_3 = 3,  /* reserved for finer-grained instrumentation */
    LOG_LEVEL_4 = 4,
    LOG_LEVEL_5 = 5
} host_prof_level_t;

/* ------------------------------------------------------------------------- */
/* Per-TU static state (header-only, no .cpp needed)                          */
/* ------------------------------------------------------------------------- */

static void     *g_host_prof_base        = NULL;
static uint64_t  g_host_prof_cur_idx     = 0;        /* atomic write index */
static uint64_t  g_host_prof_dumped_idx  = 0;
static uint64_t  g_host_prof_capacity    = 0;        /* max events */
static int       g_host_prof_initialized = 0;
static int       g_host_prof_enabled     = 0;
static int       g_host_prof_filter_level = 0;
static std::string g_host_prof_output_file;
/* Per-thread current graph identity for host profiling events.
 * Set by HOST_PROF_SET_GRAPH_ID() before a launch scope.
 * 0 = legacy/unset; 1 = target; 2 = draft (convention). */
static __thread uint64_t g_host_prof_graph_id = 0;

/* ------------------------------------------------------------------------- */
/* Inline implementation                                                       */
/* ------------------------------------------------------------------------- */

/* Forward declaration — atexit() and signal handler in host_prof_init() reference this. */
static inline void host_prof_dump(void);

/*
 * Signal handler for SIGINT/SIGTERM — dumps collected events before the
 * process dies. atexit() does NOT run when a process is killed by a signal,
 * so without this handler, Ctrl+C on a service process would lose all data.
 *
 * After dumping, restores the default signal disposition and re-raises so
 * the process terminates with the same signal it received (preserves exit
 * status semantics for parent processes / shell scripts).
 *
 * NOTE: calling fprintf() inside a signal handler is not strictly
 * async-signal-safe, but is acceptable here because the process is about
 * to terminate and no other thread will touch the buffer afterwards.
 */
static inline void host_prof_signal_handler(int sig)
{
    host_prof_dump();
    signal(sig, SIG_DFL);
    raise(sig);
}

/* ------------------------------------------------------------------------- */

/*
 * Initialize the host profiling buffer.
 *   max_events  maximum number of events to store (0 → default)
 * Returns 0 on success, -1 on failure.
 */
static inline int host_prof_env_enabled(const char *name)
{
    const char *value = getenv(name);
    return value != NULL &&
        (!strcasecmp(value, "on") || !strcasecmp(value, "true") ||
         !strcasecmp(value, "yes") || !strcmp(value, "1"));
}

/* Refresh launch settings so a running service can start and stop profiling. */
static inline void host_prof_configure(void)
{
    const int enabled = host_prof_env_enabled("ENABLE_PROFILE");
    if (g_host_prof_enabled && !enabled) host_prof_dump();
    if (enabled) {
        const char *host_dir = getenv("MEGA_PROFILE_HOST_OUTPUT_DIR");
        const char *root = getenv("MEGA_PROFILE_OUTPUT_DIR");
        const auto directory = host_dir && *host_dir
            ? std::filesystem::path(host_dir)
            : std::filesystem::path(root && *root ? root : "mega_profile") /
                "host" / ("worker_" + std::to_string(getpid()));
        const auto filename = (directory / ("raw_host_profile_" +
            std::to_string(getpid()) + ".data")).string();
        if (filename != g_host_prof_output_file) {
            host_prof_dump();
            std::filesystem::create_directories(directory);
            g_host_prof_cur_idx = 0;
            g_host_prof_dumped_idx = 0;
            g_host_prof_output_file = filename;
        }
    }
    g_host_prof_enabled = enabled;
    const char *filter_level = getenv("PROFILE_FILTER_LEVEL");
    g_host_prof_filter_level = filter_level != NULL ? atoi(filter_level) : 0;
    if (g_host_prof_filter_level < 0) {
        g_host_prof_filter_level = 0;
    } else if (g_host_prof_filter_level > 5) {
        g_host_prof_filter_level = 5;
    }
}

static inline int host_prof_init(int max_events)
{
    host_prof_configure();
    if (!g_host_prof_enabled) {
        return 0;
    }
    if (g_host_prof_initialized) {
        return 0;
    }
    if (max_events <= 0) {
        max_events = HOST_PROF_DEFAULT_MAX_EVENTS;
    }

    /* Calibrate rdtsc frequency so rdtsc_elapsed_ns() produces real ns. */
    if (rdtsc_init() != 0) {
        return -1;
    }

    size_t buf_size = (size_t)max_events * sizeof(struct host_trace_event);
    g_host_prof_base = malloc(buf_size);
    if (!g_host_prof_base) {
        return -1;
    }
    memset_s(g_host_prof_base, buf_size, 0, buf_size);

    g_host_prof_capacity    = (uint64_t)max_events;
    g_host_prof_cur_idx     = 0;
    g_host_prof_initialized = 1;

    /* Register dump on signal-induced exit (Ctrl+C / kill).
     * atexit handlers do NOT run when the process is killed by a signal,
     * which is the common exit path for long-running services. */
    signal(SIGINT,  host_prof_signal_handler);
    signal(SIGTERM, host_prof_signal_handler);
    atexit(host_prof_dump);

    return 0;
}

/*
 * Atomic fetch-and-add for uint64_t.
 *
 * Why use inline assembly on AArch64 instead of __atomic_fetch_add:
 *   libmega.so is linked with bare `ld -shared` (no libgcc), so any GCC
 *   outline-atomics helper call (__aarch64_ldadd8_relax / _sync) becomes
 *   an unresolved symbol. Inline asm sidesteps this entirely.
 *
 * On x86_64, the compiler builtin lowers directly to a lock-prefixed
 * instruction and avoids feeding AArch64-only mnemonics to the assembler.
 *
 * Pattern matches blade/builder/include/common/atomic.h.
 */
static inline uint64_t host_prof_atomic_fetch_add_u64(uint64_t *ptr, uint64_t inc)
{
#if defined(__aarch64__)
    uint64_t old_val;
    uint64_t new_val;
    uint32_t stat;
    __asm__ __volatile__(
        "1: ldxr  %[old_val], [%[ptr]]\n"           /* load-exclusive (relaxed)  */
        "   add   %[new_val], %[old_val], %[inc]\n" /* compute new value         */
        "   stxr  %w[stat], %[new_val], [%[ptr]]\n" /* store-exclusive           */
        "   cbnz  %w[stat], 1b\n"                   /* retry if store failed     */
        : [old_val] "=&r" (old_val),
          [new_val] "=&r" (new_val),
          [stat] "=&r" (stat)
        : [ptr] "r" (ptr),
          [inc] "r" (inc)
        : "memory"
    );
    return old_val;
#else
    return __atomic_fetch_add(ptr, inc, __ATOMIC_RELAXED);
#endif
}

/*
 * Record one trace event into the shared buffer (lock-free, atomic index).
 */
static inline void host_prof_record(const char *name, int32_t tid, uint64_t ts, uint64_t dur)
{
    if (!g_host_prof_base) {
        return;
    }
    uint64_t idx = host_prof_atomic_fetch_add_u64(&g_host_prof_cur_idx, 1);
    if (idx >= g_host_prof_capacity) {
        return;  /* buffer full — silently drop */
    }
    struct host_trace_event *te =
        (struct host_trace_event *)g_host_prof_base + idx;
    te->phase = 'X';
    int ret = snprintf_s(te->cat, sizeof(te->cat), sizeof(te->cat), "%s", "host_op");
    if (ret < 0) {
        return;
    }
    ret = snprintf_s(te->name, sizeof(te->name), sizeof(te->name), "%s", name);
    if (ret < 0) {
        return;
    }
    te->pid = HOST_PROF_PID;
    te->tid = tid;
    te->ts  = ts;
    te->dur = dur;
    te->graph_id = g_host_prof_graph_id;
}

/*
 * Dump this session's host events to its configured raw/host directory.
 * The PID suffix avoids file collision when multiple megakernel instances
 * run concurrently on the same host — each process writes to its own file.
 * The text format is identical to aicpu_prof profile_dump():
 *   "%c %s %s %d %d %llu %llu\n"
 * so host_to_json.py (glob: raw_host_profile*.data) can parse it directly.
 */
static inline void host_prof_dump(void)
{
    if (!g_host_prof_base || !g_host_prof_initialized) {
        return;
    }

    uint64_t count = g_host_prof_cur_idx;
    if (count > g_host_prof_capacity) {
        count = g_host_prof_capacity;
    }
    if (count == g_host_prof_dumped_idx || g_host_prof_output_file.empty()) return;
    FILE *fp = fopen(g_host_prof_output_file.c_str(), "w");
    if (!fp) return;

    struct host_trace_event *te =
        (struct host_trace_event *)g_host_prof_base;
    for (uint64_t i = 0; i < count; i++) {
        fprintf(fp, "%c %s %s %d %d %llu %llu %llu\n",
                te[i].phase, te[i].cat, te[i].name,
                te[i].pid, te[i].tid,
                (unsigned long long)te[i].ts,
                (unsigned long long)te[i].dur,
                (unsigned long long)te[i].graph_id);
    }
    if (fclose(fp) == 0) g_host_prof_dumped_idx = count;
}

/* ------------------------------------------------------------------------- */
/* Macro API                                                                   */
/* ------------------------------------------------------------------------- */

/* Set the current graph identity for all subsequent host profiling events
 * on this thread. Call before HOST_PROF_BEGIN(aclrtLaunchMega).
 *   graphId  graph identity from aclrtLaunchMegaWithGraphId (0 = legacy/unset)
 * Convention: target=1, draft=2. */
#define HOST_PROF_SET_GRAPH_ID(graphId) \
    g_host_prof_graph_id = (graphId);

/*
 * Initialize host profiling. Call once before any HOST_PROF_BEGIN/END.
 *   max_events  buffer capacity in events (0 uses default 1M ~ 88MB)
 */
#define HOST_PROF_INIT(max_events, graphId) \
    MK_ASSERT(0 == host_prof_init(max_events)); \
    HOST_PROF_SET_GRAPH_ID(graphId);

/*
 * Begin a timed region. Always declares the begin-timestamp variable
 * so HOST_PROF_END_L can reference it unconditionally.
 *   EVENT_ID  C identifier (stringified as the event name)
 *   LEVEL     hierarchy level (0=coarsest, 5=finest); filtered by PROFILE_FILTER_LEVEL
 *
 * cpuid is NOT a parameter — it is obtained internally via sched_getcpu()
 * in HOST_PROF_END_L.
 */
#define HOST_PROF_BEGIN_L(EVENT_ID, LEVEL) \
    uint64_t tpBegin##EVENT_ID = 0; \
    if (g_host_prof_enabled && LEVEL <= g_host_prof_filter_level && g_host_prof_initialized) { \
        tpBegin##EVENT_ID = rdtsc(); \
    }

/*
 * End a timed region and record the event. Obtains cpuid internally via
 * sched_getcpu() — the CPU number is stored as the event's tid so the
 * trace viewer shows per-CPU swimlanes.
 */
#define HOST_PROF_END_L(EVENT_ID, LEVEL) \
    if (g_host_prof_enabled && LEVEL <= g_host_prof_filter_level && g_host_prof_initialized) { \
        uint64_t tpEnd##EVENT_ID = rdtsc(); \
        int hpCpuid = sched_getcpu(); \
        if (hpCpuid >= 0) { \
            host_prof_record( \
                #EVENT_ID, (int32_t)hpCpuid, \
                rdtsc_elapsed_ns(0, tpBegin##EVENT_ID), \
                rdtsc_elapsed_ns(tpBegin##EVENT_ID, tpEnd##EVENT_ID)); \
        } \
    }

/* Level-0 convenience wrappers. */
#define HOST_PROF_BEGIN(EVENT_ID) HOST_PROF_BEGIN_L(EVENT_ID, LOG_LEVEL_0)
#define HOST_PROF_END(EVENT_ID)   HOST_PROF_END_L(EVENT_ID, LOG_LEVEL_0)

/* Dump all collected events to /tmp/raw_host_profile.data. */
#define HOST_PROF_DUMP() host_prof_dump();

#ifdef __cplusplus
}
#endif

#endif  /* HOST_PROF_H */

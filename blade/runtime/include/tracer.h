/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 */

#ifndef MK_TRACER_H
#define MK_TRACER_H
#include <stdint.h>
#include <time.h>
#include <unistd.h>
#include "logger.h"

#ifdef __cplusplus
extern "C" {
#endif

#define STATIC_INLINE static inline

/********** Interface list **********/
int rdtsc_init(void);
static __always_inline uint64_t rdtsc(void);
STATIC_INLINE uint64_t rdtsc_elapsed_ns(uint64_t before, uint64_t after);

#ifndef typeof
#define typeof __typeof__
#endif
/**
 * Macro to align a value to the multiple of given value. The resultant
 * value will be of the same type as the first parameter and will be no lower
 * than the first parameter.
 */
#define RDTSC_ALIGN_MUL_CEIL(v, mul)                                             \
    ((((v) + (typeof(v))(mul)-1) / ((typeof(v))(mul))) * (typeof(v))(mul))

/**
 * Macro to align a value to the multiple of given value. The resultant
 * value will be of the same type as the first parameter and will be no higher
 * than the first parameter.
 */
#define RDTSC_ALIGN_MUL_FLOOR(v, mul)                                            \
    (((v) / ((typeof(v))(mul))) * (typeof(v))(mul))

/**
 * Macro to align value to the nearest multiple of the given value.
 * The resultant value might be greater than or less than the first parameter
 * whichever difference is the lowest.
 */
#define RDTSC_ALIGN_MUL_NEAR(v, mul)                                             \
    ({                                                                         \
        typeof(v) ceil = RDTSC_ALIGN_MUL_CEIL(v, mul);                           \
        typeof(v) floor = RDTSC_ALIGN_MUL_FLOOR(v, mul);                         \
        (ceil - (v)) > ((v)-floor) ? floor : ceil;                             \
    })

/* The frequency of the RDTSC timer resolution */
extern uint64_t rdtsc_resolution_hz;

// may not work well in aicpu
STATIC_INLINE uint64_t GetTimeNs()
{
    struct timespec tpDelay = {0, 0};
    clock_gettime(CLOCK_MONOTONIC, &tpDelay);
    return tpDelay.tv_sec * 1000000000ULL + tpDelay.tv_nsec;
}

/********** implement of rdtsc **********/
#if defined(__aarch64__)
static __always_inline uint64_t __arm64_cntvct(void)
{
    uint64_t tsc;
    asm volatile("mrs %0, cntvct_el0" : "=r"(tsc));
    return tsc;
}

static __always_inline uint64_t rdtsc(void)
{
    asm volatile("isb" : : : "memory");
    return __arm64_cntvct();
}

static __always_inline uint64_t __arm64_cntfrq(void)
{
    uint64_t freq;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(freq));
    return freq;
}

STATIC_INLINE uint64_t rdtsc_get_tsc_freq_arch(void)
{
    return __arm64_cntfrq();
}

#elif defined(__x86_64__)
static __always_inline uint64_t rdtsc(void)
{
    uint32_t lo, hi;
    asm volatile("lfence; rdtsc" : "=a"(lo), "=d"(hi) :: "memory");
    return ((uint64_t)hi << 32) | lo;
}

STATIC_INLINE uint64_t rdtsc_get_tsc_freq_arch(void)
{
    return 0; // x86 无固定频率寄存器，走校准路径
}
#else
static __always_inline uint64_t rdtsc(void)
{
    return GetTimeNs();
}
STATIC_INLINE uint64_t rdtsc_get_tsc_freq_arch(void)
{
    return 0;
}
#endif

STATIC_INLINE uint64_t rdtsc_get_tsc_hz(void)
{
    return rdtsc_resolution_hz;
}

uint64_t rdtsc_get_tsc_freq(void) {
#define NS_PER_SEC 1E9
#define CYC_PER_10MHZ 1E7

    struct timespec sleeptime = {.tv_nsec = (long)NS_PER_SEC / 10}; /* 1/10 second */

    struct timespec t_start, t_end;
    uint64_t tsc_hz;

    if (clock_gettime(CLOCK_MONOTONIC_RAW, &t_start) == 0) {
        uint64_t ns, end, start = rdtsc();
        nanosleep(&sleeptime, NULL);
        clock_gettime(CLOCK_MONOTONIC_RAW, &t_end);
        end = rdtsc();
        ns = ((t_end.tv_sec - t_start.tv_sec) * NS_PER_SEC);
        ns += (t_end.tv_nsec - t_start.tv_nsec);

        double secs = (double)ns / NS_PER_SEC;
        tsc_hz = (uint64_t)((end - start) / secs);
        /* Round up to 10Mhz. 1E7 ~ 10Mhz */
        return RDTSC_ALIGN_MUL_NEAR(tsc_hz, CYC_PER_10MHZ);
    }
    return 0;
}

static uint64_t rdtsc_estimate_tsc_freq(void) {
#define CYC_PER_10MHZ 1E7
    // rdtsc_LOG(WARNING, EAL,
            // "WARNING: TSC frequency estimated roughly"
            // " - clock timings may be less accurate.\n");
    /* assume that the sleep(1) will sleep for 1 second */
    uint64_t start = rdtsc();
    sleep(1);
    /* Round up to 10Mhz. 1E7 ~ 10Mhz */
    return RDTSC_ALIGN_MUL_NEAR(rdtsc() - start, CYC_PER_10MHZ);
}

int rdtsc_set_tsc_freq(void)
{
    uint64_t freq;
    freq = rdtsc_get_tsc_freq_arch();
    if (!freq)
        freq = rdtsc_get_tsc_freq();
    if (!freq)
        freq = rdtsc_estimate_tsc_freq();
    if (!freq) {
        return -1;
    }

    rdtsc_resolution_hz = freq;
    return 0;
}

int rdtsc_init(void)
{
    return rdtsc_set_tsc_freq();
}

STATIC_INLINE uint64_t rdtsc_elapsed_unit(uint64_t before, uint64_t after, uint64_t multiplier)
{
#define static_cast(t, x) ((t)(x))
    uint64_t hz = rdtsc_get_tsc_hz();
    if (after < before)
        return 0;

    return (static_cast(uint64_t, after - before) *
            static_cast(uint64_t, multiplier / 1000000)) /
           static_cast(uint64_t, hz / 1000000);
#undef static_cast
}

STATIC_INLINE uint64_t rdtsc_elapsed_ns(uint64_t before, uint64_t after)
{
#define NS_PER_S 1000000000
    return rdtsc_elapsed_unit(before, after, NS_PER_S);
}

/********* Trace macro defines  *********/
#define GET_CURRENT_TIME rdtsc()
#ifdef ENABLE_PROFILE
#define INIT_TRACE \
MK_ASSERT(0 == rdtsc_init());


#define TRACE_BEGIN_HOST(EVENT_ID) \
uint64_t tpBegin##EVENT_ID = rdtsc();

#define TRACE_END_HOST(EVENT_ID) \
uint64_t tpEnd##EVENT_ID = rdtsc();

#define TRACE_END_PRINT_HOST(EVENT_ID) \
uint64_t tpEnd##EVENT_ID = rdtsc(); \
mk_debug("%s timecost %d ns",  #EVENT_ID, (rdtsc_elapsed_ns(tpBegin##EVENT_ID, tpEnd##EVENT_ID)))

#define TRACE_BEGIN(TP_ID) \
tpBegin##TP_ID = rdtsc();

#define TRACE_END_PRINT(TP_ID) \
uint64_t tpEnd##TP_ID = rdtsc(); \
mk_debug("%s timecost %d ns",  #TP_ID, (rdtsc_elapsed_ns(tpBegin##TP_ID, tpEnd##TP_ID)))

#define TRACE_END(TP_ID) \
tpEnd##TP_ID = rdtsc();

#define TRACE_PRINT(TP_ID) \
mk_debug("%s timecost %d ns",  #TP_ID, (rdtsc_elapsed_ns(tpBegin##TP_ID, tpEnd##TP_ID)))

// #define TRACE_RECORD(TP_ID) \
// uint64_t tpEnd##TP_ID = GetTimeNs(); \
// static uint64_t tpRecord##TP_ID = 0; \
// tpRecord##TP_ID += (tpEnd##TP_ID - tpBegin##TP_ID);

#define TRACE_RECORD_BEGIN(TP_ID) \
uint64_t tpRecord##TP_ID = 0;

#define TRACE_RECORD_TICK(TP_ID, DIFF_TIME_NS) \
tpRecord##TP_ID += (DIFF_TIME_NS);

#define TRACE_RECORD_PRINT(TP_ID) \
mk_debug("%s timecost %d ns",  #TP_ID, (rdtsc_elapsed_ns(0, tpRecord##TP_ID)))

#define TRACE_RECORD_COUNT(TP_ID) \
mk_debug("%s count %d",  #TP_ID, tpRecord##TP_ID)

#else
#define INIT_TRACE
#define TRACE_BEGIN(TP_ID)
#define TRACE_END_PRINT(TP_ID)
#define TRACE_END(TP_ID)
#define TRACE_PRINT(TP_ID)
#define TRACE_RECORD_BEGIN(TP_ID)
#define TRACE_RECORD_TICK(TP_ID, DIFF_TIME_NS)
#define TRACE_RECORD_PRINT(TP_ID)
#define TRACE_RECORD_COUNT(TP_ID)
#endif

#ifdef __cplusplus
};
#endif

#endif  // MK_TRACER_H
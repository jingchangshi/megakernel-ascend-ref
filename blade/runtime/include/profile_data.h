/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 */

#pragma once

#include <cstdint>

// Device sys-counter frequency; host/AICPU records already use nanoseconds.
#ifdef ENABLE_PLATFORM_A5
constexpr double kProfileClockMHz = 1000.0;
#else
constexpr double kProfileClockMHz = 50.0;
#endif

// Shared AICPU event layout; timestamps and durations are nanoseconds.
#define PROFILE_SPACE (100UL << 20)
#define MAX_CPU_DIM 6

struct trace_event {
    char phase;
    char cat[31];
    char name[32];
    int32_t pid;
    int32_t tid;
    uint64_t ts;
    uint64_t dur;
    uint64_t graph_id;
};

#define PROFILE_EVENTS_PER_CPU (PROFILE_SPACE / sizeof(struct trace_event))

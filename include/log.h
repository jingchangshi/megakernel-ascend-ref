//
// Created by x00464572 on 2025/10/25.
//

#ifndef MEGAKERNEL_LOG_H
#define MEGAKERNEL_LOG_H
#include <iostream>
#include <stdio.h>
#include <time.h>
#define TM_STR_LEN 30
static inline void get_now_time_str(char ts[TM_STR_LEN]) {
    time_t now_time;
    time(&now_time);
    ctime_r(&now_time, ts);
    for(int i=0;i<TM_STR_LEN;i++)if(ts[i] == '\n')ts[i] = '\0';
}
#define p_debug(fmt, ...) \
{                        \
  char ts[TM_STR_LEN];   \
  get_now_time_str(ts);  \
  printf("PK info %s  " "%s:%d     " fmt "\n", \
  ts, __FILE__, __LINE__, ##__VA_ARGS__);      \
}

#define TRACE_BEGIN(TP_ID) \
uint64_t tpBegin##TP_ID = GetTimeNs();

#define TRACE_END_PRINT(TP_ID) \
uint64_t tpEnd##TP_ID = GetTimeNs(); \
p_debug("%s timecost %d ns",  #TP_ID, (tpEnd##TP_ID-tpBegin##TP_ID))

#define TRACE_END(TP_ID) \
uint64_t tpEnd##TP_ID = GetTimeNs();

#define TRACE_PRINT(TP_ID) \
p_debug("%s timecost %d ns",  #TP_ID, (tpEnd##TP_ID-tpBegin##TP_ID))

// #define TRACE_RECORD(TP_ID) \
// uint64_t tpEnd##TP_ID = GetTimeNs(); \
// static uint64_t tpRecord##TP_ID = 0; \
// tpRecord##TP_ID += (tpEnd##TP_ID - tpBegin##TP_ID);

#define TRACE_RECORD_BEGIN(TP_ID) \
uint64_t tpRecord##TP_ID = 0;

#define TRACE_RECORD_TICK(TP_ID, DIFF_TIME_NS) \
tpRecord##TP_ID += (DIFF_TIME_NS);

#define TRACE_RECORD_PRINT(TP_ID) \
p_debug("%s timecost %d ns",  #TP_ID, (tpRecord##TP_ID))

inline uint64_t GetTimeNs()
{
    struct timespec tpDelay = {0, 0};
    clock_gettime(CLOCK_MONOTONIC, &tpDelay);
    return tpDelay.tv_sec * 1000000000ULL + tpDelay.tv_nsec;
}
#endif //MEGAKERNEL_LOG_H

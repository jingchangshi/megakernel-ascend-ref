#include <stdio.h>
#include <sys/time.h>
#include <time.h>
#include <stdlib.h>

extern "C" {
__attribute__((weak)) int tileLaunch(int opCode, int tileId, int tileCnt)
{
    return 0;
}

__attribute__((weak)) FILE *g_logfp = NULL;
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
#define p_info(fmt, ...)                                \
    {                                                   \
        if (g_logfp) {                                  \
            char ts[TM_STR_LEN];                        \
            get_now_time_str(ts);                       \
            fprintf(g_logfp,                            \
                "PK info %s  "                          \
                "%s:%d     " fmt "\n",                  \
                ts, __FILE__, __LINE__, ##__VA_ARGS__); \
            fflush(g_logfp);                            \
        }                                               \
    }

// static int32_t finCntOp0 = 0;

int cbFunc(void *ctx, int opCode, int tileId, int tileCnt)
{
    p_info("cbFunc op%d t%d cnt %d", opCode, tileId, tileCnt);
    switch (opCode) {
        case -1: {
            for (int i = 0; i < 1; i++) {
                tileLaunch(0, i, 1);
            }
            return 0;
        }
        case 0: {
            /*op 0 done*/
            // if (finCntOp0 == targetNum){
            //     tileLaunch(1, i, 1);
            // }
            return 0;
        }
        case 1: {
            // /*op 0 tile 0-3 done*/
            // tileLaunch(1, 0, 1);
            // /*op 0 tile 4-7 done*/
            // tileLaunch(1, 2, 1);
            return 0;
        }
        default:
            return -1;
    }
}
}
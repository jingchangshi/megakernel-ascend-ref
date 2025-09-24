#include <stdio.h>
#include <sys/time.h>
#include <time.h>
#include <stdlib.h>
#include <cstdint>

extern "C" {
__attribute__((weak)) int tileLaunch(int opCode, int tileId, int tileCnt, void *data){
    return 0;
}

__attribute__((weak)) FILE *g_logfp = NULL;
#define TM_STR_LEN 30
static inline void get_now_time_str(char ts[TM_STR_LEN]) {
    time_t now_time;
    time(&now_time);
    ctime_r(&now_time, ts);
    for(int i=0;i<TM_STR_LEN;i++)if(ts[i] == '\n')ts[i] = '\0';
}
#define p_info(fmt, ...)
#define p_debug(fmt, ...) \
{                        \
if(g_logfp){             \
  char ts[TM_STR_LEN];   \
  get_now_time_str(ts);  \
  fprintf(g_logfp, "PK info %s  " "%s:%d     " fmt "\n", \
  ts, __FILE__, __LINE__, ##__VA_ARGS__);            \
  fflush(g_logfp);\
}\
}

int cbFunc(void *ctx, int opCode, int tileId, int tileCnt) {
    p_info("cbFunc op %d tid %d tcnt %d", opCode, tileId, tileCnt);
    uint64_t* cbData = (uint64_t*)ctx;
    uint64_t m = (uint64_t)cbData[0];
    uint64_t n = (uint64_t)cbData[1];
    uint64_t tm = (uint64_t)cbData[2];
    uint64_t tn = (uint64_t)cbData[3];

    uint64_t numRows = (m + tm - 1) / tm;
    uint64_t numCols = (n + tn - 1) / tn;

    switch (opCode) {
        case -1:{
            for (int i = 0; i < numRows * numCols; i++) {
                tileLaunch(0, i, numRows * numCols, nullptr);
            }
            return 0;
        }
        case 0:{
            return 0;
        }
        default:
            return -1;
    }
}
}
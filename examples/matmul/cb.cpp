#include <stdio.h>
#include <sys/time.h>
#include <time.h>
#include <stdlib.h>
#include <cstdint>

//#ifndef MatrixM
//#define MatrixM 2048
//#endif
//
//#ifndef MatrixN
//#define MatrixN 2048
//#endif
//
//#ifndef MatrixTM
//#define MatrixTM 256
//#endif
//
//#ifndef MatrixTN
//#define MatrixTN 512
//#endif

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
#define p_info(fmt, ...) \
{                        \
if(g_logfp){             \
  char ts[TM_STR_LEN];   \
  get_now_time_str(ts);  \
  fprintf(g_logfp, "PK info %s  " "%s:%d     " fmt "\n", \
  ts, __FILE__, __LINE__, ##__VA_ARGS__);            \
  fflush(g_logfp);\
}\
}

int cbFunc(void *ctx, int opCode, int tileI, int tileJ) {
    p_info("cbFunc op %d ti %d tj %d", opCode, tileI, tileJ);
    uint64_t* cbData = (uint64_t*)ctx;
    uint64_t M = (uint64_t)cbData[0];
    uint64_t N = (uint64_t)cbData[1];
    uint64_t TM = (uint64_t)cbData[2];
    uint64_t TN = (uint64_t)cbData[3];
//    p_info("cbData[0]: %llu", cbData[0]);
//    p_info("cbData[1]: %llu", cbData[1]);
//    p_info("cbData[2]: %llu", cbData[2]);
//    p_info("cbData[3]: %llu", cbData[3]);
    switch(opCode){
        case -1:{
            for(int i=0;i<M/TM;i++){
                for(int j=0;j<N/TN;j++){
                    tileLaunch(0, i, j, nullptr);
                }
            }
//            tileLaunch(0, 0, 0, nullptr);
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
#include <stdio.h>
#include <sys/time.h>
#include <time.h>
#include <stdlib.h>
#include <cstdint>

#ifndef MatrixM
#define MatrixM 2048
#endif

#ifndef MatrixN
#define MatrixN 2048
#endif

#ifndef MatrixTM
#define MatrixTM 256
#endif

#ifndef MatrixTN
#define MatrixTN 512
#endif

struct RmsNormAndRopeAndReshapeAndCacheTilingData1 {
    void *inData0;
    void *inData1;
    void *inData2;
    void *inData3;
    void *inData4;
    void *inData6;
    void *outData;
    uint32_t numRow;
    uint32_t numCol;
    uint32_t numCore;
    float avgFactor;
    uint32_t precisionMode;
    float epsilon;
    uint32_t ropeNumTokens;
    uint32_t ropeHiddenSizeK;
    uint32_t ropeHeadDimK;
    uint32_t ropeHeadNumK;
    uint32_t racNumTokens;
    uint32_t slotMappingLen;
    uint32_t racNumHeads;
    uint32_t racHeadSizeK;
    uint32_t rotaryCoeff;
    uint32_t maxRow;
};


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
    p_info("cbFunc xp op %d ti %d tj %d", opCode, tileI, tileJ);
    uint64_t* cbData = (uint64_t*) ctx;

    switch(opCode){
        case -1:{

//            for(int i=0;i<MatrixM/MatrixTM;i++){
//                for(int j=0;j<MatrixN/MatrixTN;j++){
//                    tileLaunch(0, i, j, nullptr);
//                }
//            }
            // tileLaunch(0, 0, 1, nullptr);
            for(int i=0;i<20;i++){

                    tileLaunch(0, i, 20, nullptr);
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
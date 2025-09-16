#include <stdio.h>
#include <sys/time.h>
#include <time.h>
#include <stdlib.h>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <functional>
#include "data_pack.h"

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
__attribute__((weak)) int tileLaunch(int opCode, int tileId, int tileJ){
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
    DepCbCtx cbCtx;
    cbCtx.from_bytes(static_cast<uint8_t*>(ctx));

    switch(opCode){
        case -1:{
            for(auto tileId: cbCtx.readyTiles){
                auto it = std::upper_bound(
                    cbCtx.opRanges.begin(), cbCtx.opRanges.end(), tileId,
                    [](int x, const OpRange& r){ return x < r.baseIndex; }
                );
                int opId = int(it - cbCtx.opRanges.begin()) - 1;
                auto realTileId = tileId - cbCtx.opRanges[opId].baseIndex;
                auto i = realTileId / cbCtx.opRanges[opId].tileRows;
                auto j = realTileId % cbCtx.opRanges[opId].tileCols;
                tileLaunch(opId - cbCtx.inputNum, i, j);
            }
            cbCtx.readyTiles.clear();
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
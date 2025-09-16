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
    cbCtx.deserializeInPlace(ctx);

    if(opCode == -1) {
        // 第一次launch，调用所有的ready tile
        for(int i = 0; i < cbCtx.readyTilesSize; i++){
            int tileId = cbCtx.readyTiles[i];
            int opId = cbCtx.findOpId(tileId);
            auto realTileId = tileId - cbCtx.opRanges[opId].baseIndex;
            auto row = realTileId / cbCtx.opRanges[opId].tileCols;
            auto col = realTileId % cbCtx.opRanges[opId].tileCols;
            tileLaunch(opId - cbCtx.inputNum, row, col);
        }
        return 0;
    }
    else if(opCode >= 0 && opCode < cbCtx.opNum){
        // opNum 不包括 inputOp
        // 解依赖
        OpRange opRange = cbCtx.opRanges[opCode + cbCtx.inputNum];
        int tileIdGlobal = opRange.baseIndex + tileI * opRange.tileCols + tileJ;
        int col_start = cbCtx.row_ptr[tileIdGlobal];
        int col_end   = cbCtx.row_ptr[tileIdGlobal + 1];

        for(int col_ptr = col_start; col_ptr < col_end; col_ptr++){
            int toTileId = cbCtx.col_indices[col_ptr];
            if(cbCtx.scoreboard[toTileId] <= 0){
                p_info("Error");
            }
            cbCtx.scoreboard[toTileId]--;
            // p_info("tileOp [%d,%d,%d] update tile[%d] to %d", opCode, tileI, tileJ, toTileId, cbCtx.scoreboard[toTileId]);
            if(cbCtx.scoreboard[toTileId] == 0){
                int opId = cbCtx.findOpId(toTileId);
                auto realTileId = toTileId - cbCtx.opRanges[opId].baseIndex;
                auto row = realTileId / cbCtx.opRanges[opId].tileCols;
                auto col = realTileId % cbCtx.opRanges[opId].tileCols;
                // p_info("launch %d %d %d from %d %d %d", opId, row, col, opCode, tileI, tileJ);
                tileLaunch(opId - cbCtx.inputNum, row, col);
            }
        }
        return 0;
    }
    else {
        p_info("Error");
        return 0;
    }
}
}
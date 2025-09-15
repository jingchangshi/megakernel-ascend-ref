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
            uint32_t total = cbCtx.M * cbCtx.N / cbCtx.TM / cbCtx.TN;
            std::vector<std::pair<uint64_t, uint32_t>> tiles;
            tiles.reserve(total);

            for(uint32_t i = 0; i < cbCtx.M / cbCtx.TM; i++){
                uint32_t base_idx = i * (cbCtx.N / cbCtx.TN);
                for(uint32_t j = 0; j < cbCtx.N / cbCtx.TN; j++){
                    tiles.emplace_back(cbCtx.priority[base_idx + j], (i << 16) | j);
                }
            }

            std::sort(tiles.begin(), tiles.end(), std::greater<>());

            for (const auto& [prio, encoded] : tiles) {
                tileLaunch(0, (uint16_t)(encoded >> 16), (uint16_t)(encoded & 0xFFFF));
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
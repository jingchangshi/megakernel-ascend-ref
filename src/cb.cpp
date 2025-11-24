#include <stdio.h>
#include <sys/time.h>
#include <time.h>
#include <stdlib.h>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <functional>
#include <atomic>
#include "../include/utils.h"
#include "../include/aicpu_prof.h"
#include "../include/data_pack.h"
#include "../include/logger.h"

extern "C" {

__attribute__((weak)) int tileLaunchEle(TaskEle *taskEle){
    return 0;
}
__attribute__((weak)) int tileLaunch(int opCode, int tileId, int tileCnt, void* data){
    return 0;
}
__attribute__((weak)) int tileLaunchBatch(TaskEle *taskEle, uint32_t size){
    return 0;
}

static inline bool atomic_dec(int *addr){
    int new_val = __atomic_sub_fetch(addr, 1, __ATOMIC_ACQ_REL);
    return new_val == 0;
}
#define TASK_ELE_SIZE 2048
thread_local std::vector<TaskEle> g_tasks(TASK_ELE_SIZE);
thread_local uint32_t TaskEleIndex;

#ifdef ENDLESS
std::atomic<int> currLastOpTile(0);
#endif

int cbFunc(void *ctx, int opCode, int tileI, int tileCnt) {
    p_debug("cbFunc op %d ti %d tCnt %d", opCode, tileI, tileCnt);
    DepCbCtx cbCtx;
    cbCtx.deserializeInPlace(ctx);

#ifdef ENDLESS
    int targetLastOpTile = cbCtx.opRanges[cbCtx.opNum - 1].totalTiles; // 最後一個op的tile數量
#endif

    if(opCode == -1) {
        // 第一次launch，调用所有的ready tile
        for(int i = 0; i < cbCtx.readyTilesSize; i++){
            int tileId = cbCtx.readyTiles[i];
            int opId = cbCtx.findOpId(tileId);
            g_tasks[TaskEleIndex].opId = opId;
            g_tasks[TaskEleIndex].tileId = tileId - cbCtx.opRanges[opId].baseIndex;
            g_tasks[TaskEleIndex].tileCnt = cbCtx.opRanges[opId].totalTiles;
            // p_debug("launch opId:%d realTileId:%d totalTiles:%d from opId:%d tileI:%d tileCnt:%d", opId, g_tasks[TaskEleIndex].tileId, g_tasks[TaskEleIndex].tileCnt, opCode, tileI, tileCnt);
            tileLaunchEle(&(g_tasks[TaskEleIndex]));
            TaskEleIndex = (TaskEleIndex + 1) % TASK_ELE_SIZE;
//            int tileId = cbCtx.readyTiles[i];
//            int opId = cbCtx.findOpId(tileId);
//            auto realTileId = tileId - cbCtx.opRanges[opId].baseIndex;
//            auto totalTiles = cbCtx.opRanges[opId].totalTiles;
//            tileLaunch(opId, realTileId, totalTiles, nullptr);
        }
        return 0;
    }
    else if(opCode >= 0 && opCode < cbCtx.opNum){
        // opNum 不包括 inputOp
        // 解依赖
        DepCbCtx::OpRange_ opRange = cbCtx.opRanges[opCode];
        int tileIdGlobal = opRange.baseIndex + tileI;
        int col_start = cbCtx.row_ptr[tileIdGlobal];
        int col_end   = cbCtx.row_ptr[tileIdGlobal + 1];
        for(int col_ptr = col_start; col_ptr < col_end; col_ptr++){
            int toTileId = cbCtx.col_indices[col_ptr];
            if(atomic_dec(cbCtx.scoreboard + toTileId)){
//                int opId = cbCtx.findOpId(toTileId);
//                auto realTileId = toTileId - cbCtx.opRanges[opId].baseIndex;
//                auto totalTiles = cbCtx.opRanges[opId].totalTiles;
//                tileLaunch(opId, realTileId, totalTiles, nullptr);
                int opId = cbCtx.findOpId(toTileId);
                g_tasks[TaskEleIndex].opId = opId;
                g_tasks[TaskEleIndex].tileId = toTileId - cbCtx.opRanges[opId].baseIndex;
                g_tasks[TaskEleIndex].tileCnt = cbCtx.opRanges[opId].totalTiles;
                tileLaunchEle(&(g_tasks[TaskEleIndex]));
                TaskEleIndex = (TaskEleIndex + 1) % TASK_ELE_SIZE;
            }
        }

#ifdef ENDLESS
        if(opCode == cbCtx.opNum - 1){
            // 最後一個算子
            int value = ++currLastOpTile;
            p_debug("enter last op one time and upate the value to %d with target of %d", currLastOpTile.load(), targetLastOpTile);
            if(value == targetLastOpTile){
                currLastOpTile = 0;
                p_debug("a new round begin");
                memcpy(cbCtx.scoreboard, cbCtx.scoreboardBackup, cbCtx.scoreboardSize * sizeof(int));
                cbFunc(ctx, -1, 0, 1); // 开启新一轮的callback
            }
        }
#endif

        return 0;
    }
    else {
        p_info("Error");
        return 0;
    }
    
}
}
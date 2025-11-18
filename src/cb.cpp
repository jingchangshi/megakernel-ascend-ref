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
#define TASK_ELE_SIZE 4096
thread_local std::vector<TaskEle> g_tasks(TASK_ELE_SIZE);
thread_local uint32_t TaskEleIndex;
int cbFunc(void *ctx, int opCode, int tileI, int tileCnt) {
    p_debug("cbFunc op %d ti %d tCnt %d", opCode, tileI, tileCnt);
    DepCbCtx cbCtx;
    cbCtx.deserializeInPlace(ctx);
    if(opCode == -1) {
        // 第一次launch，调用所有的ready tile
        for(int i = 0; i < cbCtx.readyTilesSize; i++){
            uint32_t taskIndex = TaskEleIndex;
            int tileId = cbCtx.readyTiles[i];
            int opId = cbCtx.findOpId(tileId);
            g_tasks[taskIndex].opId = opId;
            g_tasks[taskIndex].tileId = tileId - cbCtx.opRanges[opId].baseIndex;
            g_tasks[taskIndex].tileCnt = cbCtx.opRanges[opId].totalTiles;
            // int tileId = cbCtx.readyTiles[i];
            // int opId = cbCtx.findOpId(tileId);
            // auto realTileId = tileId - cbCtx.opRanges[opId].baseIndex;
            // auto totalTiles = cbCtx.opRanges[opId].totalTiles;
            // p_debug("!!!!!!!!!!launch op: %d tileId: %d totalTiles:%d", opId, tileId, tileCnt);
            // tileLaunch(opId, realTileId, totalTiles, nullptr);
            // p_debug("launch opId:%d realTileId:%d totalTiles:%d from opId:%d tileI:%d tileCnt:%d", opId, g_tasks[taskIndex].tileId, g_tasks[taskIndex].tileCnt, opCode, tileI, tileCnt);
            tileLaunchEle(&(g_tasks[taskIndex]));
            TaskEleIndex = (TaskEleIndex + 1) % TASK_ELE_SIZE;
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
        // TaskEle taskEle[256];
        // int index = 0;
//        p_debug("opId:%d tileI:%d tileCnt:%d update scoreboad of ", opCode, tileI, tileCnt);
        for(int col_ptr = col_start; col_ptr < col_end; col_ptr++){
            int toTileId = cbCtx.col_indices[col_ptr];
            // p_debug("   opId:%d realTileId:%d totalTiles:%d", opId, realTileId, totalTiles);
            //  cbCtx.scoreboard[toTileId]--;
            //  if(cbCtx.scoreboard[toTileId] == 0){
//            p_debug("    toTileId: %d", toTileId);
            if(atomic_dec(cbCtx.scoreboard + toTileId)){
                int opId = cbCtx.findOpId(toTileId);
//                auto realTileId = toTileId - cbCtx.opRanges[opId].baseIndex;
//                auto totalTiles = cbCtx.opRanges[opId].totalTiles;
                uint32_t taskIndex = TaskEleIndex;
                g_tasks[taskIndex].opId = opId;
                g_tasks[taskIndex].tileId = toTileId - cbCtx.opRanges[opId].baseIndex;
                g_tasks[taskIndex].tileCnt = cbCtx.opRanges[opId].totalTiles;
                // p_info("launch %d %d %d from %d %d %d", opId, row, col, opCode, tileI, tileJ);
                // taskEle[index].tileCnt = totalTiles;
                // taskEle[index].opId = opId;
                // taskEle[index].tileId = realTileId;
                // index++;
                // p_debug("   launch opId:%d realTileId:%d totalTiles", opId, realTileId, totalTiles);
                tileLaunchEle(&(g_tasks[taskIndex]));
                TaskEleIndex = (TaskEleIndex + 1) % TASK_ELE_SIZE;
            }

        }
        // if (index != 0) {
        //     PROFILE_BEGIN(cbFunc);
        //     tileLaunchBatch(taskEle, index);
        //     PROFILE_END(cbFunc, 0);
        // }
        return 0;
    }
    else {
        p_info("Error");
        return 0;
    }
    
}
}
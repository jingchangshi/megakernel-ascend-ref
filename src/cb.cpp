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

__attribute__((weak)) int lazyTileLaunch(int opCode, int tileId, int tileCnt, void* data){
    return 0;
}

static inline bool atomic_dec(int *addr){
    int new_val = __atomic_sub_fetch(addr, 1, __ATOMIC_RELAXED);
    return new_val == 0;
}

// #define TASK_ELE_SIZE 2048
// thread_local std::vector<TaskEle> g_tasks(TASK_ELE_SIZE);
// thread_local uint32_t TaskEleIndex;

#ifdef ENDLESS
std::atomic<int> currLastOpTile(0);
#endif
DepCbCtx cbCtx;
//// single layer time
//unsigned long startTime, endTime;
//unsigned long timeArray[10000];

int cbFunc(void *ctx, int opCode, int tileI, int tileCnt) {
    // p_debug("cbFunc op %d ti %d tCnt %d", opCode, tileI, tileCnt);
    int32_t *groupList = (int32_t*)cbCtx.groupList;
//
//    if(opCode % 17 == 0 && tileI == 0){
//        endTime = rdtsc();
//        timeArray[opCode / 17] = endTime - startTime; // 从timeArray[1]开始记录实际的值
//        startTime = rdtsc();
//    }
//    if(opCode == 34 && tileI == 0){
//        for(int i = 1; i <= cbCtx.opNum / 17; i++){
//            p_debug("per layer execution time: %lu", timeArray[i]);
//        }
//        return 0;
//    }

#ifdef ENDLESS
    int targetLastOpTile = cbCtx.opRanges[cbCtx.opNum - 1].totalTiles; // 最後一個op的tile數量
#endif

    if(opCode == -1) {
        cbCtx.deserializeInPlace(ctx);
        int tileId;
        int opId;
        // 第一次launch，调用所有的ready tile
        for(int i = 0; i < cbCtx.readyTilesSize; i++){
//             int tileId = cbCtx.readyTiles[i];
//             int opId = cbCtx.findOpId(tileId);
// //            p_debug("find op tileid %d op id %d", tileId, opId);
//             g_tasks[TaskEleIndex].opId = opId;
//             g_tasks[TaskEleIndex].tileId = tileId - cbCtx.opRanges[opId].baseIndex;
//             g_tasks[TaskEleIndex].tileCnt = cbCtx.opRanges[opId].totalTiles;
//             // p_debug("launch opId:%d realTileId:%d totalTiles:%d from opId:%d tileI:%d tileCnt:%d", opId, g_tasks[TaskEleIndex].tileId, g_tasks[TaskEleIndex].tileCnt, opCode, tileI, tileCnt);
//             tileLaunchEle(&(g_tasks[TaskEleIndex]));
//             TaskEleIndex = (TaskEleIndex + 1) % TASK_ELE_SIZE;
//            int tileId = cbCtx.readyTiles[i];
//            int opId = cbCtx.findOpId(tileId);
//            auto realTileId = tileId - cbCtx.opRanges[opId].baseIndex;
//            auto totalTiles = cbCtx.opRanges[opId].totalTiles;
//            tileLaunch(opId, realTileId, totalTiles, nullptr);

            tileId = cbCtx.readyTiles[i];
            opId = cbCtx.findOpId(tileId);
            auto realTileId = tileId - cbCtx.opRanges[opId].baseIndex;
            auto totalTiles = cbCtx.opRanges[opId].totalTiles;
            lazyTileLaunch(opId, realTileId, totalTiles, nullptr);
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
                int opId = cbCtx.findOpId(toTileId);
//                p_debug("find op tileid %d op id %d", toTileId, opId);
                auto realTileId = toTileId - cbCtx.opRanges[opId].baseIndex;
                auto totalTiles = cbCtx.opRanges[opId].totalTiles;
                // tileLaunch(opId, realTileId, totalTiles, nullptr);
                // 针对group wise tiling跳过空tile
                if(cbCtx.opTypes[opId] == OpType::SWIGLU || cbCtx.opTypes[opId] == OpType::GROUPEDMATMUL){
                    int currRow = (realTileId == 0) ? groupList[realTileId] : groupList[realTileId] - groupList[realTileId - 1];
                    if(currRow == 0){
                        // p_debug("skip one tile for tileId %d of opId %d\n", realTileId, opId);
                        DepCbCtx::OpRange_ opRange_in = cbCtx.opRanges[opId];
                        int tileIdGlobal_in = opRange_in.baseIndex + realTileId;
                        int col_start_in = cbCtx.row_ptr[tileIdGlobal_in];
                        int col_end_in   = cbCtx.row_ptr[tileIdGlobal_in + 1];
                        for(int col_ptr_in = col_start_in; col_ptr_in < col_end_in; col_ptr_in++){
                            int toTileId_in = cbCtx.col_indices[col_ptr_in];
                            if(atomic_dec(cbCtx.scoreboard + toTileId_in)){
                                int opId_in = cbCtx.findOpId(toTileId_in);
                                auto realTileId_in = toTileId_in - cbCtx.opRanges[opId_in].baseIndex;
                                auto totalTiles_in = cbCtx.opRanges[opId_in].totalTiles;
                                // g_tasks[TaskEleIndex].opId = opId_in;
                                // g_tasks[TaskEleIndex].tileId = realTileId_in;
                                // g_tasks[TaskEleIndex].tileCnt = totalTiles_in;
                                // tileLaunchEle(&(g_tasks[TaskEleIndex]));
                                // TaskEleIndex = (TaskEleIndex + 1) % TASK_ELE_SIZE;

                                lazyTileLaunch(opId_in, realTileId_in, totalTiles_in, nullptr);
                            }
                        }
                    }
                    else {
                        // p_debug("execute one tile for tileId %d of opId %d\n", realTileId, opId);
                        // g_tasks[TaskEleIndex].opId = opId;
                        // g_tasks[TaskEleIndex].tileId = realTileId;
                        // g_tasks[TaskEleIndex].tileCnt = totalTiles;
                        // tileLaunchEle(&(g_tasks[TaskEleIndex]));
                        // TaskEleIndex = (TaskEleIndex + 1) % TASK_ELE_SIZE;

                        lazyTileLaunch(opId, realTileId, totalTiles, nullptr);
                    }
                }
                else{
                    // g_tasks[TaskEleIndex].opId = opId;
                    // g_tasks[TaskEleIndex].tileId = realTileId;
                    // g_tasks[TaskEleIndex].tileCnt = totalTiles;
                    // tileLaunchEle(&(g_tasks[TaskEleIndex]));
                    // TaskEleIndex = (TaskEleIndex + 1) % TASK_ELE_SIZE;

                    lazyTileLaunch(opId, realTileId, totalTiles, nullptr);
                }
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
        // layer time finish
//        unsigned long sumTime = 0;
//        if(opCode == cbCtx.opNum - 1 && tileI == tileCnt - 1){
//            endTime = rdtsc();
//            timeArray[(opCode + 1) / 17] = endTime - startTime; // 从timeArray[1]开始记录实际的值
//            for(int i = 1; i <= cbCtx.opNum / 17; i++){
//                p_debug("per layer execution time: %lu", timeArray[i]);
//                sumTime += timeArray[i];
//            }
//            p_debug("sumTime = %lu, rdtsc_get_tsc_freq = %lu", sumTime, rdtsc_get_tsc_freq());
//        }
        return 0;
    }
    else {
        p_info("Error");
        return 0;
    }
    
}
}
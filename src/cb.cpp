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

int cbFunc(void *ctx, int opCode, int tileI, int tileCnt) {
    // p_debug("cbFunc op %d ti %d tCnt %d", opCode, tileI, tileCnt);
    int32_t *groupList = (int32_t*)cbCtx.groupList;

#ifdef ENDLESS
    int targetLastOpTile = cbCtx.opRanges[cbCtx.opNum - 1].totalTiles; // 最後一個op的tile數量
#endif

    if(opCode == -1) {
        cbCtx.deserializeInPlace(ctx);
        int tileId;
        int opId;
        // 第一次launch，调用所有的ready tile
        for(int i = 0; i < cbCtx.readyTilesSize; i++){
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
        for(int col_ptr = col_start; col_ptr < col_end;){
            int toTileId = cbCtx.col_indices[col_ptr];
            int opId = cbCtx.findOpId(toTileId);
            auto totalTiles = cbCtx.opRanges[opId].totalTiles;
            if(atomic_dec(cbCtx.scoreboard + toTileId)){
                auto realTileId = toTileId - cbCtx.opRanges[opId].baseIndex;
                if(cbCtx.opTypes[opId] == OpType::UNKNOWN){ // 按照op存储，需要launch所有tile
                    // p_debug("launch in batch op: %d totalTiles: %d", opId, totalTiles);
                    for(int i = 0; i < totalTiles; i++){
                        lazyTileLaunch(opId, i, totalTiles, nullptr);
                    }
                }
                else{ // 按照tile存储，仅需要launch当前tile
                    // p_debug("launch in single op: %d tileI: %d totalTiles: %d", opId, realTileId, totalTiles);
                    int currRow = (realTileId == 0) ? groupList[realTileId] : groupList[realTileId] - groupList[realTileId - 1];
                    if(currRow == 0){
                        // p_debug("skip one tile for tileId %d of opId %d\n", realTileId, opId);
                        // 直接解依赖，无需进行launch
                        DepCbCtx::OpRange_ opRange_in = cbCtx.opRanges[opId];
                        int tileIdGlobal_in = opRange_in.baseIndex + realTileId;
                        int col_start_in = cbCtx.row_ptr[tileIdGlobal_in];
                        int col_end_in   = cbCtx.row_ptr[tileIdGlobal_in + 1];
                        for(int col_ptr_in = col_start_in; col_ptr_in < col_end_in;){
                            int toTileId_in = cbCtx.col_indices[col_ptr_in];
                            int opId_in = cbCtx.findOpId(toTileId_in);
                            auto totalTiles_in = cbCtx.opRanges[opId_in].totalTiles;
                            if(atomic_dec(cbCtx.scoreboard + toTileId_in)){
                                auto realTileId_in = toTileId_in - cbCtx.opRanges[opId_in].baseIndex;
                                if(cbCtx.opTypes[opId_in] == OpType::UNKNOWN){
                                    for(int i = 0; i < totalTiles_in; i++){
                                        lazyTileLaunch(opId_in, i, totalTiles_in, nullptr);
                                    }
                                }
                                else{
                                    lazyTileLaunch(opId_in, realTileId_in, totalTiles_in, nullptr);
                                }
                            }
                            if(cbCtx.opTypes[opId_in] == OpType::UNKNOWN){
                                col_ptr_in += totalTiles_in;
                            }
                            else{
                                col_ptr_in += 1;
                            }
                        }
                    }
                    else{
                        lazyTileLaunch(opId, realTileId, totalTiles, nullptr);
                    }
                }
            }
            if(cbCtx.opTypes[opId] == OpType::UNKNOWN){ // 按照op存储，只需要更新第一个tile
                col_ptr += totalTiles;
            }
            else{ // 按照tile存储，需要更新所有tile
                col_ptr += 1;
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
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

static inline int atomic_dec(int *addr){
    int new_val = __atomic_sub_fetch(addr, 1, __ATOMIC_RELAXED);
    return new_val;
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
        // p_debug("opCode: %d tileI: %d update:", opCode, tileI);
        for(int col_ptr = col_start; col_ptr < col_end;){
            int toTileId = cbCtx.col_indices[col_ptr];
            int opId = cbCtx.findOpId(toTileId);
            auto realTileId = toTileId - cbCtx.opRanges[opId].baseIndex;
            auto totalTiles = cbCtx.opRanges[opId].totalTiles;

            // p_debug("    opId: %d tileI: %d with scoreboard: %d", opId, realTileId, cbCtx.scoreboard[toTileId]);

            int nullExpert = 0;
            if(cbCtx.opTypes[opCode] == OpType::GROUPEDMATMUL && cbCtx.opTypes[opId] == OpType::UNKNOWN){
                // 统计空的数量
                for(int i = 0; i < tileCnt; i++){ // tileCnt是专家数
                    int currRow = (i == 0) ? groupList[i] : groupList[i] - groupList[i - 1];
                    nullExpert += (currRow == 0);
                }
            }
            else{
                nullExpert = 0;
            }
            if(atomic_dec(cbCtx.scoreboard + toTileId) == nullExpert){
                // p_debug("    and entered opId: %d tileI: %d 's launch workspace", opId, realTileId);
                if(cbCtx.opTypes[opId] == OpType::UNKNOWN){ // 按照op存储，需要launch所有tile
                    // p_debug("launch in batch op: %d totalTiles: %d", opId, totalTiles);
                    for(int i = 0; i < totalTiles; i++){
                        lazyTileLaunch(opId, i, totalTiles, nullptr);
                    }
                }
                else{ // 按照tile存储，仅需要launch当前tile
                    // p_debug("launch in single op: %d tileI: %d totalTiles: %d", opId, realTileId, totalTiles);
                    // 常规的，下发所有应下发的tile
                    if(cbCtx.opTypes[opId] == OpType::MoeInitRouting){
                        lazyTileLaunch(opId, realTileId, totalTiles, nullptr);
                    }
                    // 非常规的，下发非空tile
                    if(cbCtx.opTypes[opId] == OpType::GROUPEDMATMUL || cbCtx.opTypes[opId] == OpType::SWIGLU){
                        int currRow = (realTileId == 0) ? groupList[realTileId] : groupList[realTileId] - groupList[realTileId - 1];
                        if(currRow != 0){
                            lazyTileLaunch(opId, realTileId, totalTiles, nullptr);
                        }
                        else{
                            // 12 拉起 13 时，会将13有效的launch，无效的直接callback
                            //   无效13的callback，会催生无效14和无效15的callback
                            //     但是在碰到16时，会等待有效15的执行完成
                            //   有效13的tileLaunch，
                            // p_debug("skip one tile for tileId %d of opId %d\n", realTileId, opId);
                            // 直接解依赖，无需进行launch
                            // cbFunc(ctx, opId, realTileId, totalTiles);
                        }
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
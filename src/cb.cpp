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

__attribute__((weak)) int tileLaunch(int opCode, int tileId, int tileCnt, void* data){
    return 0;
}
__attribute__((weak)) int lazyTileLaunch(int opCode, int tileId, int tileCnt, void* data){
    return 0;
}

__attribute__((weak)) int preTileLaunch(int opCode, int tileId, int tileCnt, int baseIndex, void* scoreboardPtr)
{
    return 0;
}

__attribute__((weak)) int notifyPreTileRun(int cid, int opId, int tileId, int* sb)
{
    return 0;
}

static inline int atomic_dec(int* ptr) {
    int ret;
    int tmp_result; // 替代 w0
    int tmp_status; // 替代 w1

    __asm__ __volatile__(
        "1: ldxr %w[ret], [%[ptr]]\n"      // 读取值到 ret
        "   sub %w[res], %w[ret], #1\n"    // 减1，存入 tmp_result
        "   stxr %w[stat], %w[res], [%[ptr]]\n" // 尝试存回
        "   cbnz %w[stat], 1b\n"           // 如果失败(status!=0)，重试
        : [ret] "=&r" (ret),               // 输出: ret
          [res] "=&r" (tmp_result),        // 输出: 中间结果 (对应 w0)
          [stat] "=&r" (tmp_status)        // 输出: 状态位 (对应 w1)
        : [ptr] "r" (ptr)                  // 输入: 指针
        : "memory"
    );
    return ret - 1;
}

static inline int atomic_sub(int* ptr, int cnt) {
    int ret;
    int tmp_result; // 替代 w0
    int tmp_status; // 替代 w1

    __asm__ __volatile__(
        "1: ldxr %w[ret], [%[ptr]]\n"      // 读取值到 ret
        "   sub %w[res], %w[ret], %w[cnt]\n"    // 减1，存入 tmp_result
        "   stxr %w[stat], %w[res], [%[ptr]]\n" // 尝试存回
        "   cbnz %w[stat], 1b\n"           // 如果失败(status!=0)，重试
        : [ret] "=&r" (ret),               // 输出: ret
          [res] "=&r" (tmp_result),        // 输出: 中间结果 (对应 w0)
          [stat] "=&r" (tmp_status)        // 输出: 状态位 (对应 w1)
        : [ptr] "r" (ptr),                  // 输入: 指针
          [cnt] "r" (cnt)
        : "memory"
    );
    return ret - cnt;
}

// static inline int atomic_dec(int *addr){
//     int new_val = __atomic_sub_fetch(addr, 1, __ATOMIC_RELAXED);
//     return new_val;
// }

#ifdef ENDLESS
std::atomic<int> currLastOpTile(0);
#endif
DepCbCtx cbCtx;

extern thread_local int curTid;


struct MapVal{
    int toTileId;
    int opId, totTiles;
};
#define LOG_LEVEL_0_2 2
std::vector<MapVal> g_subVec[MAX_CPU_DIM];
int cbFunc(void *ctx, int opCode, const std::vector<int> &tileIds, int tileCnt){
    int32_t *groupList = (int32_t*)cbCtx.groupList;
    uint64_t expertNum = cbCtx.expertNum;
//    for(uint64_t i = 0; i < tileIds.size(); i++) {
//        p_debug("cbFunc op %d ti %d tCnt %d", opCode, tileIds[i], tileCnt);
//    }
	if(opCode == -1) {
        cbCtx.deserializeInPlace(ctx);
        memset(cbCtx.scoreboardBackup, -1, sizeof(int)*cbCtx.scoreboardSize);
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
    if(tileIds.empty())return 0;

    if(opCode >= 0 && opCode < cbCtx.opNum){
        DepCbCtx::OpRange_ opRange = cbCtx.opRanges[opCode];
        auto &subVec = g_subVec[curTid];
        subVec.clear();
        int lastOpId = 0;
        PROFILE_BEGIN_L(findAffectedOp, LOG_LEVEL_0_2)
        for(const auto &tileI : tileIds){
            int tileIdGlobal = opRange.baseIndex + tileI;
            int col_start = cbCtx.row_ptr[tileIdGlobal];
            int col_end   = cbCtx.row_ptr[tileIdGlobal + 1];
            for(int col_ptr = col_start; col_ptr < col_end;){
                int toTileId = cbCtx.col_indices[col_ptr];
                //p_debug("HHHH");
                int opId = lastOpId;
                if(cbCtx.opRanges[lastOpId].baseIndex > toTileId ||
                    toTileId >= (cbCtx.opRanges[lastOpId].baseIndex + cbCtx.opRanges[lastOpId].totalTiles)){
                    lastOpId = opId = cbCtx.findOpId(toTileId);
                }
                /*if(opId != cbCtx.findOpId(toTileId)){
                    p_debug("bad %d opId %d righ %d", toTileId, opId, cbCtx.findOpId(toTileId));
                }else {
                    p_debug("good %d opId %d righ %d", toTileId, opId, cbCtx.findOpId(toTileId));
                }*/
                auto totalTiles = cbCtx.opRanges[opId].totalTiles;
                subVec.push_back(MapVal{.toTileId = toTileId, .opId = opId, .totTiles = totalTiles});
                if(cbCtx.opTypes[opId] == OpType::UNKNOWN || (cbCtx.opTypes[opCode] == OpType::UNKNOWN &&
                    cbCtx.opTypes[opId] == OpType::GROUPEDMATMUL) || cbCtx.opTypes[opId] == OpType::UNKNOWN ||
                    (cbCtx.opTypes[opCode] == OpType::UNKNOWN && cbCtx.opTypes[opId] == OpType::MATMUL)) { // 按照op存储，只需要更新第一个tile
                    col_ptr += totalTiles;
                }
                else{ // 按照tile存储，需要更新所有tile
                    col_ptr += 1;
                }
            }
        }
        PROFILE_END_L(findAffectedOp, LOG_LEVEL_0_2, curTid)
        
        // PROFILE_BEGIN_L(final_cb2, 0)
        for(const auto &x : subVec){
            int opId = x.opId;
            int totalTiles = x.totTiles;
            int toTileId = x.toTileId;
            auto realTileId = toTileId - cbCtx.opRanges[opId].baseIndex;
            int nullExpert1 = 0;
            int nullExpert2 = 0;
            int nullExpert = 0;
            uint64_t nullTile = 0;
            PROFILE_BEGIN_L(nullExpert, LOG_LEVEL_0_2)
            if(cbCtx.opTypes[opCode] == OpType::GROUPEDMATMUL && cbCtx.opTypes[opId] == OpType::UNKNOWN){
                // 统计空的数量
                int tmp1 = 0;
                int tmp2 = groupList[0];
                for(int i = 0; i < expertNum; i+= 2){
                    int currRow1 = tmp2 - tmp1;
                    tmp1 = groupList[i + 1];
                    int currRow2 = tmp1 - tmp2;
                    tmp2 = groupList[i + 2];
                    nullExpert1 += (currRow1 == 0);
                    nullExpert2 += (currRow2 == 0);
                }
                nullExpert = nullExpert1 + nullExpert2;
                int tilesPerExpert = cbCtx.opRanges[opCode].totalTiles / expertNum;
                nullTile = nullExpert * tilesPerExpert;
            }
            PROFILE_END_L(nullExpert, LOG_LEVEL_0_2, curTid)
            PROFILE_BEGIN_L(atomic_sub, LOG_LEVEL_0_2)
            int opMod = opId % QWEN_OP_CNTS;
            if(atomic_sub(cbCtx.scoreboard + toTileId, 1) == nullTile){
                // p_debug("    and entered opId: %d tileI: %d 's launch workspace preop %d toTileId %d", opId, realTileId, opCode, toTileId);
                // PROFILE_END_L(atomic_sub, LOG_LEVEL_0_2, curTid)
                // preload任务无需重复下发
                // if (!g_PreloadDesc[opMod].needPreload/*|| !cbCtx.opRanges[opId].needPreload */) { 
                if (!cbCtx.opRanges[opId].needPreload) {     
                    PROFILE_BEGIN_L(lazyTileLaunch, LOG_LEVEL_0_2)
                    if(cbCtx.opTypes[opId] == OpType::UNKNOWN || (cbCtx.opTypes[opCode] == OpType::UNKNOWN && cbCtx.opTypes[opId] == OpType::MATMUL)){ // 按照op存储，需要launch所有tile
                        // p_debug("launch in batch op: %d totalTiles: %d", opId, totalTiles);
                        for(int i = 0; i < totalTiles; i++){
                            lazyTileLaunch(opId, i, totalTiles, nullptr);
                        }
                    } else if (cbCtx.opTypes[opCode] == OpType::UNKNOWN && cbCtx.opTypes[opId] == OpType::GROUPEDMATMUL){
                        int tilesPerExpert = cbCtx.opRanges[opId].totalTiles / expertNum;
                        int tmp = 0;
                        for(int i = 0; i < totalTiles; i += tilesPerExpert){
                            int expertIdx = i / tilesPerExpert;
                            int currRow = groupList[expertIdx] - tmp;
                            tmp = groupList[expertIdx];
                            if(currRow != 0){
                                for (int localTileIdx = 0; localTileIdx < tilesPerExpert; ++localTileIdx) {
                                    lazyTileLaunch(opId, i + localTileIdx, totalTiles, nullptr);
                                }
                            }
                        }
                    } else{
                        lazyTileLaunch(opId, realTileId, totalTiles, nullptr);
                    }
                    PROFILE_END_L(lazyTileLaunch, LOG_LEVEL_0_2, curTid)
                } else {
                    // PROFILE_BEGIN_L(cacheClean, 0)
                    // if (!g_NotifyAll[opId % g_opCnts]) {
                    // if (opId == 2 || !g_PreloadDesc[opMod].notifyAll) {
                    if (!cbCtx.opRanges[opId].notifyAll) {
                        int cid = *(cbCtx.scoreboardBackup + toTileId);
                        notifyPreTileRun(cid, opId, toTileId - cbCtx.opRanges[opId].baseIndex, cbCtx.scoreboardBackup + toTileId);
                    } else {
                        uint64_t tileCnt = cbCtx.opRanges[opId].totalTiles;
                        for (uint64_t i = 0; i < tileCnt; ++i) {
                            // PROFILE_BEGIN_L(c, 0)
                            int cid = *(cbCtx.scoreboardBackup + cbCtx.opRanges[opId].baseIndex + i);  
                            // PROFILE_END_L(c, 0, curTid)
                            notifyPreTileRun(cid, opId,  i, cbCtx.scoreboardBackup + cbCtx.opRanges[opId].baseIndex + i);
                        }
                    }                    
                    // PROFILE_END_L(cacheClean, 0, curTid)
                }
                // 下发preload任务
                // if (g_nextPreload[opId % g_opCnts] && realTileId == 0) {
                // if (g_PreloadDesc[opMod].nextPreload && realTileId == 0) {
                if (cbCtx.opRanges[opId].nextPreload && realTileId == 0) {
                    PROFILE_BEGIN_L(preTileLaunch, LOG_LEVEL_0_2)
                    // uint64_t preloadOpId = opId + g_PreloadDesc[opMod].nextPreload;
                    uint64_t preloadOpId = opId + cbCtx.opRanges[opId].nextPreload;
                    uint64_t preloadTileCnt = cbCtx.opRanges[preloadOpId].totalTiles;
                    preTileLaunch(preloadOpId, -1, preloadTileCnt, cbCtx.opRanges[preloadOpId].baseIndex, (void *)(cbCtx.scoreboardBackup));
                    PROFILE_END_L(preTileLaunch, LOG_LEVEL_0_2, curTid)
                }
            }
            PROFILE_END_L(atomic_sub, LOG_LEVEL_0_2, curTid)
        }
        // PROFILE_END_L(final_cb2, 0, curTid)

        return 0;
    }
    else {
        p_info("Error");
        return 0;
    }

}
/*
int cbFunc(void *ctx, int opCode, int tileI, int tileCnt) {
    p_debug("cbFunc op %d ti %d tCnt %d", opCode, tileI, tileCnt);
    int32_t *groupList = (int32_t*)cbCtx.groupList;

#ifdef ENDLESS
    int targetLastOpTile = cbCtx.opRanges[cbCtx.opNum - 1].totalTiles; // 最後一個op的tile數量
#endif

//    if(opCode % cbCtx.layerOps == cbCtx.layerOps - 1 && tileI == 0 && opCode / cbCtx.layerOps == cbCtx.opNum / cbCtx.layerOps - 1){
//        uint32_t *maxKvSeqlen = (uint32_t*)cbCtx.maxKvSeqlen;
//        *maxKvSeqlen = maxKvSeqlen[0] + 1;
//        p_debug("update maxKvSeqlen from %u to %u", *maxKvSeqlen - 1, *maxKvSeqlen);
//    }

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

            int nullExpert1 = 0;
            int nullExpert2 = 0;
            int nullExpert = 0;
            if(cbCtx.opTypes[opCode] == OpType::GROUPEDMATMUL && cbCtx.opTypes[opId] == OpType::UNKNOWN){
                // 统计空的数量
                int tmp1 = 0;
                int tmp2 = groupList[0];

                for(int i = 0; i < tileCnt; i+= 2){ // tileCnt是专家数
                    int currRow1 = tmp2 - tmp1;
                    tmp1 = groupList[i + 1];
                    int currRow2 = tmp1 - tmp2;
                    tmp2 = groupList[i + 2];
                    nullExpert1 += (currRow1 == 0);
                    nullExpert2 += (currRow2 == 0);
                }
                nullExpert = nullExpert1 + nullExpert2;
            }
            else{
                nullExpert = 0;
            }
            if(atomic_dec(cbCtx.scoreboard + toTileId) == nullExpert){
                // p_debug("    and entered opId: %d tileI: %d 's launch workspace", opId, realTileId);
                if(cbCtx.opTypes[opId] == OpType::UNKNOWN || (cbCtx.opTypes[opCode] == OpType::UNKNOWN && cbCtx.opTypes[opId] == OpType::MATMUL)){ // 按照op存储，需要launch所有tile
                    // p_debug("launch in batch op: %d totalTiles: %d", opId, totalTiles);
                    for(int i = 0; i < totalTiles; i++){
                        lazyTileLaunch(opId, i, totalTiles, nullptr);
                    }
                } else if (cbCtx.opTypes[opCode] == OpType::UNKNOWN && cbCtx.opTypes[opId] == OpType::GROUPEDMATMUL){
                    int tmp = 0;
                    for(int i = 0; i < totalTiles; i++){
                        int currRow = groupList[i] - tmp;
                        tmp = groupList[i];
                        if(currRow != 0){
                            lazyTileLaunch(opId, i, totalTiles, nullptr);
                        }
                    }
                } else{ // 按照tile存储，仅需要launch当前tile
                    // p_debug("launch in single op: %d tileI: %d totalTiles: %d", opId, realTileId, totalTiles);
                    // 常规的，下发所有应下发的tile
//                    if(cbCtx.opTypes[opId] == OpType::MoeInitRouting){
                        lazyTileLaunch(opId, realTileId, totalTiles, nullptr);
//                    }
//                    // 非常规的，下发非空tile
//                    if(cbCtx.opTypes[opId] == OpType::GROUPEDMATMUL || cbCtx.opTypes[opId] == OpType::SWIGLU){
//                        int currRow = (realTileId == 0) ? groupList[realTileId] : groupList[realTileId] - groupList[realTileId - 1];
//                        if(currRow != 0){
//                            lazyTileLaunch(opId, realTileId, totalTiles, nullptr);
//                        }
//                        else{
//                            // 12 拉起 13 时，会将13有效的launch，无效的直接callback
//                            //   无效13的callback，会催生无效14和无效15的callback
//                            //     但是在碰到16时，会等待有效15的执行完成
//                            //   有效13的tileLaunch，
//                            // p_debug("skip one tile for tileId %d of opId %d\n", realTileId, opId);
//                            // 直接解依赖，无需进行launch
//                            // cbFunc(ctx, opId, realTileId, totalTiles);
//                        }
//                    }
                }
            }
            if(cbCtx.opTypes[opId] == OpType::UNKNOWN || (cbCtx.opTypes[opCode] == OpType::UNKNOWN &&
            cbCtx.opTypes[opId] == OpType::GROUPEDMATMUL) || cbCtx.opTypes[opId] == OpType::UNKNOWN ||
            (cbCtx.opTypes[opCode] == OpType::UNKNOWN && cbCtx.opTypes[opId] == OpType::MATMUL)) { // 按照op存储，只需要更新第一个tile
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

}*/
}
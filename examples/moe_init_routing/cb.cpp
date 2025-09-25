#include <stdio.h>
#include <sys/time.h>
#include <time.h>
#include <stdlib.h>
#include <atomic>

extern "C" {
__attribute__((weak)) int tileLaunch(int opCode, int tileId, int tileCnt, void *data)
{
    return 0;
}

__attribute__((weak)) FILE *g_logfp = NULL;
#define TM_STR_LEN 30
static inline void get_now_time_str(char ts[TM_STR_LEN])
{
    time_t now_time;
    time(&now_time);
    ctime_r(&now_time, ts);
    for (int i = 0; i < TM_STR_LEN; i++)
        if (ts[i] == '\n')
            ts[i] = '\0';
}
#define p_info(fmt, ...)                                \
    {                                                   \
        if (g_logfp) {                                  \
            char ts[TM_STR_LEN];                        \
            get_now_time_str(ts);                       \
            fprintf(g_logfp,                            \
                "PK info %s  "                          \
                "%s:%d     " fmt "\n",                  \
                ts, __FILE__, __LINE__, ##__VA_ARGS__); \
            fflush(g_logfp);                            \
        }                                               \
    }
#define MAX_MRGSORT_LIST 4
#define TOTAL_AIV_CNT 40
#define MAX_MRGSORT_ROUND 2 // 40个核最多两轮merge sort后区间数不大于MAX_MRGSORT_LIST

std::atomic<int32_t> finishedCntOp0{0};
std::atomic<int32_t> finishedCntOp2{0};
std::atomic<int32_t> finishedCntOp3{0};

struct AtomicArr {
    std::atomic<int32_t> value{0};
};
AtomicArr finishedCntOp1[MAX_MRGSORT_ROUND];

inline int64_t Ceil(int64_t a, int64_t b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b;
}

int CbTilingkey0(void *ctx, int opCode, int tileId, int tileCnt)
{
    (void)ctx;
    (void)tileId;
    (void)tileCnt;
    int64_t* cbData = (int64_t*)ctx;
    int64_t gatherCore = (int64_t)cbData[3];

    switch (opCode) {
        case -1: {
            for (int g = 0; g < gatherCore; ++g) {
                tileLaunch(0, g, gatherCore, nullptr);
            }
            return 0;
        }
        case 0: {
            return 0;
        }
        default:
            return -1;
    }
}

int CbTilingkey1_3(void *ctx, int opCode, int tileId, int tileCnt)
{
    (void)ctx;
    (void)tileId;
    (void)tileCnt;
    int64_t* cbData = (int64_t*)ctx;
    int64_t gatherCore = (int64_t)cbData[3];
    int64_t srcTodstCore = (int64_t)cbData[4];
    switch (opCode) {
        case -1: {
            tileLaunch(0, 0, 1, nullptr);
            return 0;
        }
        case 0: {
            for(int g=0; g<srcTodstCore; ++g){
                tileLaunch(1, g, srcTodstCore, nullptr);
            }
            return 0;
        }
        case 1: {
            ++finishedCntOp0;
            if(finishedCntOp0 == srcTodstCore){
                for(int g=0; g<gatherCore; ++g){
                    tileLaunch(2, g, gatherCore, nullptr);
                }
            }
            return 0;
        }
        case 2:
            return 0;
        default:
            return -1;
    }
}

int MultiCoreSort(void *ctx, int opCode, int tileId, int tileCnt)
{
    int64_t* cbData = (int64_t*)ctx;
    int64_t bsCoreNum = (int64_t)cbData[1];
    int64_t msCoreNum = (int64_t)cbData[2];
    int64_t gatherCore = (int64_t)cbData[3];
    int64_t srcTodstCore = (int64_t)cbData[4];

    switch (opCode) {
        case -1: {
            for (int i = 0; i < bsCoreNum; i++) {
                tileLaunch(0, i, bsCoreNum, nullptr);
            }
            return 0;
        }
        case 0: {
            ++finishedCntOp0;
            /* batch sort完成，下发第一轮merge sort任务*/
            if (finishedCntOp0 == bsCoreNum) {
                for (int k = 0; k < Ceil(bsCoreNum, MAX_MRGSORT_LIST); ++k) {
                    tileLaunch(1, k, 1, nullptr);    // 1代表第一轮merge sort
                }
            }
            return 0;
        }
        case 1: {
            // return 0;
            int msRound = tileCnt;
            ++(finishedCntOp1[msRound - 1].value);
            int curRoundTaskCnt = Ceil(bsCoreNum, 1 << (2 * msRound));  // MAX_MRGSORT_LIST(4)等价于1<<2
            if (finishedCntOp1[msRound - 1].value.load() == curRoundTaskCnt) {    // 第msRound轮merge sort完成
                if (curRoundTaskCnt <= MAX_MRGSORT_LIST) { //最后一轮merge sort，下发下一个算子
                    // todo 下发merge sort out算子
                    p_info("merge sort finished");
                    tileLaunch(2, 0, msRound + 1, nullptr);  // merge sort out只使用1个核
                    return 0;
                }
                for (int j = 0; j < Ceil(curRoundTaskCnt, MAX_MRGSORT_LIST); ++j){  // 中间轮merge sort，下发第msRound+1轮
                    tileLaunch(1, j, msRound + 1, nullptr);
                }
            }
            return 0;
        }
        case 2: {
            p_info("merge sort out finished");
            for (int i = 0; i < srcTodstCore; i++) {
                tileLaunch(3, i, srcTodstCore, nullptr);
            }
            return 0;
        }
        case 3: {
            ++finishedCntOp3;
            if(finishedCntOp3 == srcTodstCore){
                for(int i = 0; i < gatherCore; ++i){
                    tileLaunch(4, i, gatherCore, nullptr);
                }
            }
            return 0;
        }
        case 4:
            return 0;
        default:
            return -1;
    }
}

int cbFunc(void *ctx, int opCode, int tileId, int tileCnt)
{
    p_info("cbFunc op %d t%d cnt %d ctx %p", opCode, tileId, tileCnt, ctx);
    int64_t* cbData = (int64_t*)ctx;
    int64_t tilingKey = (int64_t)cbData[0];
    if (tilingKey == 0){
        return CbTilingkey0(ctx, opCode, tileId, tileCnt);
    }
    else if(tilingKey == 1 || tilingKey == 3) {
        return CbTilingkey1_3(ctx, opCode, tileId, tileCnt);
    } else if (tilingKey == 2 || tilingKey == 4) {
        return MultiCoreSort(ctx, opCode, tileId, tileCnt);
    } else {
        p_info("[ERROR] Invalid tilingkey %ld", tilingKey);
        return -1;
    } 
}
}
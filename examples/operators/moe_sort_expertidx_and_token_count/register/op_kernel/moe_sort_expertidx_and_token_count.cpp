#include "moe_sort_one_core.h"
#include "moe_expert_tokens_count.h"
#include "moe_common.h"
#include "mk_sync.h"
#ifdef ENABLE_PLATFORM_A5
#include "moe_sort_histogram.h"
#endif

using namespace MoeSortExpertIdxAndTokenCount;
using namespace TileOps;

#define DTYPE_X half

extern "C" __attribute__((noinline)) __aicore__ void moe_sort_expertidx_and_token_count_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args, uint16_t tileIdx, uint16_t tileNum, MkSyncCtx syncCtx)
{
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    GM_ADDR expertIdx = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR sortExpertAndTokenCount = (GM_ADDR)(ios_ptr[1]);
    GM_ADDR expandedRowIdx = (GM_ADDR)(ios_ptr[2]);
    GM_ADDR expandedExpertTokensCount = (GM_ADDR)(ios_ptr[3]);
    GM_ADDR activeExperts = (GM_ADDR)(ios_ptr[4]);

    if (args == nullptr) {
        return;
    }

    MoeSortExpertIdxAndTokenCountTilingData tilingData;
    InitTilingData(args, &tilingData);
    const MoeSortExpertIdxAndTokenCountTilingData *tilingDataConstPtr = &tilingData;

#ifdef ENABLE_PLATFORM_A5
    const int64_t histogramNk = tilingData.n * tilingData.k;
    const int64_t histogramK = tilingData.k;
    const bool histogramKExact =
        histogramK >= 1 && (histogramK & (histogramK - 1)) == 0;
    bool useHistogramPath = tilingData.n >= 1 && tilingData.k >= 1 &&
        histogramNk >= 1 && histogramNk <= MOE_SORT_HISTOGRAM_MAX_NK &&
        histogramKExact &&
        tilingData.actualExpertNum >= 1 &&
        tilingData.actualExpertNum == tilingData.expertEnd &&
        tilingData.expertStart == 0 && tilingData.dropPadMode == 0 &&
        tilingData.coreNum == 1 && tilingData.enableMoeSortHistogram == 1 &&
        tileNum == MOE_SORT_HISTOGRAM_TILE_COUNT;
    if (useHistogramPath) {
        if (tileIdx == 0) {
            TPipe pipe;
            MoeSortHistogram sortOp;
            sortOp.Init(expertIdx, expandedRowIdx, expandedExpertTokensCount, activeExperts,
                        sortExpertAndTokenCount, tilingDataConstPtr, &pipe);
            MK_SYNC_WAIT(syncCtx);
            // Keep the public workspace count region deterministic on reuse.
            GlobalTensor<int32_t> countScratch;
            countScratch.SetGlobalBuffer(
                reinterpret_cast<__gm__ int32_t *>(sortExpertAndTokenCount) + 2 * histogramNk,
                tilingData.actualExpertNum);
            InitGlobalMemory(countScratch, tilingData.actualExpertNum, 0);
            SetWaitFlag<HardEvent::MTE3_MTE2>(HardEvent::MTE3_MTE2);
            sortOp.Process();
        } else {
            MK_SYNC_WAIT(syncCtx);
        }
        return;
    }
#endif

    TPipe pipe;
    MoeSortOneCore sortOp;
    sortOp.Init(expertIdx, expandedRowIdx, sortExpertAndTokenCount, tilingDataConstPtr, &pipe, tileIdx, tileNum);
    MK_SYNC_WAIT(syncCtx);
    sortOp.Process(tileIdx, tileNum);
    AscendC::PipeBarrier<PIPE_ALL>();

    MoeExpertTokensCount expertTokensCountOp;
    expertTokensCountOp.Init(expandedExpertTokensCount, activeExperts,
        sortExpertAndTokenCount, tilingDataConstPtr, &pipe);
    expertTokensCountOp.Process(tileIdx, tileNum);
}

extern "C" __global__ __aicore__ void moe_sort_expertidx_and_token_count()
{
}

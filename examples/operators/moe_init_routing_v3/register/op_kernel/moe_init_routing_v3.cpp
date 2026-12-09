#include "moe_v3_gather_mxfp8_quant.h"
#include "moe_v3_token_scatter.h"
#include "moe_common.h"
#include "mk_sync.h"

using namespace MoeInitRoutingV3;
using namespace TileOps;

#define DTYPE_X half

extern "C" __attribute__((noinline)) __aicore__ void moe_init_routing_v3_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args, uint16_t tileIdx, uint16_t tileNum, MkSyncCtx syncCtx)
{
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    GM_ADDR x = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR expertIdx = (GM_ADDR)(ios_ptr[1]);
    GM_ADDR expandedRowIdx = (GM_ADDR)(ios_ptr[2]);
    GM_ADDR sortExpertAndTokenCount = (GM_ADDR)(ios_ptr[3]);
    GM_ADDR expandedX = (GM_ADDR)(ios_ptr[4]);
    GM_ADDR expandedScale = (GM_ADDR)(ios_ptr[5]);

    if (args == nullptr) {
        return;
    }

    MoeInitRoutingV3TilingData tilingData;
    InitTilingData(args, &tilingData);
    const MoeInitRoutingV3TilingData *tilingDataConstPtr = &tilingData;
    TPipe pipe;

    MK_SYNC_WAIT(syncCtx);
    MoeGatherOutMxfp8Quant<bfloat16_t, fp8_e4m3fn_t, false> gatherMxfp8QuantOp;
    gatherMxfp8QuantOp.Init(x, sortExpertAndTokenCount, expandedX, expandedScale, tilingDataConstPtr, &pipe, tileIdx, tileNum);
#ifdef ENABLE_PLATFORM_A5
    gatherMxfp8QuantOp.ProcessTokenScatter(expandedRowIdx);
#else
    gatherMxfp8QuantOp.Process();
#endif
    pipe_barrier(PIPE_ALL);
}

extern "C" __global__ __aicore__ void moe_init_routing_v3()
{
}

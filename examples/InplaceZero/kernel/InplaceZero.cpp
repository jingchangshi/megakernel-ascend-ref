#include "InplaceZero.h"

using namespace AsdOps;
using namespace AscendC;

inline __aicore__ void InitTilingData(const __gm__ ForeachCommonTilingData *tiling_, ForeachCommonTilingData *tilingdata)
{
    tilingdata->inputsTensorUbSize=tiling_->inputsTensorUbSize;
    for(int i=0;i<MAX_TENSOR_CONT;++i)tilingdata->tensorDataCountList[i]=tiling_->tensorDataCountList[i];
    for(int i=0;i<MAX_CORE_CONT;++i)
    {
        tilingdata->tensorStartList[i]=tiling_->tensorStartList[i];
        tilingdata->tensorEndList[i]=tiling_->tensorEndList[i];
        tilingdata->tensorStartOffsetList[i]=tiling_->tensorStartOffsetList[i];
        tilingdata->tensorEndOffsetList[i]=tiling_->tensorEndOffsetList[i];
    }
    tilingdata->tilingkey=tiling_->tilingkey;
}

extern "C" __attribute__((noinline)) __aicore__ void foreach_zero_inplace_impl(GM_ADDR args, uint16_t i, uint16_t j)
    
    // GM_ADDR x,
    // GM_ADDR workspace, GM_ADDR tiling) 
{
    
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    GM_ADDR x = (GM_ADDR)(args_ptr[0]);
    GM_ADDR tiling = (GM_ADDR)(args_ptr[1]);
    uint64_t current_work_idx= i;
    uint64_t total_row_num= j;
    AsdOps::ForeachCommonTilingData tilingData;
    InitTilingData((__gm__ AsdOps::ForeachCommonTilingData*)tiling, &tilingData);
    int32_t tilingkey = tilingData.tilingkey;
    if (tilingkey==TILING_KEY_HALF) {
        ForeachZeroInplaceND<half> op;
        op.Init(x, &tilingData, i, j);
        op.Process();
    } else if (tilingkey==TILING_KEY_FLOAT) {
        ForeachZeroInplaceND<float> op;
        op.Init(x, &tilingData, i, j);
        op.Process();
    } else if (tilingkey==TILING_KEY_INT32) {
        ForeachZeroInplaceND<int> op;
        op.Init(x, &tilingData, i, j);
        op.Process();
    } 
#if __CCE_AICORE__ == 220
    else if (tilingkey==TILING_KEY_BF16) {
        ForeachZeroInplaceND<bfloat16_t> op;
        op.Init(x, &tilingData, i, j);
        op.Process();
    } 
#endif
    else if (tilingkey==TILING_KEY_INT16) {
        ForeachZeroInplaceND<int16_t> op;
        op.Init(x, &tilingData, i, j);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void foreach_zero_inplace()
{
    foreach_zero_inplace_impl(nullptr,0,0);
    return ;
}

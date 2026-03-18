#include "InplaceCopy.h"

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

extern "C" __attribute__((noinline)) __aicore__ void foreach_copy_impl(GM_ADDR args, uint16_t i, uint16_t j) 
{
    
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    GM_ADDR x = (GM_ADDR)(args_ptr[0]);
    GM_ADDR y = (GM_ADDR)(args_ptr[1]);
    GM_ADDR tiling = (GM_ADDR)(args_ptr[2]);
    AsdOps::ForeachCommonTilingData tilingData;
    InitTilingData((__gm__ AsdOps::ForeachCommonTilingData*)tiling, &tilingData);
    int32_t tilingkey = tilingData.tilingkey;

    if (tilingkey==TILING_KEY_HALF) {
        ForeachCopyND<half> op;
        op.Init(x,y,&tilingData,i,j);
        op.Process();
    } else if (tilingkey==TILING_KEY_FLOAT) {
        ForeachCopyND<float> op;
        op.Init(x,y,&tilingData,i,j);
        op.Process();
    } else if (tilingkey==TILING_KEY_INT32) {
        ForeachCopyND<int> op;
        op.Init(x,y,&tilingData,i,j);
        op.Process();
    } else if (tilingkey==TILING_KEY_BF16) {
        ForeachCopyND<bfloat16_t> op;
        op.Init(x,y,&tilingData,i,j);
        op.Process();
    } else if (tilingkey==TILING_KEY_INT16) {
        ForeachCopyND<int16_t> op;
        op.Init(x,y,&tilingData,i,j);
        op.Process();
    } else if (tilingkey==TILING_KEY_UINT16) {
        ForeachCopyND<uint16_t> op;
        op.Init(x,y,&tilingData,i,j);
        op.Process();
    } else if (tilingkey==TILING_KEY_INT8) {
        ForeachCopyND<int8_t> op;
        op.Init(x,y,&tilingData,i,j);
        op.Process();
    } else if (tilingkey==TILING_KEY_UINT8) {
        ForeachCopyND<uint8_t> op;
        op.Init(x,y,&tilingData,i,j);
        op.Process();
    } else if (tilingkey==TILING_KEY_UINT32) {
        ForeachCopyND<uint32_t> op;
        op.Init(x,y,&tilingData,i,j);
        op.Process();
    } else if (tilingkey==TILING_KEY_INT64) {
        ForeachCopyND<int64_t> op;
        op.Init(x,y,&tilingData,i,j);
        op.Process();
    } else if (tilingkey==TILING_KEY_UINT64) {
        ForeachCopyND<uint64_t> op;
        op.Init(x,y,&tilingData,i,j);
        op.Process();
    } else if (tilingkey==TILING_KEY_DOUBLE) {
        ForeachCopyND<double> op;
        op.Init(x,y,&tilingData,i,j);
        op.Process();
    } else if (tilingkey==TILING_KEY_BOOL) {
        ForeachCopyND<bool> op;
        op.Init(x,y,&tilingData,i,j);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void foreach_copy()
{
    foreach_copy_impl(nullptr,0,0);
    return;
}
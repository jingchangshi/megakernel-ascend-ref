#include "arg_max_v2.h"

using namespace AscendC;

extern "C" __attribute__((noinline)) __aicore__
void tiled_arg_max_v2_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt)
{
    (void)tCnt;
    __gm__ uint64_t* ios_ptr = (__gm__ uint64_t*)ios;
    
    GM_ADDR logits    = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR workspace = (GM_ADDR)(ios_ptr[1]);
    GM_ADDR tokenIds  = (GM_ADDR)(ios_ptr[2]);

    const __gm__ ArgMaxV2OpArgs* tgm = (const __gm__ ArgMaxV2OpArgs*)args;
    ArgMaxV2OpArgs td;
    td.aSize         = tgm->aSize;
    td.cutASize      = tgm->cutASize;
    td.rSize         = tgm->rSize;
    td.cutRSize      = tgm->cutRSize;
    td.nextASize     = tgm->nextASize;
    td.cutNextASize  = tgm->cutNextASize;
    td.realCoreNum   = tgm->realCoreNum;
    td.blkFactor     = tgm->blkFactor;
    td.blkTailFactor = tgm->blkTailFactor;
    td.tilingMode    = tgm->tilingMode;
    td.isRaSplit     = tgm->isRaSplit;
    td.workSpaceSize = tgm->workSpaceSize;
    td.batch         = tgm->batch;
    td.vocabSize     = tgm->vocabSize;
    td.strideBatch   = tgm->strideBatch;
    td.inputDtype    = tgm->inputDtype;

    TPipe pipe;

    if (td.inputDtype == ARG_MAX_V2_DTYPE_FP16) {
        ArgMaxWithValueGroupReduce<half, int32_t, int32_t, false, false> op;
        op.Init(logits, tokenIds, (GM_ADDR)nullptr, workspace, &td, &pipe, tId);
        op.Process();
    } else if (td.inputDtype == ARG_MAX_V2_DTYPE_BF16) {
        ArgMaxWithValueGroupReduce<bfloat16_t, int32_t, int32_t, false, false> op;
        op.Init(logits, tokenIds, (GM_ADDR)nullptr, workspace, &td, &pipe, tId);
        op.Process();
    } else {
        ArgMaxWithValueGroupReduce<float, int32_t, int32_t, false, false> op;
        op.Init(logits, tokenIds, (GM_ADDR)nullptr, workspace, &td, &pipe, tId);
        op.Process();
    }
}

extern "C" __attribute__((noinline)) __aicore__ void tiled_arg_max_v2()
{
    tiled_arg_max_v2_impl(nullptr, nullptr, 0, 0);
}
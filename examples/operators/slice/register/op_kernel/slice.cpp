/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Slice Kernel - 切片算子
 */

#include "slice.h"

using namespace AscendC;
using namespace mk::operators;

extern "C" __attribute__((noinline)) __aicore__ void slice_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args,
    uint16_t tId, uint16_t tCnt)
{
    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR x       = (GM_ADDR)(args_ptr[0]);
    GM_ADDR offsets = (GM_ADDR)(args_ptr[1]);
    GM_ADDR size    = (GM_ADDR)(args_ptr[2]);
    GM_ADDR y       = (GM_ADDR)(args_ptr[3]);

    KernelSlice<bfloat16_t> op;
    op.Init(x, offsets, size, y, args, tId, tCnt);
    op.Process();
}

extern "C" __global__ __aicore__ void slice()
{
    slice_impl(nullptr, nullptr, 0, 0);
}
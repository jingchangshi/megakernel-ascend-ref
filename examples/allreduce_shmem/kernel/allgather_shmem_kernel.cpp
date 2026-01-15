/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "shmem_api.h"
#include "../tiling/allreduce_tiling.h"
#include "allreduce.h"
// inData必须在本卡的shmem上

// inData shmem 16*2048 + 8*2048 +flg
// outData 16*2048

__aicore__ void all_gather_shmem(GM_ADDR inData, GM_ADDR outData, GM_ADDR shmemPtr, uint32_t len, uint32_t rank, uint32_t rankSize, uint32_t i)
{
    size_t flag_offset = 99 * MB_SIZE;

    // 总共2*rankSize个flag，前rankSize个flag是remoteflag，后rankSize个flag是localFlag
    __gm__ int32_t* flag_ptr = (__gm__ int32_t*)(reinterpret_cast<GM_ADDR>(shmemPtr) + flag_offset);
    __gm__ int32_t* local_flag_ptr = flag_ptr + (i + rankSize) * FLAG_STRIDE;
    int32_t local_flag_value = *local_flag_ptr;

    local_flag_value += 1;
    *local_flag_ptr = local_flag_value;
    // 更新自己的第i个flag
    shmemx_signal_op(local_flag_ptr, local_flag_value, SHMEM_SIGNAL_SET, rank);

    // set第i卡的第rank个flag，
    __gm__ int32_t* set_flag_ptr = flag_ptr + rank * FLAG_STRIDE;
    __gm__ int32_t* wait_flag_ptr = flag_ptr + i * FLAG_STRIDE;
    shmemx_signal_op(set_flag_ptr, local_flag_value, SHMEM_SIGNAL_SET, i);
    // wait 本卡的第i个flag
    shmem_signal_wait_until(wait_flag_ptr, SHMEM_CMP_EQ, local_flag_value);

    // 从第i个卡搬运data
    GM_ADDR src_ptr = reinterpret_cast<GM_ADDR>(shmem_ptr(inData, i));
    GM_ADDR dst_ptr = reinterpret_cast<GM_ADDR>(outData) + i * len;
    AscendC::GlobalTensor<uint8_t> src;
    src.SetGlobalBuffer(src_ptr);
    AscendC::GlobalTensor<uint8_t> dst;
    dst.SetGlobalBuffer(dst_ptr);
    CopyGMToGM(dst, src, len, len);
    AscendC::PipeBarrier<PIPE_ALL>();
}

inline __aicore__ void reduce_scatter_shmem(GM_ADDR inData, GM_ADDR outData, GM_ADDR shmemPtr, uint32_t len, uint32_t rank, uint32_t rankSize, uint32_t i)
{
    size_t flag_offset = 99 * MB_SIZE;

//     总共2*rankSize个flag，前rankSize个flag是remoteflag，后rankSize个flag是localFlag
    __gm__ int32_t* flag_ptr = (__gm__ int32_t*)(reinterpret_cast<GM_ADDR>(shmemPtr) + flag_offset);
    __gm__ int32_t* local_flag_ptr = flag_ptr + (i + rankSize) * FLAG_STRIDE;
    int32_t local_flag_value = *local_flag_ptr;
    
    local_flag_value += 1;
    *local_flag_ptr = local_flag_value;
    // 更新自己的第i个flag
    shmemx_signal_op(local_flag_ptr, local_flag_value, SHMEM_SIGNAL_SET, rank);

    // set第i卡的第rank个flag，
    __gm__ int32_t* set_flag_ptr = flag_ptr + rank * FLAG_STRIDE;
    __gm__ int32_t* wait_flag_ptr = flag_ptr + i * FLAG_STRIDE;
    shmemx_signal_op(set_flag_ptr, local_flag_value, SHMEM_SIGNAL_SET, i);
    // wait 本卡的第i个flag
    shmem_signal_wait_until(wait_flag_ptr, SHMEM_CMP_EQ, local_flag_value);

    // 从第i个卡搬运data
    AscendC::SetAtomicAdd<uint8_t>();
    AscendC::PipeBarrier<PIPE_ALL>();
    GM_ADDR src_ptr = reinterpret_cast<GM_ADDR>(shmem_ptr(inData, i));
    GM_ADDR dst_ptr = reinterpret_cast<GM_ADDR>(outData);
    AscendC::GlobalTensor<uint8_t> src;
    src.SetGlobalBuffer(src_ptr + rank * len / rankSize);
    AscendC::GlobalTensor<uint8_t> dst;
    dst.SetGlobalBuffer(dst_ptr);
    CopyGMToGM(dst, src, len / rankSize, len / rankSize);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::SetAtomicNone();
}

// for shmem
extern "C" __attribute__((noinline)) __aicore__ void all_gather_kernel_real(GM_ADDR inData, GM_ADDR outData, GM_ADDR shmemPtr, uint32_t len, uint32_t rank, uint32_t rankSize, uint16_t i){
//    i = get_block_idx();
    if (i >= rankSize) {
        return;
    }
    all_gather_shmem(inData, outData, shmemPtr, len, rank, rankSize, i);
}

extern "C" __attribute__((noinline)) __aicore__ void reduce_scatter_real(GM_ADDR inData, GM_ADDR outData, GM_ADDR shmemPtr, uint32_t len, uint32_t rank, uint32_t rankSize, uint16_t i){
//    i = get_block_idx();
    if (i >= rankSize) {
        return;
    }
    reduce_scatter_shmem(inData, outData, shmemPtr, len, rank, rankSize, i);
}

extern "C" __attribute__((noinline)) __aicore__ void all_gather_kernel_impl(__gm__ uint8_t* args, uint16_t i, uint16_t j)
{
    __gm__ AllGatherTilingData *args_ptr = (__gm__ AllGatherTilingData*)args;
    __gm__ uint64_t *args_ptr2 = (__gm__ uint64_t*)args;
    GM_ADDR inData = (GM_ADDR)(args_ptr2[0]);
    GM_ADDR outData = (GM_ADDR)(args_ptr2[1]);
    GM_ADDR shmemPtr = (GM_ADDR)(args_ptr2[2]);
    uint32_t len = args_ptr->len;
    uint32_t rank = args_ptr->rank;
    uint32_t rankSize = args_ptr->rankSize;
    all_gather_kernel_real(inData, outData, shmemPtr, len, rank, rankSize, i);
}

extern "C" __attribute__((noinline)) __aicore__ void reduce_scatter_kernel_impl(__gm__ uint8_t* args, uint16_t i, uint16_t j)
{
    __gm__ AllGatherTilingData *args_ptr = (__gm__ AllGatherTilingData*)args;
    __gm__ uint64_t *args_ptr2 = (__gm__ uint64_t*)args;
    GM_ADDR inData = (GM_ADDR)(args_ptr2[0]);
    GM_ADDR outData = (GM_ADDR)(args_ptr2[1]);
    GM_ADDR shmemPtr = (GM_ADDR)(args_ptr2[2]);
    uint32_t len = args_ptr->len;
    uint32_t rank = args_ptr->rank;
    uint32_t rankSize = args_ptr->rankSize;
    reduce_scatter_real(inData, outData, shmemPtr, len, rank, rankSize, i);
}

extern "C" __attribute__((noinline)) __aicore__ void allreduce_kernel_impl(__gm__ uint8_t* args, uint16_t i, uint16_t j)
{
    __gm__ AllGatherTilingData *args_ptr = (__gm__ AllGatherTilingData*)args;
    __gm__ uint64_t *args_ptr2 = (__gm__ uint64_t*)args;
    GM_ADDR inData = (GM_ADDR)(args_ptr2[0]);
    GM_ADDR outData = (GM_ADDR)(args_ptr2[1]);
    GM_ADDR shmemPtr = (GM_ADDR)(args_ptr2[2]);
    uint32_t len = args_ptr->len;
    uint32_t rank = args_ptr->rank;
    uint32_t rankSize = args_ptr->rankSize;
    if (i >= rankSize) {
        return;
    }
    all_reduce_shmem<bfloat16_t>(inData, outData, shmemPtr, len, rank, rankSize, i);
}



extern "C" __global__ __aicore__ void all_gather_kernel(){
    all_gather_kernel_impl(nullptr, 0, 0);
}

extern "C" __global__ __aicore__ void reduce_scatter_kernel(){
    reduce_scatter_kernel_impl(nullptr, 0, 0);
}

extern "C" __global__ __aicore__ void allreduce_kernel(){
    allreduce_kernel_impl(nullptr, 0, 0);
}
//extern "C" void all_gather_kernel_launch(uint32_t block_dim, void *stream, uint8_t *input, uint8_t *output,
//                           uint8_t *shmem, uint32_t len, uint32_t rank, uint32_t rankSize)
//{
//    all_gather_kernel<<<block_dim, nullptr, stream>>>(input, output, shmem, len, rank, rankSize);
//}
// for megakernel
// extern "C" __attribute__((noinline)) __aicore__ void all_gather_impl(__gm__ uint8_t* args, uint16_t i, uint16_t j)
// {
//     __gm__ AllGatherTilingData *params = (__gm__ AllGatherTilingData*)args;
//     all_gather_shmem(params->inData, params->outData, params->shmemPtr, params->len, params->rank, params->rankSize, i);
    
// }

// extern "C" __global__ __aicore__ void all_gather(){
//     all_gather_impl(nullptr, 0, 0);
// }


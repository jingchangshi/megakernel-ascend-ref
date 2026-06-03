#ifndef MEGAKERNEL_ALLGATHER_H
#define MEGAKERNEL_ALLGATHER_H

#include "kernel_operator.h"
#include "shmem.h"
#include "../op_host/allgather_tiling.h"
using namespace AscendC;
constexpr size_t AG_MB_SIZE = 1024 * 1024;
constexpr size_t AG_FLAG_STRIDE = 16;

template<typename T>
inline __aicore__ void ag_CopyGMToGM(
    AscendC::GlobalTensor<T> dst,
    AscendC::GlobalTensor<T> src,
    int32_t elemNum,
    int32_t ubMoveNum
)
{
    if (ubMoveNum > 90 * 1024) {
        ubMoveNum = 90 * 1024;
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

    constexpr int32_t BufferNum = 2;
    int tmpBufferSize = 32 * 1024 / sizeof(T);
    AscendC::LocalTensor<T> tmpBuffer1;
    tmpBuffer1.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    tmpBuffer1.address_.bufferAddr = reinterpret_cast<uint64_t>(0UL);
    uint64_t tmpBufferOffset = 96 * 1024UL;
    AscendC::LocalTensor<T> tmpBuffer2;
    tmpBuffer2.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    tmpBuffer2.address_.bufferAddr = reinterpret_cast<uint64_t>(tmpBufferOffset);

    int pingpongId = 0;
    auto processCount = AscendC::DivCeil(elemNum, ubMoveNum);
    for (uint32_t processIndex = 0; processIndex < processCount; ++processIndex) {
        uint32_t curProcessNum = (processIndex == processCount - 1) ? elemNum - ubMoveNum * (processCount - 1) : ubMoveNum;
        AscendC::TEventID EVENT_ID = pingpongId == 0 ? EVENT_ID0 : EVENT_ID1;
        AscendC::LocalTensor<T> buf = pingpongId == 0 ? tmpBuffer1 : tmpBuffer2;
        auto processOffset = processIndex * ubMoveNum;

        auto inputOffset = processOffset;
        auto outputOffset = processOffset;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
        AscendC::DataCopyExtParams dataCopyParams(
            1,
            curProcessNum * sizeof(T),
            0,
            0,
            0
        );
        AscendC::DataCopyPadExtParams<T> padParams(false, 0, 0, 0);
        AscendC::DataCopyPad(buf, src[inputOffset], dataCopyParams, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID);
        AscendC::DataCopyPad(dst[outputOffset], buf, dataCopyParams);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
        pingpongId = (pingpongId + 1) % BufferNum;
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
}

inline __aicore__ void all_gather_shmem(GM_ADDR inData, GM_ADDR outData, GM_ADDR shmemPtr, uint32_t len, uint32_t rank, uint32_t rankSize, uint32_t i)
{
    size_t flag_offset = 99 * AG_MB_SIZE;

    __gm__ int32_t* flag_ptr = (__gm__ int32_t*)(shmemPtr + flag_offset);
    __gm__ int32_t* local_flag_ptr = flag_ptr + (i + rankSize) * AG_FLAG_STRIDE;
    int32_t local_flag_value = *local_flag_ptr;

    local_flag_value += 1;
    *local_flag_ptr = local_flag_value;
    shmemx_signal_op(local_flag_ptr, local_flag_value, ACLSHMEM_SIGNAL_SET, rank);

    __gm__ int32_t* set_flag_ptr = flag_ptr + rank * AG_FLAG_STRIDE;
    __gm__ int32_t* wait_flag_ptr = flag_ptr + i * AG_FLAG_STRIDE;
    shmemx_signal_op(set_flag_ptr, local_flag_value, ACLSHMEM_SIGNAL_SET, i);
    shmem_signal_wait_until(wait_flag_ptr, ACLSHMEM_CMP_EQ, local_flag_value);

    GM_ADDR src_ptr = reinterpret_cast<GM_ADDR>(shmem_ptr(inData, i));
    GM_ADDR dst_ptr = reinterpret_cast<GM_ADDR>(outData) + i * len;
    AscendC::GlobalTensor<uint8_t> src;
    src.SetGlobalBuffer(src_ptr);
    AscendC::GlobalTensor<uint8_t> dst;
    dst.SetGlobalBuffer(dst_ptr);
    ag_CopyGMToGM(dst, src, len, len);
    AscendC::PipeBarrier<PIPE_ALL>();
}

#endif

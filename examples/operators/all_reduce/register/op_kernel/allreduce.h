//
// Created by x00464572 on 2025/11/21.
//

#ifndef MEGAKERNEL_ALLREDUCE_H
#define MEGAKERNEL_ALLREDUCE_H
#include "kernel_operator.h"
#include "shmem.h"
#include "../op_host/allreduce_tiling.h"
using namespace AscendC;
constexpr size_t MB_SIZE = 1024 * 1024;
constexpr size_t FLAG_TAIL_OFFSET = MB_SIZE;
constexpr size_t FLAG_STRIDE = 16;      // 16个int组成一个64bit的cache
constexpr size_t A3_UB_SIZE = 90 * 1024;
// shmemPtr 为独立 workspace (ShmemRecyclable)，inData/outData 在普通 GM 上
template<typename T>
inline __aicore__ void CopyGMToGM(
    AscendC::GlobalTensor<T> dst,
    AscendC::GlobalTensor<T> src,
    int32_t elemNum,
    int32_t ubMoveNum
)
{
    uint32_t ubSize = A3_UB_SIZE ;
#ifdef ENABLE_PLATFORM_A5
    ubSize = AscendC::GetUBSizeInBytes();
#endif
    if (ubMoveNum > ubSize / sizeof(T) / 2 ) {
        ubMoveNum = (ubSize / sizeof(T) / 2 ); 
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);


    constexpr int32_t BufferNum = 2;
    AscendC::LocalTensor<T> tmpBuffer1;
    tmpBuffer1.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    tmpBuffer1.address_.bufferAddr = reinterpret_cast<uint64_t>(0UL);
    uint64_t tmpBufferOffset = ubSize / BufferNum; // half of UB size
    AscendC::LocalTensor<T> tmpBuffer2;
    tmpBuffer2.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    tmpBuffer2.address_.bufferAddr = reinterpret_cast<uint64_t>(tmpBufferOffset);

    // [ReduceScatter] 2. Pre Interface Sync
    int pingpongId = 0;
    auto processCount = AscendC::DivCeil(elemNum, ubMoveNum);
    for (uint32_t processIndex = 0; processIndex < processCount; ++processIndex) {
        uint32_t curProcessNum = (processIndex == processCount - 1) ? elemNum - ubMoveNum * (processCount - 1) : ubMoveNum;
        AscendC::TEventID EVENT_ID = pingpongId == 0 ? EVENT_ID0 : EVENT_ID1;
        AscendC::LocalTensor<T> buf = pingpongId == 0 ? tmpBuffer1 : tmpBuffer2;
        auto processOffset = processIndex * ubMoveNum;  // 元素个数偏移

        auto inputOffset = processOffset;
        auto outputOffset = processOffset;
        // [ReduceScatter] 2. Pre Interface Sync
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
        // [ReduceScatter] 3. Start shmem_mte_get_mem_nbi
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

        // [ReduceScatter] 4. Post Interface Sync
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
        pingpongId = (pingpongId + 1) % BufferNum;
    }
    // [ReduceScatter] 4. Post Interface Sync

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
}
template<typename T, bool COPY_ALLGATHER_OUTPUT = true>
inline __aicore__ GM_ADDR all_reduce_shmem(GM_ADDR inData, GM_ADDR outData, GM_ADDR shmemPtr, uint32_t len, uint32_t rank, uint32_t rankSize, uint32_t i)
{
    size_t flag_offset = 99 * MB_SIZE;

    // 前 rankSize 个是 remote flags，后 rankSize 个是 local flags；
    // 再预留两个 generation flags 用于 input-ready 和 reduce-base-ready。
    __gm__ int32_t* flag_ptr = (__gm__ int32_t*)(shmemPtr + flag_offset);
    __gm__ int32_t* local_flag_ptr = flag_ptr + (i + rankSize) * FLAG_STRIDE;
    int32_t local_flag_value = *local_flag_ptr;
    __gm__ int32_t* set_flag_ptr = nullptr;
    __gm__ int32_t* wait_flag_ptr = nullptr;

    local_flag_value += 1;
    *local_flag_ptr = local_flag_value;
    dcci((__gm__ int32_t *)local_flag_ptr, SINGLE_CACHE_LINE, CACHELINE_OUT);
    // Phase 0: tile 0 stages inData into the SHMEM workspace.  The other tiles
    // wait for the versioned ready flag before starting cross-rank reads.
    {
        // Use the per-invocation generation instead of a permanent value of
        // 1.  The workspace is reused by every all-reduce in the model; a
        // constant ready flag lets later invocations consume stale input.
        __gm__ int32_t* ready_flag = flag_ptr + 2 * rankSize * FLAG_STRIDE;
        if (i == 0) {
            AscendC::GlobalTensor<T> gm_src;
            gm_src.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(inData));
            AscendC::GlobalTensor<T> shmem_dst;
            shmem_dst.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(shmemPtr));
            CopyGMToGM<T>(shmem_dst, gm_src, len, len);
            AscendC::PipeBarrier<PIPE_ALL>();
            shmemx_signal_op(
                ready_flag, local_flag_value, ACLSHMEM_SIGNAL_SET, rank);
        } else {
            shmem_signal_wait_until(
                ready_flag, ACLSHMEM_CMP_EQ, local_flag_value);
        }
    }

    GM_ADDR interData = shmemPtr + len * sizeof(T);
    __gm__ T* src_ptr = reinterpret_cast<__gm__ T*>(shmem_ptr(shmemPtr, i));
    __gm__ T* dst_ptr = reinterpret_cast<__gm__ T*>(interData);
    AscendC::GlobalTensor<T> src;
    src.SetGlobalBuffer(src_ptr + rank * len / rankSize);
    AscendC::GlobalTensor<T> dst;
    dst.SetGlobalBuffer(dst_ptr);
    // The rank tile initializes interData with this rank's own contribution.
    // Other tiles must not issue atomic adds until that ordinary copy is
    // complete.  Keep this readiness state separate from local_flag_ptr,
    // which was already advanced at function entry and therefore cannot be
    // used as a completion signal for the copy.
    __gm__ int32_t* reduce_ready_flag =
        flag_ptr + (2 * rankSize + 1) * FLAG_STRIDE;
    if (i == rank) {
        CopyGMToGM(dst, src, len / rankSize, len / rankSize);
        shmemx_signal_op(
            reduce_ready_flag, local_flag_value,
            ACLSHMEM_SIGNAL_SET, rank);
    } else {        // 其他core：先等第rank个core完成普通写，再通知其他卡，等待其他卡的信号，再从其他卡搬运data
        // 等待 tile i==rank 完成本卡数据的普通写，避免 atomic add 被普通写覆盖
        shmem_signal_wait_until(
            reduce_ready_flag, ACLSHMEM_CMP_EQ, local_flag_value);
        shmemx_signal_op(local_flag_ptr, local_flag_value, ACLSHMEM_SIGNAL_SET, rank);
        // set第i卡的第rank个flag，
        set_flag_ptr = flag_ptr + rank * FLAG_STRIDE;
        wait_flag_ptr = flag_ptr + i * FLAG_STRIDE;
        shmemx_signal_op(set_flag_ptr, local_flag_value, ACLSHMEM_SIGNAL_SET, i);
        // wait 本卡的第i个remote flag
        shmem_signal_wait_until(wait_flag_ptr, ACLSHMEM_CMP_EQ, local_flag_value);

        // 从第i个卡搬运data
        AscendC::SetAtomicAdd<T>();
        AscendC::PipeBarrier<PIPE_ALL>();

        CopyGMToGM(dst, src, len / rankSize, len / rankSize);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SetAtomicNone();
    }

    // 完成RS，本卡卡内同步保证结果完整
    flag_ptr = (__gm__ int32_t*)(shmemPtr + flag_offset);
    local_flag_ptr = flag_ptr + (i + rankSize) * FLAG_STRIDE;

    local_flag_value += 1;
    *local_flag_ptr = local_flag_value;
    dcci((__gm__ int32_t *)local_flag_ptr, SINGLE_CACHE_LINE, CACHELINE_OUT);
    shmemx_signal_op(local_flag_ptr, local_flag_value, ACLSHMEM_SIGNAL_SET, rank);
    for (int local_flag_id = 0; local_flag_id < rankSize; local_flag_id++) {
        if (local_flag_id == i) {
            continue;
        }
        __gm__ int32_t* ith_local_flag_ptr = flag_ptr + (local_flag_id + rankSize) * FLAG_STRIDE;
        shmem_signal_wait_until(ith_local_flag_ptr, ACLSHMEM_CMP_EQ, local_flag_value);
    }
    // 远端同步
    // set第i卡的第rank个flag，
    set_flag_ptr = flag_ptr + rank * FLAG_STRIDE;
    wait_flag_ptr = flag_ptr + i * FLAG_STRIDE;
    shmemx_signal_op(set_flag_ptr, local_flag_value, ACLSHMEM_SIGNAL_SET, i);
    // wait 本卡的第i个remote flag
    shmem_signal_wait_until(wait_flag_ptr, ACLSHMEM_CMP_EQ, local_flag_value);

    // 从第i个卡搬运data
    src_ptr = reinterpret_cast<__gm__ T*>(shmem_ptr(interData, i));
    src.SetGlobalBuffer(src_ptr);
    if constexpr (COPY_ALLGATHER_OUTPUT) {
        dst_ptr = reinterpret_cast<__gm__ T*>(outData) + i * len / rankSize;
        dst.SetGlobalBuffer(dst_ptr);
        CopyGMToGM(dst, src, len / rankSize, len / rankSize);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    return reinterpret_cast<GM_ADDR>(src_ptr);
}
#endif //MEGAKERNEL_ALLREDUCE_H

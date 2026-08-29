#ifdef ENABLE_PLATFORM_A3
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
template<typename T>
inline __aicore__ void all_reduce_shmem(GM_ADDR inData, GM_ADDR outData, GM_ADDR shmemPtr, uint32_t len, uint32_t rank, uint32_t rankSize, uint32_t i)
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
    // Phase 0: tile 0 把 inData(GM) 拷贝到 shmemPtr(shmem workspace)
    // 之后所有跨卡读取用 shmem_ptr(shmemPtr, i) 而非 shmem_ptr(inData, i)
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
        // shmem_signal_wait_until(
        //    reduce_ready_flag, ACLSHMEM_CMP_EQ, local_flag_value);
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
    dst_ptr = reinterpret_cast<__gm__ T*>(outData) + i * len / rankSize;
    src.SetGlobalBuffer(src_ptr);
    dst.SetGlobalBuffer(dst_ptr);
    CopyGMToGM(dst, src, len / rankSize, len / rankSize);
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif //MEGAKERNEL_ALLREDUCE_H

#else
//
// One-shot allreduce kernel (in-place replacement of the original ring allreduce).
//

#ifndef MEGAKERNEL_ALLREDUCE_H
#define MEGAKERNEL_ALLREDUCE_H

#include "kernel_operator.h"
#include "shmem.h"

using namespace AscendC;

constexpr uint32_t ONE_SHOT_FLAG_STRIDE = ALL_REDUCE_SYNC_FLAG_STRIDE;
constexpr uint32_t ONE_SHOT_A3_UB_SIZE = 90 * 1024;

inline __aicore__ uint32_t GetOneShotUbSize()
{
    uint32_t ubSize = ONE_SHOT_A3_UB_SIZE;
#ifdef ENABLE_PLATFORM_A5
    ubSize = AscendC::GetUBSizeInBytes();
#endif
    return ubSize;
}

template<typename T>
inline __aicore__ void CopyOneShotGMToGM(
    AscendC::GlobalTensor<T> dst,
    AscendC::GlobalTensor<T> src,
    int32_t elemNum,
    int32_t ubMoveNum
)
{
    uint32_t ubSize = GetOneShotUbSize();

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

inline __aicore__ void GetOneShotChunkInfo(
    uint32_t totalRows,
    uint32_t rowSize,
    uint32_t rankSize,
    uint32_t chunkId,
    uint32_t &chunkOffset,
    uint32_t &chunkLen)
{
    // uint32_t baseRows = totalRows / rankSize;
    // uint32_t extraRows = totalRows % rankSize;
    // uint32_t chunkRows = baseRows + (chunkId < extraRows ? 1 : 0);
    // uint32_t rowOffset = chunkId * baseRows + (chunkId < extraRows ? chunkId : extraRows);
    // chunkOffset = rowOffset * rowSize;
    // chunkLen = chunkRows * rowSize;
    uint32_t totalCount = totalRows * rowSize;
    chunkLen = totalCount / rankSize;
    chunkOffset = chunkId * chunkLen;
}

template <typename T>
inline __aicore__ void ReduceBlockPrologue(
    GM_ADDR stageShmem,
    uint32_t elementOffset,
    uint32_t currentElements)
{
    AscendC::LocalTensor<T> sumBuffer;
    sumBuffer.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    sumBuffer.address_.bufferAddr = static_cast<uint64_t>(0UL);

    AscendC::GlobalTensor<T> stage;
    stage.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(stageShmem));

    AscendC::DataCopyExtParams copyParams(1, currentElements * sizeof(T), 0, 0, 0);
    AscendC::DataCopyPadExtParams<T> padParams(false, 0, 0, 0);
    AscendC::DataCopyPad(sumBuffer, stage[elementOffset], copyParams, padParams);
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <typename T>
inline __aicore__ void ReduceBlockMainloop(
    GM_ADDR stageShmem,
    uint32_t elementOffset,
    uint32_t currentElements,
    uint32_t rank,
    uint32_t readyMask)
{
    AscendC::LocalTensor<T> sumBuffer;
    sumBuffer.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    sumBuffer.address_.bufferAddr = static_cast<uint64_t>(0UL);

    AscendC::LocalTensor<T> peerBuffer;
    peerBuffer.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    peerBuffer.address_.bufferAddr = static_cast<uint64_t>(currentElements * sizeof(T));

    AscendC::DataCopyExtParams copyParams(1, currentElements * sizeof(T), 0, 0, 0);
    AscendC::DataCopyPadExtParams<T> padParams(false, 0, 0, 0);

    // copy 阶段：所有 peer 的跨卡 DataCopyPad 背靠背全发出，MTE2 硬件流水并行处理多个远端读，互相隐藏通信延迟。
    // 每 peer 配一个 MTE2_V event，供 add 阶段按 peer 粒度等待，避免 全局 PipeBarrier 把 copy 与 add 强制串行。
    uint32_t mask = readyMask;
    uint32_t peerIdx = 0;
    while (mask != 0) {
        if ((mask & 1u) && (peerIdx != rank)) {
            __gm__ T *remoteStage = reinterpret_cast<__gm__ T *>(shmem_ptr(stageShmem, peerIdx));
            AscendC::GlobalTensor<T> remote;
            remote.SetGlobalBuffer(remoteStage);
            uint32_t peerBufferOffset = peerIdx * currentElements;
            AscendC::DataCopyPad(peerBuffer[peerBufferOffset], remote[elementOffset], copyParams, padParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(static_cast<AscendC::TEventID>(peerIdx));
        }

        mask >>= 1;
        ++peerIdx;
    }

    // add 阶段：每加一个 peer 只等它自己的 MTE2_V 事件，不等所有 peer 拷完。peer N 的 Add (V 流水) 与 peer N+1 的 DataCopy (MTE2 流水)
    // 硬件并行，把整段 add 藏进 copy 尾部的时间里。各 peer 的 UB 区域互不重叠，故无需 V_MTE2 反向同步。
    mask = readyMask;
    peerIdx = 0;
    while (mask != 0) {
        if ((mask & 1u) && (peerIdx != rank)) {
            uint32_t peerBufferOffset = peerIdx * currentElements;
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(static_cast<AscendC::TEventID>(peerIdx));
            AscendC::Add(sumBuffer, sumBuffer, peerBuffer[peerBufferOffset], currentElements);
            AscendC::PipeBarrier<PIPE_V>();
        }

        mask >>= 1;
        ++peerIdx;
    }
}

template <typename T>
inline __aicore__ void ReduceBlockEpilogue(
    GM_ADDR outData,
    uint32_t elementOffset,
    uint32_t currentElements
    )
{
    AscendC::LocalTensor<T> sumBuffer;
    sumBuffer.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    sumBuffer.address_.bufferAddr = static_cast<uint64_t>(0UL);

    AscendC::GlobalTensor<T> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(outData));

    AscendC::DataCopyExtParams copyParams(1, currentElements * sizeof(T), 0, 0, 0);
    AscendC::DataCopyPadExtParams<T> padParams(false, 0, 0, 0);

    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(0));
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(0));

    AscendC::DataCopyPad(output[elementOffset], sumBuffer, copyParams);
    AscendC::PipeBarrier<PIPE_MTE3>();
}

template <typename T>
inline __aicore__ void allreduce_one(
    GM_ADDR inData,
    GM_ADDR outData,
    GM_ADDR stageShmem,
    GM_ADDR syncShmem,
    uint32_t len,
    uint32_t rowSize,
    uint32_t rank,
    uint32_t rankSize,
    uint32_t chunkId)
{
    uint32_t totalRows = len / rowSize;
    uint32_t chunkOffset = 0;
    uint32_t chunkLen = 0;
    GetOneShotChunkInfo(totalRows, rowSize, rankSize, chunkId, chunkOffset, chunkLen);

    // generation 跨轮自增，持久化在 sync_shmem 后半段的 per-chunk localEpoch 计数器里。
    // 每轮 generation = *localEpoch + 1；reduce 结束写回 *localEpoch = generation + dcci。
    // 这样 ready flag 残留的旧 generation 不会与新值相等，无需每轮清零。
    __gm__ int32_t *flags = reinterpret_cast<__gm__ int32_t *>(syncShmem);
    __gm__ int32_t *readyFlags = flags;
    __gm__ int32_t *localEpochs = flags + rankSize * ONE_SHOT_FLAG_STRIDE;
    __gm__ int32_t *localEpoch = localEpochs + chunkId * ONE_SHOT_FLAG_STRIDE;
    int32_t generation = *localEpoch + 1;

    uint32_t ubSize = GetOneShotUbSize();
    uint32_t blockElements = ubSize / sizeof(T) / 2;
    uint32_t blockCount = AscendC::DivCeil(chunkLen, blockElements);

    for (uint32_t blockId = 0; blockId < blockCount; ++blockId) {
        uint32_t blockOffset = blockId * blockElements;
        uint32_t currentElements = (blockOffset + blockElements < chunkLen) ? blockElements : chunkLen - blockOffset;
        uint32_t elementOffset = chunkOffset + blockOffset;

        // state - 0
        // TODO：这里还没有针对大 batch size 进行优化
        __gm__ int32_t *copyReady = readyFlags + rank * ONE_SHOT_FLAG_STRIDE; // 用 readyFlags[rank] 表示本 rank 的数据 ok

        if (chunkId == 0) {
            AscendC::GlobalTensor<T> src;
            AscendC::GlobalTensor<T> dst;
            src.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(inData));
            dst.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(stageShmem));
            CopyOneShotGMToGM(dst, src, len, len);
            shmem_quiet();
            AscendC::PipeBarrier<PIPE_ALL>();
            shmemx_signal_op(copyReady, generation, ACLSHMEM_SIGNAL_SET, rank);
        }
        if (chunkId != 0)
            shmem_signal_wait_until(copyReady, ACLSHMEM_CMP_EQ, generation);
        if (chunkId != rank) {
            __gm__ int32_t *chunkReady = readyFlags + rank * ONE_SHOT_FLAG_STRIDE;
            shmemx_signal_op(chunkReady, generation, ACLSHMEM_SIGNAL_SET, chunkId);
        }



        // state - 1
        ReduceBlockPrologue<T>(
            stageShmem,
            elementOffset,
            currentElements);

        uint32_t allMask = (1u << rankSize) - 1u; // 假设 ranksize 小于32
        uint32_t pendingMask = allMask & ~(1u << rank);    

        // state - 2
        while (pendingMask != 0) {
            uint32_t readyMask = 0;

            // 收集本轮所有 ready peer
            for (uint32_t peer = 0; peer < rankSize; peer++) {
                uint32_t peerMask = 1u << peer;
                if (peer == rank)
                    continue;
                if ((pendingMask & peerMask) == 0)
                    continue;

                __gm__ int32_t *checkReady = readyFlags + peer * ONE_SHOT_FLAG_STRIDE;
                __gm__ int32_t *peerReady = reinterpret_cast<__gm__ int32_t *>(shmem_ptr(checkReady, rank));
                bool ready = aclshmem_int32_test(peerReady, ACLSHMEM_CMP_EQ, generation);

                if (ready) {
                    readyMask |= peerMask;
                    break;
                }
            }
            if (readyMask != 0) {
                // 从 pending 集合删除
                ReduceBlockMainloop<T>(
                    stageShmem,
                    elementOffset,
                    currentElements,
                    rank,
                    readyMask);

                pendingMask &= ~readyMask;
                continue;
            }
        }

        // state - 3
        ReduceBlockEpilogue<T>(
            outData,
            elementOffset,
            currentElements);

        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // 持久化本轮 generation，供下一轮 +1。dcci 刷 shmem cacheline，保证本卡下次
    // 读到最新值（localEpoch 仅供本卡本 chunk 读写，无跨卡竞争）。
    *localEpoch = generation;
    dcci(localEpoch, SINGLE_CACHE_LINE, CACHELINE_OUT);
}

#endif // MEGAKERNEL_ALLREDUCE_H

#endif
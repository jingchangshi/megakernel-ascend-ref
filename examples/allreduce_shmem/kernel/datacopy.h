#include "kernel_operator.h"
template<typename T>
inline __aicore__ void CopyGMToGM(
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
    int tmpBufferSize = 32 * 1024 / sizeof(T);   // 32 KB
    AscendC::LocalTensor<T> tmpBuffer1;
    tmpBuffer1.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    tmpBuffer1.address_.bufferAddr = reinterpret_cast<uint64_t>(0UL);
    uint64_t tmpBufferOffset = 96 * 1024UL; // half of UB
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
        auto processOffset = processIndex * ubMoveNum;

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
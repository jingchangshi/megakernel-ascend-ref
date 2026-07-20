#include "kernel_operator.h"
#include "../op_host/cumsum_tiling.h"

using namespace AscendC;

namespace Cumsum {

// ============== 常量定义 ==============
constexpr uint32_t MAX_REPEAT = 0xfff;
constexpr uint32_t MAX_STRIDE = 0xffffffff;
constexpr uint32_t regBlock = 8;
constexpr uint32_t bufferNum = 1;
constexpr uint32_t queDepth = 1;


/**
 * @brief 插入同步事件
 */
__aicore__ inline void InsertSync(const HardEvent& event)
{
    event_t eventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
    switch (event) {
        case HardEvent::V_MTE3:
            SetFlag<HardEvent::V_MTE3>(eventID);
            WaitFlag<HardEvent::V_MTE3>(eventID);
            break;
        case HardEvent::V_MTE2:
            SetFlag<HardEvent::V_MTE2>(eventID);
            WaitFlag<HardEvent::V_MTE2>(eventID);
            break;
        case HardEvent::MTE3_MTE2:
            SetFlag<HardEvent::MTE3_MTE2>(eventID);
            WaitFlag<HardEvent::MTE3_MTE2>(eventID);
            break;
        case HardEvent::MTE2_V:
            SetFlag<HardEvent::MTE2_V>(eventID);
            WaitFlag<HardEvent::MTE2_V>(eventID);
            break;
        case HardEvent::MTE3_V:
            SetFlag<HardEvent::MTE3_V>(eventID);
            WaitFlag<HardEvent::MTE3_V>(eventID);
            break;
        default:
            break;
    }
}


template <typename T>
class KernelCumsumVec {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y,
        const __gm__ mk::operators::CumsumTilingData* tiling,
        uint16_t tId, uint16_t tCnt)
    {
        totalElements = tiling->totalElements;
        isReverse     = tiling->isReverse;
        isExclusive   = tiling->isExclusive;
        axis          = tiling->axis;
        dims          = tiling->dims;
        blockRows     = tiling->blockRows;
        blockIdx      = tId;

        xGm.SetGlobalBuffer((__gm__ T*)x, totalElements);
        yGm.SetGlobalBuffer((__gm__ T*)y, totalElements);

        // 分块参数
        rLpUnit = blockRows;
        rOffset = 1;
        raLpUnit = 1;
        laLpUnit = 1;
        laOffset = 1;

        // 计算分块大小
        static constexpr uint32_t regElem = GetVecLen() / sizeof(T);
        uint32_t elemPerBlock = regElem / regBlock;
        raLenBA = (raLpUnit + elemPerBlock - 1) / elemPerBlock * elemPerBlock;

        // 分配缓冲区
        uint32_t tensorSize = rLpUnit * raLenBA;
        pipe.InitBuffer(inQue, bufferNum, tensorSize * sizeof(T));
        pipe.InitBuffer(outQue, bufferNum, tensorSize * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        if (blockIdx != 0) {
            return;
        }

        LocalTensor<T> inLocal = inQue.AllocTensor<T>();
        LocalTensor<T> outLocal = outQue.AllocTensor<T>();

        uint32_t rLen = totalElements;
        uint32_t raSize = 1;

        CopyPara copyPara = {
            rLen,                           // blockCount
            raSize,                         // blockLen
            rOffset,                        // gmGap
            raLenBA,                        // ubGap
            (uint32_t)(GetVecLen() / sizeof(T) / regBlock)  // elemPerBlock
        };
        
        CumCopyIn(inLocal, xGm, copyPara);
        InsertSync(HardEvent::MTE2_V);

        VecCumsum(inLocal, outLocal, rLen, raSize);

        InsertSync(HardEvent::V_MTE2);
        InsertSync(HardEvent::V_MTE3);

        CumCopyOut(yGm, outLocal, copyPara);
        InsertSync(HardEvent::MTE3_V);

        inQue.FreeTensor(inLocal);
        outQue.FreeTensor(outLocal);
    }

private:
    struct CopyPara {
        uint32_t blockCount;
        uint32_t blockLen;
        uint32_t gmGap;
        uint32_t ubGap;
        uint32_t elemPerBlock;
    };

    __aicore__ inline void CumCopyIn(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                                      CopyPara& copyPara)
    {
        uint32_t lenBA = (copyPara.blockLen + copyPara.elemPerBlock - 1) / 
                         copyPara.elemPerBlock * copyPara.elemPerBlock;
        int64_t srcStride = (copyPara.gmGap - copyPara.blockLen) * sizeof(T);
        uint32_t dstStride = (copyPara.ubGap - lenBA) / copyPara.elemPerBlock;

        DataCopyExtParams copyParams{1, static_cast<uint32_t>(copyPara.blockLen * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

        if (copyPara.blockCount > MAX_REPEAT || srcStride > MAX_STRIDE || srcStride < 0) {
            for (uint32_t i = 0; i < copyPara.blockCount; i++) {
                DataCopyPad(dst[i * copyPara.ubGap], src[i * copyPara.gmGap], 
                           copyParams, padParams);
            }
            return;
        }
        copyParams.blockCount = (uint16_t)copyPara.blockCount;
        copyParams.srcStride = (uint32_t)srcStride;
        copyParams.dstStride = dstStride;
        DataCopyPad(dst, src, copyParams, padParams);
    }

    __aicore__ inline void CumCopyOut(const GlobalTensor<T>& dst, const LocalTensor<T>& src,
                                       CopyPara& copyPara)
    {
        uint32_t lenBA = (copyPara.blockLen + copyPara.elemPerBlock - 1) / 
                         copyPara.elemPerBlock * copyPara.elemPerBlock;
        uint32_t srcStride = (copyPara.ubGap - lenBA) / copyPara.elemPerBlock;
        int64_t dstStride = (copyPara.gmGap - copyPara.blockLen) * sizeof(T);

        DataCopyExtParams copyParams{1, static_cast<uint32_t>(copyPara.blockLen * sizeof(T)), 0, 0, 0};

        if (copyPara.blockCount > MAX_REPEAT || dstStride > MAX_STRIDE || dstStride < 0) {
            for (uint32_t i = 0; i < copyPara.blockCount; i++) {
                DataCopyPad(dst[i * copyPara.gmGap], src[i * copyPara.ubGap], copyParams);
            }
            return;
        }
        copyParams.blockCount = (uint16_t)copyPara.blockCount;
        copyParams.srcStride = srcStride;
        copyParams.dstStride = (uint32_t)dstStride;
        DataCopyPad(dst, src, copyParams);
    }


    __aicore__ inline void VecCumsum(const LocalTensor<T>& inLocal, 
                                      const LocalTensor<T>& outLocal,
                                      uint32_t rLen, uint32_t raSize)
    {
        static constexpr uint32_t regElem = GetVecLen() / sizeof(T);
        
        uint16_t aLpCnt = 1;
        uint32_t actualRASize = raSize;

        __local_mem__ T* srcPtr = (__local_mem__ T*)inLocal.GetPhyAddr();
        __local_mem__ T* dstPtr = (__local_mem__ T*)outLocal.GetPhyAddr();

        __VEC_SCOPE__ {
            MicroAPI::RegTensor<T> xSrc;
            MicroAPI::RegTensor<T> yDst;
            MicroAPI::MaskReg mask = MicroAPI::UpdateMask<T>(actualRASize);

            MicroAPI::Duplicate(yDst, (T)0);

            if (!isReverse) {
                if (isExclusive) {
                    MicroAPI::DataCopy(xSrc, srcPtr + 0 * raLenBA);
                    MicroAPI::DataCopy(dstPtr + 0 * raLenBA, yDst, mask);
                    
                    for (uint32_t rIdx = 1; rIdx < rLen; rIdx++) {
                        MicroAPI::DataCopy(xSrc, srcPtr + rIdx * raLenBA);
                        MicroAPI::Add(yDst, yDst, xSrc, mask);
                        MicroAPI::DataCopy(dstPtr + rIdx * raLenBA, yDst, mask);
                    }
                } else {
                    for (uint32_t rIdx = 0; rIdx < rLen; rIdx++) {
                        MicroAPI::DataCopy(xSrc, srcPtr + rIdx * raLenBA);
                        MicroAPI::Add(yDst, yDst, xSrc, mask);
                        MicroAPI::DataCopy(dstPtr + rIdx * raLenBA, yDst, mask);
                    }
                }
            } else {
                if (isExclusive) {
                    MicroAPI::DataCopy(xSrc, srcPtr + (rLen - 1) * raLenBA);
                    MicroAPI::DataCopy(dstPtr + (rLen - 1) * raLenBA, yDst, mask);
                    
                    for (int32_t rIdx = (int32_t)rLen - 2; rIdx >= 0; rIdx--) {
                        MicroAPI::DataCopy(xSrc, srcPtr + rIdx * raLenBA);
                        MicroAPI::Add(yDst, yDst, xSrc, mask);
                        MicroAPI::DataCopy(dstPtr + rIdx * raLenBA, yDst, mask);
                    }
                } else {
                    for (int32_t rIdx = (int32_t)rLen - 1; rIdx >= 0; rIdx--) {
                        MicroAPI::DataCopy(xSrc, srcPtr + rIdx * raLenBA);
                        MicroAPI::Add(yDst, yDst, xSrc, mask);
                        MicroAPI::DataCopy(dstPtr + rIdx * raLenBA, yDst, mask);
                    }
                }
            }
        }
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, queDepth> inQue;
    TQue<QuePosition::VECOUT, queDepth> outQue;
    GlobalTensor<T> xGm, yGm;

    uint32_t totalElements;
    uint32_t isReverse;
    uint32_t isExclusive;
    uint32_t axis;
    uint32_t dims;
    uint32_t blockRows;
    uint16_t blockIdx;

    uint32_t rLpUnit;
    uint32_t rOffset;
    uint32_t raLpUnit;
    uint32_t laLpUnit;
    uint32_t laOffset;
    uint32_t raLenBA;
};

} 
template class Cumsum::KernelCumsumVec<int64_t>;
template class Cumsum::KernelCumsumVec<int32_t>;

// ============== 外部接口 ==============

extern "C" __attribute__((noinline)) __aicore__ void cumsum_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args,
    uint16_t tId, uint16_t tCnt)
{
    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR x = (GM_ADDR)(args_ptr[0]);
    GM_ADDR y = (GM_ADDR)(args_ptr[2]);

    const __gm__ mk::operators::CumsumTilingData* tiling = 
        (const __gm__ mk::operators::CumsumTilingData*)args;

    if (tiling->dtypeSize == 8) {
        Cumsum::KernelCumsumVec<int64_t> op;
        op.Init(x, y, tiling, tId, tCnt);
        op.Process();
    } else {
        Cumsum::KernelCumsumVec<int32_t> op;
        op.Init(x, y, tiling, tId, tCnt);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void cumsum()
{
    cumsum_impl(nullptr, nullptr, 0, 0);
}
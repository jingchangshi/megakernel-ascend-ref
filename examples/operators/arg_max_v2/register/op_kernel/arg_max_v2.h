/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#ifndef ARG_MAX_V2_H
#define ARG_MAX_V2_H

#include "kernel_operator.h"
#include "../op_host/arg_max_v2_tiling.h"

using namespace AscendC;

// ===== ArgMaxWithValueBase =====
template <typename T1, typename T2, typename T3, bool isMin>
class ArgMaxWithValueBase {
public:
    __aicore__ inline ArgMaxWithValueBase() {}

protected:
    static constexpr uint16_t VREG_SIZE = 64;

    __aicore__ inline uint16_t GetVLSize() {
        if constexpr (IsSameType<T1, bfloat16_t>::value) {
            return VREG_SIZE / sizeof(float);
        } else if constexpr (IsSameType<T1, half>::value) {
            return VREG_SIZE / sizeof(half);
        } else {
            return VREG_SIZE / sizeof(T1);
        }
    }

    template <typename T4, typename T5, bool needAlign = false>
    __aicore__ inline void ArgMaxV1(
        __local_mem__ void* valueDst, __local_mem__ void* indexDst,
        __local_mem__ void* src, uint16_t dimA, uint16_t dimR, uint32_t startR);

    template <typename T4>
    __aicore__ inline void UpdateResult(
        __local_mem__ void* srcIndice, __local_mem__ void* srcValue,
        __local_mem__ void* dstIndice, __local_mem__ void* dstValue, uint64_t num);

    __aicore__ inline void CastToBF16(LocalTensor<T1>& dst, LocalTensor<float>& src, uint64_t num) {
        Cast(dst, src, RoundMode::CAST_ROUND, num);
        event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
    }

    __aicore__ inline void CopyOutIndice(
        GlobalTensor<T3>& indiceGm, LocalTensor<T2>& outIndice,
        uint64_t offset, uint64_t copyNum, LocalTensor<T3>& castUb) {
        DataCopyExtParams p{1, 0, 0, 0, 0};
        p.blockCount = 1;
        p.blockLen = copyNum * sizeof(T3);
        p.srcStride = 0;
        p.dstStride = 0;
        if constexpr (!IsSameType<T2, T3>::value) {
            Cast(castUb, outIndice, RoundMode::CAST_NONE, copyNum);
            DataCopyPad(indiceGm[offset], castUb, p);
        } else {
            DataCopyPad(indiceGm[offset], outIndice, p);
        }
    }

    __aicore__ inline void CopyOutValues(
        GlobalTensor<T1>& valuesGm, LocalTensor<T1>& outValues,
        uint64_t offset, uint64_t copyNum) {
        DataCopyExtParams p{1, 0, 0, 0, 0};
        p.blockCount = 1;
        p.blockLen = copyNum * sizeof(T1);
        p.srcStride = 0;
        p.dstStride = 0;
        DataCopyPad(valuesGm[offset], outValues, p);
    }
};

// ===== ArgMaxV1 =====
template <typename T1, typename T2, typename T3, bool isMin>
template <typename T4, typename T5, bool needAlign>
__aicore__ inline void ArgMaxWithValueBase<T1, T2, T3, isMin>::ArgMaxV1(
    __local_mem__ void* valueDst, __local_mem__ void* indexDst,
    __local_mem__ void* src, uint16_t dimA, uint16_t dimR, uint32_t startR)
{
    uint16_t VL = GetVLSize();
    uint16_t mainLoop = dimR / VL;
    uint16_t tailSize = dimR - mainLoop * VL;
    uint16_t loopTime = mainLoop > 1 ? (mainLoop - 1) : 0;
    uint16_t tailLoop = (tailSize > 0 && mainLoop > 0) ? 1 : 0;
    uint32_t sreg0 = tailSize;
    uint32_t sreg1 = 1;
    uint32_t sreg2 = 2;
    uint32_t sreg3 = (dimR >= VL) ? VL : dimR;
    uint32_t sregAdd = 1;
    uint32_t offset1 = sreg3;
    uint32_t offsetTail = tailSize;

    __VEC_SCOPE__ {
        AscendC::Reg::MaskReg helpV0Mask, helpV1Mask, b8Mask, fullMask, tailMask, cmpMask, oneMask, twoMask;
        AscendC::Reg::RegTensor<T4> value0, value1, valueResult;
        AscendC::Reg::RegTensor<uint32_t> indexResult32;
        AscendC::Reg::UnalignReg uValue, uIndex, uSrc;
        b8Mask = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg addMask = AscendC::Reg::UpdateMask<uint32_t>(sregAdd);
        AscendC::Reg::RegTensor<T5> level0, level1, indexResult, helpIndex;
        fullMask = AscendC::Reg::UpdateMask<T5>(sreg3);
        oneMask = AscendC::Reg::UpdateMask<T5>(sreg1);
        twoMask = AscendC::Reg::UpdateMask<T5>(sreg2);
        tailMask = AscendC::Reg::UpdateMask<T5>(sreg0);
        Duplicate(helpIndex, 1, fullMask);
        Duplicate<T5, AscendC::Reg::MaskMergeMode::MERGING, T5>(helpIndex, VL, oneMask);

        AscendC::Reg::DataCopyUnAlignPre(uSrc, (__local_mem__ T4*&)src);
        for (uint16_t a = 0; a < dimA; a++) {
            AscendC::Reg::DataCopyUnAlign<T4, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                value0, uSrc, (__local_mem__ T4*&)src, offset1);
            Duplicate(level0, 0, fullMask);
            for (uint16_t r = 0; r < loopTime; r++) {
                AscendC::Reg::DataCopyUnAlign<T4, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    value1, uSrc, (__local_mem__ T4*&)src, VL);
                Duplicate(level1, r + 1, fullMask);
                if constexpr (isMin) {
                    AscendC::Reg::Compare<T4, CMPMODE::LE>(cmpMask, value0, value1, fullMask);
                } else {
                    AscendC::Reg::Compare<T4, CMPMODE::GE>(cmpMask, value0, value1, fullMask);
                }
                AscendC::Reg::Compare<T4, CMPMODE::NE>(helpV0Mask, value0, value0, fullMask);
                AscendC::Reg::MaskOr(cmpMask, cmpMask, helpV0Mask, b8Mask);
                Select(value0, value0, value1, cmpMask);
                Select(level0, level0, level1, cmpMask);
            }
            for (uint16_t r = 0; r < tailLoop; r++) {
                AscendC::Reg::DataCopyUnAlign<T4, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    value1, uSrc, (__local_mem__ T4*&)src, offsetTail);
                Duplicate(level1, mainLoop, fullMask);
                if constexpr (isMin) {
                    AscendC::Reg::Compare<T4, CMPMODE::LT>(cmpMask, value1, value0, tailMask);
                } else {
                    AscendC::Reg::Compare<T4, CMPMODE::GT>(cmpMask, value1, value0, tailMask);
                }
                AscendC::Reg::Compare<T4, CMPMODE::NE>(helpV0Mask, value0, value0, fullMask);
                AscendC::Reg::Compare<T4, CMPMODE::NE>(helpV1Mask, value1, value1, tailMask);
                AscendC::Reg::MaskNot(helpV0Mask, helpV0Mask, b8Mask);
                AscendC::Reg::MaskAnd(helpV0Mask, helpV0Mask, helpV1Mask, b8Mask);
                AscendC::Reg::MaskOr(cmpMask, cmpMask, helpV0Mask, b8Mask);
                Select(value0, value1, value0, cmpMask);
                Select(level0, level1, level0, cmpMask);
            }
            if constexpr (isMin) {
                ReduceMin(valueResult, value0, fullMask);
            } else {
                ReduceMax(valueResult, value0, fullMask);
            }
            AscendC::Reg::DataCopyUnAlign<T4, Reg::PostLiteral::POST_MODE_UPDATE>(
                (__local_mem__ T4*&)valueDst, valueResult, uValue, 1);
            Duplicate<T4, AscendC::Reg::HighLowPart::LOWEST, AscendC::Reg::MaskMergeMode::ZEROING>(
                valueResult, valueResult, fullMask);
            AscendC::Reg::Compare<T4, CMPMODE::EQ>(cmpMask, valueResult, value0, fullMask);
            AscendC::Reg::Compare<T4, CMPMODE::NE>(helpV1Mask, value0, value0, fullMask);
            AscendC::Reg::MaskOr(cmpMask, cmpMask, helpV1Mask, b8Mask);
            ReduceMin(indexResult, level0, cmpMask);
            Mul(indexResult, helpIndex, indexResult, twoMask);
            ReduceSum(indexResult32, indexResult, twoMask);
            Adds(indexResult32, indexResult32, startR, addMask);
            AscendC::Reg::DataCopyUnAlign<T2, Reg::PostLiteral::POST_MODE_UPDATE>(
                (__local_mem__ T2*&)indexDst, (AscendC::Reg::RegTensor<int32_t>&)indexResult32, uIndex, 1);
        }
        AscendC::Reg::DataCopyUnAlignPost((__local_mem__ T4*&)valueDst, uValue, 0);
        AscendC::Reg::DataCopyUnAlignPost((__local_mem__ T2*&)indexDst, uIndex, 0);
    }
}

// ===== UpdateResult =====
template <typename T1, typename T2, typename T3, bool isMin>
template <typename T4>
__aicore__ inline void ArgMaxWithValueBase<T1, T2, T3, isMin>::UpdateResult(
    __local_mem__ void* srcIndice, __local_mem__ void* srcValue,
    __local_mem__ void* dstIndice, __local_mem__ void* dstValue, uint64_t num)
{
    auto srcIPtr = (__local_mem__ T2*)srcIndice;
    auto srcVPtr = (__local_mem__ T4*)srcValue;
    auto dstIPtr = (__local_mem__ T2*)dstIndice;
    auto dstVPtr = (__local_mem__ T4*)dstValue;
    uint32_t vl = GetVLSize();
    uint16_t repeat = (num + vl - 1) / vl;
    uint32_t sreg = static_cast<uint32_t>(num);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<T4> value0, value1;
        AscendC::Reg::RegTensor<T2> level0, level1;
        AscendC::Reg::MaskReg preg, cmpMask, helpV0Mask, b8Mask;
        b8Mask = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::ALL>();
        for (uint16_t i = 0; i < repeat; i++) {
            preg = AscendC::Reg::UpdateMask<T4>(sreg);
            AscendC::Reg::AddrReg vOff = AscendC::Reg::CreateAddrReg<T4>(i, vl);
            AscendC::Reg::AddrReg iOff = AscendC::Reg::CreateAddrReg<uint32_t>(i, vl);
            DataCopy(value0, dstVPtr, vOff);
            DataCopy(value1, srcVPtr, vOff);
            if constexpr (isMin) {
                AscendC::Reg::Compare<T4, CMPMODE::LE>(cmpMask, value0, value1, preg);
            } else {
                AscendC::Reg::Compare<T4, CMPMODE::GE>(cmpMask, value0, value1, preg);
            }
            AscendC::Reg::Compare<T4, CMPMODE::NE>(helpV0Mask, value0, value0, preg);
            AscendC::Reg::MaskOr(cmpMask, cmpMask, helpV0Mask, b8Mask);
            Select(value0, value0, value1, cmpMask);
            DataCopy(dstVPtr, value0, vOff, preg);
            DataCopy(level0, dstIPtr, iOff);
            DataCopy(level1, srcIPtr, iOff);
            Select(level0, level0, level1, cmpMask);
            DataCopy(dstIPtr, level0, iOff, preg);
        }
    }
}

// ===== ArgMaxWithValueGroupReduce =====
template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
class ArgMaxWithValueGroupReduce : public ArgMaxWithValueBase<T1, T2, T3, isMin> {
public:
    __aicore__ inline ArgMaxWithValueGroupReduce() {}
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR indice, GM_ADDR values, GM_ADDR workspace,
        const ArgMaxV2OpArgs* tilingData, TPipe* pipe, uint16_t tId);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessTemplate();
    __aicore__ inline void ProcessMultiCoreResult();
    __aicore__ inline void CopyInX(uint16_t copyNum);
    __aicore__ inline void Compute(uint64_t dimR, LocalTensor<T2>& indiceUb,
                                   LocalTensor<T1>& valuesUb, uint64_t offset);
    __aicore__ inline void CopyOutWorkSpace(uint64_t offset, uint64_t copyNum);
    __aicore__ inline void CopyInMultiCoreResult();
    __aicore__ inline void ComputeResult();
    __aicore__ inline void CopyOut(uint64_t offset, uint64_t copyNum);

    static constexpr uint32_t BUFFER_NUM = 2;
    static constexpr uint16_t ELEM_PER_BLOCK = 8;

    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECIN, 1> inQueueIndice_;
    TQue<QuePosition::VECOUT, 1> outQueueIndice_;
    TQue<QuePosition::VECOUT, 1> outQueueValues_;
    TBuf<QuePosition::VECCALC> xBuf32;
    TBuf<QuePosition::VECCALC> outBuf32;
    TBuf<QuePosition::VECCALC> castIndice;

    GlobalTensor<T1> xGm_;
    GlobalTensor<T3> indiceGm_;
    GlobalTensor<T1> valuesGm_;
    GlobalTensor<T1> valueWorkspace_;
    GlobalTensor<float> valueWorkspace32_;
    GlobalTensor<T2> indiceWorkspace_;

    uint16_t tId_;
    uint64_t blockOffset_;
    uint64_t loopOffset_;
    uint64_t blkProcessNum_;
    uint64_t loopR_;
    uint64_t tailR_;
    uint64_t outASize_;
    uint64_t outAAlign_;

    const ArgMaxV2OpArgs* tiling_;
    DataCopyPadExtParams<T1> padParams_{false, 0, 0, 0};
    DataCopyExtParams copyInParams_{1, 0, 0, 0, 0};
};

// ===== Init =====
template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
__aicore__ inline void ArgMaxWithValueGroupReduce<T1, T2, T3, withValue, isMin>::Init(
    GM_ADDR x, GM_ADDR indice, GM_ADDR values, GM_ADDR workspace,
    const ArgMaxV2OpArgs* tilingData, TPipe* pipe, uint16_t tId)
{
    tId_ = tId;
    tiling_ = tilingData;
    xGm_.SetGlobalBuffer((__gm__ T1*)x);
    indiceGm_.SetGlobalBuffer((__gm__ T3*)indice);
    valuesGm_.SetGlobalBuffer((__gm__ T1*)values);
    valueWorkspace_.SetGlobalBuffer((__gm__ T1*)workspace, tiling_->workSpaceSize);
    valueWorkspace32_.SetGlobalBuffer((__gm__ float*)workspace, tiling_->workSpaceSize);
    indiceWorkspace_.SetGlobalBuffer((__gm__ T2*)workspace, tiling_->workSpaceSize);

    blkProcessNum_ = tiling_->blkFactor;
    blockOffset_ = tId * tiling_->blkFactor;
    if (tId < tiling_->blkTailFactor) {
        blkProcessNum_ += 1;
        blockOffset_ += tId;
    } else {
        blockOffset_ += tiling_->blkTailFactor;
    }

    outASize_ = tiling_->aSize * tiling_->nextASize;
    outAAlign_ = (outASize_ + ELEM_PER_BLOCK - 1) / ELEM_PER_BLOCK * ELEM_PER_BLOCK;

    uint64_t raSize = (tiling_->cutRSize * tiling_->nextASize + ELEM_PER_BLOCK - 1) / ELEM_PER_BLOCK * ELEM_PER_BLOCK;
    uint64_t arAlign = tiling_->aSize * raSize;

    if (tiling_->isRaSplit) {
        uint64_t xBufSize = tiling_->realCoreNum * tiling_->gatherBlockSize;
        raSize = raSize >= xBufSize ? raSize : xBufSize;
        pipe->InitBuffer(inQueueX_, BUFFER_NUM, raSize * sizeof(T1));
        pipe->InitBuffer(inQueueIndice_, 1, xBufSize * sizeof(T2));
        if constexpr (IsSameType<T1, bfloat16_t>::value) {
            pipe->InitBuffer(xBuf32, raSize * sizeof(float));
            pipe->InitBuffer(outBuf32, tiling_->nextASize * BUFFER_NUM * sizeof(float));
        }
        pipe->InitBuffer(outQueueValues_, 1, tiling_->nextASize * BUFFER_NUM * sizeof(T1));
        pipe->InitBuffer(outQueueIndice_, 1, tiling_->nextASize * BUFFER_NUM * sizeof(T2));
    } else {
        uint64_t xBufSize = tiling_->realCoreNum * outAAlign_;
        arAlign = arAlign >= xBufSize ? arAlign : xBufSize;
        pipe->InitBuffer(inQueueX_, BUFFER_NUM, arAlign * sizeof(T1) + this->GetVLSize());
        pipe->InitBuffer(inQueueIndice_, 1, xBufSize * sizeof(T2));
        if constexpr (IsSameType<T1, bfloat16_t>::value) {
            pipe->InitBuffer(xBuf32, arAlign * sizeof(float));
            pipe->InitBuffer(outBuf32, outAAlign_ * BUFFER_NUM * sizeof(float));
        }
        pipe->InitBuffer(outQueueValues_, 1, outAAlign_ * BUFFER_NUM * sizeof(T1));
        pipe->InitBuffer(outQueueIndice_, 1, outAAlign_ * BUFFER_NUM * sizeof(T2));
    }
    pipe_barrier(PIPE_ALL);
}

// ===== Process =====
template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
__aicore__ inline void ArgMaxWithValueGroupReduce<T1, T2, T3, withValue, isMin>::Process()
{
    if (tId_ >= tiling_->realCoreNum) return;
    if (tiling_->isRaSplit) return;
    ProcessTemplate();
}

// ===== ProcessTemplate =====
template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
__aicore__ inline void ArgMaxWithValueGroupReduce<T1, T2, T3, withValue, isMin>::ProcessTemplate()
{
    loopR_ = blkProcessNum_ / tiling_->cutRSize;
    tailR_ = blkProcessNum_ % tiling_->cutRSize;

    LocalTensor<T2> indiceUb = outQueueIndice_.AllocTensor<T2>();
    LocalTensor<T1> valuesUb = outQueueValues_.AllocTensor<T1>();

    if (loopR_ > 0) {
        CopyInX(tiling_->cutRSize);
        Compute(tiling_->cutRSize, indiceUb, valuesUb, 0);
    }

    for (uint64_t idx = 1; idx < loopR_; idx++) {
        loopOffset_ = idx * tiling_->cutRSize;
        CopyInX(tiling_->cutRSize);
        Compute(tiling_->cutRSize, indiceUb, valuesUb, outAAlign_);
        if constexpr (IsSameType<T1, bfloat16_t>::value) {
            LocalTensor<float> o32 = outBuf32.Get<float>();
            this->template UpdateResult<float>(
                (__local_mem__ T2*)indiceUb[outAAlign_].GetPhyAddr(),
                (__local_mem__ float*)o32[outAAlign_].GetPhyAddr(),
                (__local_mem__ T2*)indiceUb.GetPhyAddr(),
                (__local_mem__ float*)o32.GetPhyAddr(), outASize_);
        } else {
            this->template UpdateResult<T1>(
                (__local_mem__ T2*)indiceUb[outAAlign_].GetPhyAddr(),
                (__local_mem__ T1*)valuesUb[outAAlign_].GetPhyAddr(),
                (__local_mem__ T2*)indiceUb.GetPhyAddr(),
                (__local_mem__ T1*)valuesUb.GetPhyAddr(), outASize_);
        }
    }

    if (tailR_ > 0) {
        loopOffset_ = loopR_ * tiling_->cutRSize;
        CopyInX(tailR_);
        if (loopR_ > 0) {
            Compute(tailR_, indiceUb, valuesUb, outAAlign_);
            if constexpr (IsSameType<T1, bfloat16_t>::value) {
                LocalTensor<float> o32 = outBuf32.Get<float>();
                this->template UpdateResult<float>(
                    (__local_mem__ T2*)indiceUb[outAAlign_].GetPhyAddr(),
                    (__local_mem__ float*)o32[outAAlign_].GetPhyAddr(),
                    (__local_mem__ T2*)indiceUb.GetPhyAddr(),
                    (__local_mem__ float*)o32.GetPhyAddr(), outASize_);
            } else {
                this->template UpdateResult<T1>(
                    (__local_mem__ T2*)indiceUb[outAAlign_].GetPhyAddr(),
                    (__local_mem__ T1*)valuesUb[outAAlign_].GetPhyAddr(),
                    (__local_mem__ T2*)indiceUb.GetPhyAddr(),
                    (__local_mem__ T1*)valuesUb.GetPhyAddr(), outASize_);
            }
        } else {
            Compute(tailR_, indiceUb, valuesUb, 0);
        }
    }

    outQueueIndice_.EnQue(indiceUb);
    outQueueValues_.EnQue(valuesUb);
    CopyOutWorkSpace(tId_ * outAAlign_, outASize_);
    sync_all();
    ProcessMultiCoreResult();
}

// ===== CopyInX =====
template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
__aicore__ inline void ArgMaxWithValueGroupReduce<T1, T2, T3, withValue, isMin>::CopyInX(uint16_t copyNum)
{
    LocalTensor<T1> xUb = inQueueX_.AllocTensor<T1>();
    copyInParams_.blockCount = tiling_->aSize;
    copyInParams_.blockLen = copyNum * tiling_->nextASize * sizeof(T1);
    copyInParams_.srcStride = (tiling_->rSize - copyNum) * tiling_->nextASize * sizeof(T1);
    copyInParams_.dstStride = 0;
    DataCopyPad(xUb, xGm_[(blockOffset_ + loopOffset_) * tiling_->nextASize], copyInParams_, padParams_);
    inQueueX_.EnQue(xUb);
}

// ===== Compute =====
template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
__aicore__ inline void ArgMaxWithValueGroupReduce<T1, T2, T3, withValue, isMin>::Compute(
    uint64_t dimR, LocalTensor<T2>& indiceUb, LocalTensor<T1>& valuesUb, uint64_t offset)
{
    LocalTensor<T1> srcUb = inQueueX_.DeQue<T1>();
    if constexpr (IsSameType<T1, bfloat16_t>::value) {
        LocalTensor<float> x32 = xBuf32.Get<float>();
        LocalTensor<float> o32 = outBuf32.Get<float>();
        uint64_t alignR = (dimR + ELEM_PER_BLOCK - 1) / ELEM_PER_BLOCK * ELEM_PER_BLOCK;
        Cast(x32, srcUb, RoundMode::CAST_NONE, tiling_->aSize * alignR);
        this->template ArgMaxV1<float, uint32_t, true>(
            (__local_mem__ float*)o32[offset].GetPhyAddr(),
            (__local_mem__ T2*)indiceUb[offset].GetPhyAddr(),
            (__local_mem__ float*)x32.GetPhyAddr(),
            outASize_, dimR, blockOffset_ + loopOffset_);
    } else if constexpr (IsSameType<T1, half>::value) {
        this->template ArgMaxV1<T1, uint16_t, true>(
            (__local_mem__ T1*)valuesUb[offset].GetPhyAddr(),
            (__local_mem__ T2*)indiceUb[offset].GetPhyAddr(),
            (__local_mem__ T1*)srcUb.GetPhyAddr(),
            outASize_, dimR, blockOffset_ + loopOffset_);
    } else {
        this->template ArgMaxV1<T1, uint32_t, true>(
            (__local_mem__ T1*)valuesUb[offset].GetPhyAddr(),
            (__local_mem__ T2*)indiceUb[offset].GetPhyAddr(),
            (__local_mem__ T1*)srcUb.GetPhyAddr(),
            outASize_, dimR, blockOffset_ + loopOffset_);
    }
    inQueueX_.FreeTensor(srcUb);
}

// ===== CopyOutWorkSpace =====
template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
__aicore__ inline void ArgMaxWithValueGroupReduce<T1, T2, T3, withValue, isMin>::CopyOutWorkSpace(
    uint64_t offset, uint64_t copyNum)
{
    LocalTensor<T1> outV = outQueueValues_.DeQue<T1>();
    LocalTensor<T2> outI = outQueueIndice_.DeQue<T2>();
    DataCopyExtParams p{1, 0, 0, 0, 0};
    p.blockCount = 1;
    p.srcStride = 0;
    p.dstStride = 0;
    if constexpr (IsSameType<T1, bfloat16_t>::value) {
        p.blockLen = copyNum * sizeof(float);
        DataCopyPad(valueWorkspace32_[offset], outBuf32.Get<float>(), p);
    } else {
        p.blockLen = copyNum * sizeof(T1);
        DataCopyPad(valueWorkspace_[offset], outV, p);
    }
    p.blockLen = copyNum * sizeof(T2);
    DataCopyPad(indiceWorkspace_[tiling_->realCoreNum * outAAlign_ + offset], outI, p);
    outQueueValues_.FreeTensor(outV);
    outQueueIndice_.FreeTensor(outI);
}

// ===== ProcessMultiCoreResult =====
template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
__aicore__ inline void ArgMaxWithValueGroupReduce<T1, T2, T3, withValue, isMin>::ProcessMultiCoreResult()
{
    if (tId_ != 0) return;
    CopyInMultiCoreResult();
    ComputeResult();
    CopyOut(0, outASize_);
}

// ===== CopyInMultiCoreResult =====
template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
__aicore__ inline void ArgMaxWithValueGroupReduce<T1, T2, T3, withValue, isMin>::CopyInMultiCoreResult()
{
    LocalTensor<T1> xUb = inQueueX_.AllocTensor<T1>();
    copyInParams_.blockCount = 1;
    copyInParams_.blockLen = tiling_->realCoreNum * outAAlign_ * sizeof(T1);
    copyInParams_.srcStride = 0;
    copyInParams_.dstStride = 0;
    if constexpr (IsSameType<T1, bfloat16_t>::value) {
        DataCopyPadExtParams<float> pad32{false, 0, 0, 0};
        copyInParams_.blockLen = tiling_->realCoreNum * outAAlign_ * sizeof(float);
        LocalTensor<float> x32 = xBuf32.Get<float>();
        DataCopyPad(x32, valueWorkspace32_, copyInParams_, pad32);
        event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(ev);
        WaitFlag<HardEvent::MTE2_V>(ev);
    } else {
        DataCopyPad(xUb, valueWorkspace_, copyInParams_, padParams_);
    }
    inQueueX_.EnQue(xUb);

    LocalTensor<T2> iUb = inQueueIndice_.AllocTensor<T2>();
    DataCopyPadExtParams<T2> padI{false, 0, 0, 0};
    copyInParams_.blockLen = tiling_->realCoreNum * outAAlign_ * sizeof(T2);
    DataCopyPad(iUb, indiceWorkspace_[tiling_->realCoreNum * outAAlign_], copyInParams_, padI);
    inQueueIndice_.EnQue(iUb);
}

// ===== ComputeResult =====
template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
__aicore__ inline void ArgMaxWithValueGroupReduce<T1, T2, T3, withValue, isMin>::ComputeResult()
{
    using ValType = typename std::conditional<IsSameType<T1, bfloat16_t>::value, float, T1>::type;

    LocalTensor<ValType> srcValueUb;
    if constexpr (IsSameType<T1, bfloat16_t>::value) {
        srcValueUb = xBuf32.Get<ValType>();
    } else {
        srcValueUb = inQueueX_.DeQue<ValType>();
    }
    LocalTensor<T2> srcIndiceUb = inQueueIndice_.DeQue<T2>();

    LocalTensor<T2> indiceUb = outQueueIndice_.AllocTensor<T2>();
    LocalTensor<ValType> valuesUb = outQueueValues_.AllocTensor<ValType>();

    auto srcIPtr = (__local_mem__ T2*)srcIndiceUb.GetPhyAddr();
    auto srcVPtr = (__local_mem__ ValType*)srcValueUb.GetPhyAddr();
    auto dstIPtr = (__local_mem__ T2*)indiceUb.GetPhyAddr();
    auto dstVPtr = (__local_mem__ ValType*)valuesUb.GetPhyAddr();

    uint16_t vl = this->GetVLSize();
    uint16_t loopA = (outASize_ + vl - 1) / vl;
    uint32_t processA = outASize_;
    uint32_t dimA = outAAlign_;
    uint16_t loopR = tiling_->realCoreNum > 1 ? (tiling_->realCoreNum - 1) : 0;

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<ValType> vregValue0, vregValue1;
        AscendC::Reg::RegTensor<T2> vregIndices0, vregIndices1;
        AscendC::Reg::MaskReg mask, cmpMask, nanMask, b8Mask;
        b8Mask = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::ALL>();

        for (uint16_t i = 0; i < loopA; i++) {
            auto tmpVPtr = srcVPtr + dimA;
            auto tmpIPtr = srcIPtr + dimA;
            mask = AscendC::Reg::UpdateMask<ValType>(processA);
            AscendC::Reg::AddrReg vOff = AscendC::Reg::CreateAddrReg<ValType>(i, vl);
            AscendC::Reg::AddrReg iOff = AscendC::Reg::CreateAddrReg<uint32_t>(i, vl);
            DataCopy(vregValue0, srcVPtr, vOff);
            DataCopy(vregIndices0, srcIPtr, iOff);

            for (uint16_t j = 0; j < loopR; j++) {
                AscendC::Reg::AddrReg vAreg = AscendC::Reg::CreateAddrReg<ValType>(i, vl, j, dimA);
                AscendC::Reg::AddrReg iAreg = AscendC::Reg::CreateAddrReg<uint32_t>(i, vl, j, dimA);
                DataCopy(vregValue1, tmpVPtr, vAreg);
                DataCopy(vregIndices1, tmpIPtr, iAreg);

                if constexpr (isMin) {
                    AscendC::Reg::Compare<ValType, CMPMODE::LE>(cmpMask, vregValue0, vregValue1, mask);
                } else {
                    AscendC::Reg::Compare<ValType, CMPMODE::GE>(cmpMask, vregValue0, vregValue1, mask);
                }
                AscendC::Reg::Compare<ValType, CMPMODE::NE>(nanMask, vregValue0, vregValue0, mask);
                AscendC::Reg::MaskOr(cmpMask, cmpMask, nanMask, b8Mask);
                Select(vregValue0, vregValue0, vregValue1, cmpMask);
                Select(vregIndices0, vregIndices0, vregIndices1, cmpMask);
            }
            DataCopy(dstVPtr, vregValue0, vOff, mask);
            DataCopy(dstIPtr, vregIndices0, iOff, mask);
        }
    }

    outQueueIndice_.EnQue(indiceUb);
    outQueueValues_.EnQue(valuesUb);
    if constexpr (!IsSameType<T1, bfloat16_t>::value) {
        inQueueX_.FreeTensor(srcValueUb);
    }
    inQueueIndice_.FreeTensor(srcIndiceUb);
}

// ===== CopyOut =====
template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
__aicore__ inline void ArgMaxWithValueGroupReduce<T1, T2, T3, withValue, isMin>::CopyOut(
    uint64_t offset, uint64_t copyNum)
{
    LocalTensor<T1> outValues = outQueueValues_.DeQue<T1>();
    if constexpr (withValue) {
        if constexpr (IsSameType<T1, bfloat16_t>::value) {
            LocalTensor<float> o32 = outValues.template ReinterpretCast<float>();
            this->CastToBF16(outValues, o32, copyNum);
        }
        this->CopyOutValues(valuesGm_, outValues, offset, copyNum);
    }
    outQueueValues_.FreeTensor(outValues);

    LocalTensor<T2> outIndice = outQueueIndice_.DeQue<T2>();
    if constexpr (!IsSameType<T2, T3>::value) {
        LocalTensor<T3> castUb = castIndice.Get<T3>();
        this->CopyOutIndice(indiceGm_, outIndice, offset, copyNum, castUb);
    } else {
        this->CopyOutIndice(indiceGm_, outIndice, offset, copyNum, outIndice);
    }
    outQueueIndice_.FreeTensor(outIndice);
}

#endif // ARG_MAX_V2_H
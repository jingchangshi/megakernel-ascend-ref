/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * ArgMaxV2 Kernel - 支持 FP16/FP32/BF16
 */

#include "kernel_operator.h"
#include "../op_host/arg_max_v2_tiling.h"

using namespace AscendC;

constexpr uint32_t BLOCK_ELEMENTS = 16384;
constexpr uint32_t BUFFER_NUM = 2;

template <typename T>
struct NegInfTraits;

template <>
struct NegInfTraits<float> {
    static constexpr float value() { return -3.402823466e+38F; }
};

template <>
struct NegInfTraits<half> {
    static constexpr half value() { return static_cast<half>(-65504.0); }
};

union FloatUint32 {
    float f;
    uint32_t u;
};

union HalfUint16 {
    half f;
    uint16_t u;
};

// 模板化 Kernel - FP16/FP32
template <typename T>
class KernelArgMaxV2 {
public:
    __aicore__ inline void Init(__gm__ const T* logits, __gm__ int32_t* tokenIds, 
                                const ArgMaxV2OpArgs& tilingData, uint16_t tId);
    __aicore__ inline void Process();

private:
    static constexpr uint32_t ALIGN_ELEMS = (sizeof(T) == 2) ? 16 : 8;

    __aicore__ inline void ProcessBlock(const LocalTensor<T>& inBuf, 
                                        uint32_t len,
                                        uint64_t blockBaseIdx,
                                        T& maxVal,
                                        uint64_t& maxIdx,
                                        LocalTensor<T>& sharedTmpBuffer,
                                        LocalTensor<T>& dstLocal);
    __aicore__ inline void CopyWithPad(const LocalTensor<T>& dst,
                                       const GlobalTensor<T>& src,
                                       uint32_t len,
                                       uint64_t offset);
    __aicore__ inline bool IsGreater(T a, T b);

    GlobalTensor<T> logitsGm_;
    GlobalTensor<int32_t> tokenIdsGm_;
    
    uint64_t batch_;
    uint64_t vocabSize_;
    uint64_t strideBatch_;
    uint16_t tId_;

    TPipe pipe_;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueue_;
    TBuf<TPosition::VECIN> ubWorkBuffer_;
    TBuf<TPosition::VECIN> ubOutBuffer_;
    TBuf<TPosition::VECIN> ubWriteBuffer_;
};

// BF16 特化 - Cast + ReduceMax<float> + Double Buffer
template <>
class KernelArgMaxV2<bfloat16_t> {
public:
    __aicore__ inline void Init(__gm__ const bfloat16_t* logits, __gm__ int32_t* tokenIds, 
                                const ArgMaxV2OpArgs& tilingData, uint16_t tId);
    __aicore__ inline void Process();

private:
    static constexpr uint32_t ALIGN_ELEMS = 16;

    GlobalTensor<bfloat16_t> logitsGm_;
    GlobalTensor<int32_t> tokenIdsGm_;
    
    uint64_t batch_;
    uint64_t vocabSize_;
    uint64_t strideBatch_;
    uint16_t tId_;

    TPipe pipe_;
    TQue<TPosition::VECIN, 2> inQueueBf16_;
    TQue<TPosition::VECIN, 2> inQueueFp32_;
    TBuf<TPosition::VECIN> ubWorkBuffer_;
    TBuf<TPosition::VECIN> ubOutBuffer_;
    TBuf<TPosition::VECIN> ubWriteBuffer_;
};

// ============ FP16/FP32 实现 ============

template <typename T>
__aicore__ inline bool KernelArgMaxV2<T>::IsGreater(T a, T b) {
    return a > b;
}

template <>
__aicore__ inline bool KernelArgMaxV2<half>::IsGreater(half a, half b) {
    return static_cast<float>(a) > static_cast<float>(b);
}

template <typename T>
__aicore__ inline void KernelArgMaxV2<T>::Init(__gm__ const T* logits, __gm__ int32_t* tokenIds, 
                                               const ArgMaxV2OpArgs& tilingData, uint16_t tId) {
    batch_ = tilingData.batch;
    vocabSize_ = tilingData.vocabSize;
    strideBatch_ = tilingData.strideBatch;
    tId_ = tId;

    logitsGm_.SetGlobalBuffer((__gm__ T*)logits, batch_ * strideBatch_);
    tokenIdsGm_.SetGlobalBuffer((__gm__ int32_t*)tokenIds, batch_);

    pipe_.InitBuffer(inQueue_, BUFFER_NUM, BLOCK_ELEMENTS * sizeof(T));
    pipe_.InitBuffer(ubWorkBuffer_, 1024 * sizeof(T));
    pipe_.InitBuffer(ubOutBuffer_, 16 * sizeof(T));
    pipe_.InitBuffer(ubWriteBuffer_, sizeof(int32_t));
    pipe_barrier(PIPE_ALL);
}

template <typename T>
__aicore__ inline void KernelArgMaxV2<T>::CopyWithPad(const LocalTensor<T>& dst,
                                                      const GlobalTensor<T>& src,
                                                      uint32_t len,
                                                      uint64_t offset) {
    uint32_t alignedLen = (len + ALIGN_ELEMS - 1) & ~(ALIGN_ELEMS - 1);
    
    DataCopy(dst, src[offset], alignedLen);
    if (alignedLen > len) {
        T negInf = NegInfTraits<T>::value();
        Duplicate(dst[len], negInf, alignedLen - len);
    }
}

template <typename T>
__aicore__ inline void KernelArgMaxV2<T>::ProcessBlock(const LocalTensor<T>& inBuf, 
                                                       uint32_t len,
                                                       uint64_t blockBaseIdx,
                                                       T& maxVal,
                                                       uint64_t& maxIdx,
                                                       LocalTensor<T>& sharedTmpBuffer,
                                                       LocalTensor<T>& dstLocal) {
    if (len == 0) {
        maxVal = NegInfTraits<T>::value();
        maxIdx = 0;
        return;
    }
    
    ReduceMax<T>(dstLocal, inBuf, sharedTmpBuffer, len, true);
    pipe_barrier(PIPE_ALL);
    
    maxVal = dstLocal.GetValue(0);
    
    uint32_t idxUint;
    if constexpr (std::is_same<T, float>::value) {
        FloatUint32 idxConvert;
        idxConvert.f = dstLocal.GetValue(1);
        idxUint = idxConvert.u;
    } else if constexpr (std::is_same<T, half>::value) {
        HalfUint16 idxConvert;
        idxConvert.f = dstLocal.GetValue(1);
        idxUint = static_cast<uint32_t>(idxConvert.u);
    }
    maxIdx = blockBaseIdx + idxUint;
}

template <typename T>
__aicore__ inline void KernelArgMaxV2<T>::Process() {
    uint64_t row = static_cast<uint64_t>(tId_);
    if (row >= batch_) return;

    uint64_t baseOffset = row * strideBatch_;
    uint64_t loopCount = (vocabSize_ + BLOCK_ELEMENTS - 1) / BLOCK_ELEMENTS;
    if (loopCount == 0) return;
    
    T globalMaxVal = NegInfTraits<T>::value();
    uint64_t globalMaxIdx = 0;

    LocalTensor<T> inBuf0 = inQueue_.AllocTensor<T>();
    LocalTensor<T> inBuf1 = inQueue_.AllocTensor<T>();
    LocalTensor<T> sharedWorkBuf = ubWorkBuffer_.Get<T>();
    LocalTensor<T> staticOutBuf = ubOutBuffer_.Get<T>();

    uint64_t offset0 = baseOffset;
    uint32_t len0 = static_cast<uint32_t>(vocabSize_ > BLOCK_ELEMENTS ? BLOCK_ELEMENTS : vocabSize_);
    CopyWithPad(inBuf0, logitsGm_, len0, offset0);
    
    if (loopCount == 1) {
        pipe_barrier(PIPE_ALL);
        T maxVal;
        uint64_t maxIdx;
        ProcessBlock(inBuf0, len0, 0, maxVal, maxIdx, sharedWorkBuf, staticOutBuf);
        if (IsGreater(maxVal, globalMaxVal)) {
            globalMaxVal = maxVal;
            globalMaxIdx = maxIdx;
        }
        inQueue_.FreeTensor(inBuf0);
        inQueue_.FreeTensor(inBuf1);
        
        // 使用 DataCopyParams 写入4字节
        LocalTensor<int32_t> writeBuf = ubWriteBuffer_.Get<int32_t>();
        writeBuf.SetValue(0, static_cast<int32_t>(globalMaxIdx));
        pipe_barrier(PIPE_ALL);
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = sizeof(int32_t);  // 4字节
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(tokenIdsGm_[row], writeBuf, copyParams);
        pipe_barrier(PIPE_ALL);
        return;
    }
    
    uint64_t offset1 = baseOffset + BLOCK_ELEMENTS;
    uint64_t remain1 = vocabSize_ - BLOCK_ELEMENTS;
    uint32_t len1 = static_cast<uint32_t>(remain1 > BLOCK_ELEMENTS ? BLOCK_ELEMENTS : remain1);
    CopyWithPad(inBuf1, logitsGm_, len1, offset1);
    
    pipe_barrier(PIPE_ALL);
    {
        T maxVal;
        uint64_t maxIdx;
        ProcessBlock(inBuf0, len0, 0, maxVal, maxIdx, sharedWorkBuf, staticOutBuf);
        if (IsGreater(maxVal, globalMaxVal)) {
            globalMaxVal = maxVal;
            globalMaxIdx = maxIdx;
        }
    }
    
    uint64_t runningBlockBaseIdx = BLOCK_ELEMENTS;
    for (uint64_t i = 1; i < loopCount - 1; i++) {
        uint64_t nextOffset = baseOffset + (i + 1) * BLOCK_ELEMENTS;
        uint64_t nextRemain = vocabSize_ - (i + 1) * BLOCK_ELEMENTS;
        uint32_t nextLen = static_cast<uint32_t>(nextRemain > BLOCK_ELEMENTS ? BLOCK_ELEMENTS : nextRemain);
        uint32_t nextAlignedLen = (nextLen + ALIGN_ELEMS - 1) & ~(ALIGN_ELEMS - 1);
        
        DataCopy(inBuf0, logitsGm_[nextOffset], nextAlignedLen);
        if (nextAlignedLen > nextLen) {
            Duplicate(inBuf0[nextLen], NegInfTraits<T>::value(), nextAlignedLen - nextLen);
        }
        
        pipe_barrier(PIPE_ALL);
        {
            T maxVal;
            uint64_t maxIdx;
            ProcessBlock(inBuf1, len1, runningBlockBaseIdx, maxVal, maxIdx, sharedWorkBuf, staticOutBuf);
            if (IsGreater(maxVal, globalMaxVal)) {
                globalMaxVal = maxVal;
                globalMaxIdx = maxIdx;
            }
        }
        
        LocalTensor<T> tempIn = inBuf0;
        inBuf0 = inBuf1;
        inBuf1 = tempIn;
        
        runningBlockBaseIdx += BLOCK_ELEMENTS;
        len1 = nextLen;
    }
    
    pipe_barrier(PIPE_ALL);
    {
        T maxVal;
        uint64_t maxIdx;
        uint64_t lastOffset = (loopCount - 1) * BLOCK_ELEMENTS;
        uint32_t lastLen = static_cast<uint32_t>(vocabSize_ - lastOffset);
        ProcessBlock(inBuf1, lastLen, lastOffset, maxVal, maxIdx, sharedWorkBuf, staticOutBuf);
        if (IsGreater(maxVal, globalMaxVal)) {
            globalMaxVal = maxVal;
            globalMaxIdx = maxIdx;
        }
    }
    
    inQueue_.FreeTensor(inBuf0);
    inQueue_.FreeTensor(inBuf1);
    
    // 使用 DataCopyParams 写入4字节
    LocalTensor<int32_t> writeBuf = ubWriteBuffer_.Get<int32_t>();
    writeBuf.SetValue(0, static_cast<int32_t>(globalMaxIdx));
    pipe_barrier(PIPE_ALL);
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = sizeof(int32_t);  // 4字节
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(tokenIdsGm_[row], writeBuf, copyParams);
    pipe_barrier(PIPE_ALL);
}

// ============ BF16 特化实现 ============

__aicore__ inline void KernelArgMaxV2<bfloat16_t>::Init(__gm__ const bfloat16_t* logits, 
                                                         __gm__ int32_t* tokenIds, 
                                                         const ArgMaxV2OpArgs& tilingData, 
                                                         uint16_t tId) {
    batch_ = tilingData.batch;
    vocabSize_ = tilingData.vocabSize;
    strideBatch_ = tilingData.strideBatch;
    tId_ = tId;

    logitsGm_.SetGlobalBuffer((__gm__ bfloat16_t*)logits, batch_ * strideBatch_);
    tokenIdsGm_.SetGlobalBuffer((__gm__ int32_t*)tokenIds, batch_);

    pipe_.InitBuffer(inQueueBf16_, 2, BLOCK_ELEMENTS * sizeof(bfloat16_t));
    pipe_.InitBuffer(inQueueFp32_, 2, BLOCK_ELEMENTS * sizeof(float));
    pipe_.InitBuffer(ubWorkBuffer_, 1024 * sizeof(float));
    pipe_.InitBuffer(ubOutBuffer_, 16 * sizeof(float));
    pipe_.InitBuffer(ubWriteBuffer_, sizeof(int32_t));
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void KernelArgMaxV2<bfloat16_t>::Process() {
    uint64_t row = static_cast<uint64_t>(tId_);
    if (row >= batch_) return;

    uint64_t baseOffset = row * strideBatch_;
    uint64_t loopCount = (vocabSize_ + BLOCK_ELEMENTS - 1) / BLOCK_ELEMENTS;
    if (loopCount == 0) return;
    
    float globalMaxVal = -3.402823466e+38F;
    uint64_t globalMaxIdx = 0;

    LocalTensor<bfloat16_t> bf16Buf0 = inQueueBf16_.AllocTensor<bfloat16_t>();
    LocalTensor<bfloat16_t> bf16Buf1 = inQueueBf16_.AllocTensor<bfloat16_t>();
    LocalTensor<float> fp32Buf0 = inQueueFp32_.AllocTensor<float>();
    LocalTensor<float> fp32Buf1 = inQueueFp32_.AllocTensor<float>();
    LocalTensor<float> sharedWorkBuf = ubWorkBuffer_.Get<float>();
    LocalTensor<float> staticOutBuf = ubOutBuffer_.Get<float>();

    // 第一个 block
    uint64_t offset0 = baseOffset;
    uint32_t len0 = static_cast<uint32_t>(vocabSize_ > BLOCK_ELEMENTS ? BLOCK_ELEMENTS : vocabSize_);
    uint32_t alignedLen0 = (len0 + ALIGN_ELEMS - 1) & ~(ALIGN_ELEMS - 1);
    
    DataCopy(bf16Buf0, logitsGm_[offset0], alignedLen0);
    pipe_barrier(PIPE_ALL);
    
    // Cast API: BF16 → FP32
    Cast(fp32Buf0, bf16Buf0, RoundMode::CAST_NONE, len0);
    pipe_barrier(PIPE_ALL);
    // 填充负无穷
    for (uint32_t j = len0; j < alignedLen0; j++) {
        fp32Buf0.SetValue(j, -3.402823466e+38F);
    }
    
    if (loopCount == 1) {
        pipe_barrier(PIPE_ALL);
        ReduceMax<float>(staticOutBuf, fp32Buf0, sharedWorkBuf, len0, true);
        pipe_barrier(PIPE_ALL);
        
        float fMaxVal = staticOutBuf.GetValue(0);
        float fIdx = staticOutBuf.GetValue(1);
        uint32_t idxUint = *reinterpret_cast<uint32_t*>(&fIdx);
        
        inQueueBf16_.FreeTensor(bf16Buf0);
        inQueueBf16_.FreeTensor(bf16Buf1);
        inQueueFp32_.FreeTensor(fp32Buf0);
        inQueueFp32_.FreeTensor(fp32Buf1);
        
        int32_t result = (fMaxVal > globalMaxVal && idxUint < len0) ? static_cast<int32_t>(idxUint) : 0;
        LocalTensor<int32_t> writeBuf = ubWriteBuffer_.Get<int32_t>();
        writeBuf.SetValue(0, result);
        pipe_barrier(PIPE_ALL);
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = sizeof(int32_t);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(tokenIdsGm_[row], writeBuf, copyParams);
        pipe_barrier(PIPE_ALL);
        return;
    }
    
    // 第二个 block
    uint64_t offset1 = baseOffset + BLOCK_ELEMENTS;
    uint32_t len1 = static_cast<uint32_t>(vocabSize_ - BLOCK_ELEMENTS > BLOCK_ELEMENTS ? BLOCK_ELEMENTS : vocabSize_ - BLOCK_ELEMENTS);
    uint32_t alignedLen1 = (len1 + ALIGN_ELEMS - 1) & ~(ALIGN_ELEMS - 1);
    
    DataCopy(bf16Buf1, logitsGm_[offset1], alignedLen1);
    pipe_barrier(PIPE_ALL);
    
    // Cast API: BF16 → FP32
    Cast(fp32Buf1, bf16Buf1, RoundMode::CAST_NONE, len1);
    pipe_barrier(PIPE_ALL);
    for (uint32_t j = len1; j < alignedLen1; j++) {
        fp32Buf1.SetValue(j, -3.402823466e+38F);
    }
    
    // 处理第一个 block
    pipe_barrier(PIPE_ALL);
    {
        ReduceMax<float>(staticOutBuf, fp32Buf0, sharedWorkBuf, len0, true);
        pipe_barrier(PIPE_ALL);
        
        float fMaxVal = staticOutBuf.GetValue(0);
        float fIdx = staticOutBuf.GetValue(1);
        uint32_t idxUint = *reinterpret_cast<uint32_t*>(&fIdx);
        if (fMaxVal > globalMaxVal && idxUint < len0) {
            globalMaxVal = fMaxVal;
            globalMaxIdx = idxUint;
        }
    }
    
    // 剩余 blocks - double buffer 流水线
    uint64_t runningBlockBaseIdx = BLOCK_ELEMENTS;
    for (uint64_t i = 1; i < loopCount - 1; i++) {
        uint64_t nextOffset = baseOffset + (i + 1) * BLOCK_ELEMENTS;
        uint32_t nextLen = static_cast<uint32_t>(vocabSize_ - (i + 1) * BLOCK_ELEMENTS > BLOCK_ELEMENTS ? BLOCK_ELEMENTS : vocabSize_ - (i + 1) * BLOCK_ELEMENTS);
        uint32_t nextAlignedLen = (nextLen + ALIGN_ELEMS - 1) & ~(ALIGN_ELEMS - 1);
        
        DataCopy(bf16Buf0, logitsGm_[nextOffset], nextAlignedLen);
        pipe_barrier(PIPE_ALL);
        
        // Cast API: BF16 → FP32
        Cast(fp32Buf0, bf16Buf0, RoundMode::CAST_NONE, nextLen);
        pipe_barrier(PIPE_ALL);
        for (uint32_t j = nextLen; j < nextAlignedLen; j++) {
            fp32Buf0.SetValue(j, -3.402823466e+38F);
        }
        
        // 处理当前 block
        pipe_barrier(PIPE_ALL);
        {
            ReduceMax<float>(staticOutBuf, fp32Buf1, sharedWorkBuf, len1, true);
            pipe_barrier(PIPE_ALL);
            
            float fMaxVal = staticOutBuf.GetValue(0);
            float fIdx = staticOutBuf.GetValue(1);
            uint32_t idxUint = *reinterpret_cast<uint32_t*>(&fIdx);
            if (fMaxVal > globalMaxVal && idxUint < len1) {
                globalMaxVal = fMaxVal;
                globalMaxIdx = runningBlockBaseIdx + idxUint;
            }
        }
        
        LocalTensor<float> tempFp32 = fp32Buf0;
        fp32Buf0 = fp32Buf1;
        fp32Buf1 = tempFp32;
        LocalTensor<bfloat16_t> tempBf16 = bf16Buf0;
        bf16Buf0 = bf16Buf1;
        bf16Buf1 = tempBf16;
        
        runningBlockBaseIdx += BLOCK_ELEMENTS;
        len1 = nextLen;
    }
    
    // 最后一个 block
    pipe_barrier(PIPE_ALL);
    {
        ReduceMax<float>(staticOutBuf, fp32Buf1, sharedWorkBuf, len1, true);
        pipe_barrier(PIPE_ALL);
        
        float fMaxVal = staticOutBuf.GetValue(0);
        float fIdx = staticOutBuf.GetValue(1);
        uint32_t idxUint = *reinterpret_cast<uint32_t*>(&fIdx);
        if (fMaxVal > globalMaxVal && idxUint < len1) {
            globalMaxVal = fMaxVal;
            globalMaxIdx = runningBlockBaseIdx + idxUint;
        }
    }
    
    inQueueBf16_.FreeTensor(bf16Buf0);
    inQueueBf16_.FreeTensor(bf16Buf1);
    inQueueFp32_.FreeTensor(fp32Buf0);
    inQueueFp32_.FreeTensor(fp32Buf1);
    
    LocalTensor<int32_t> writeBuf = ubWriteBuffer_.Get<int32_t>();
    writeBuf.SetValue(0, static_cast<int32_t>(globalMaxIdx));
    pipe_barrier(PIPE_ALL);
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = sizeof(int32_t);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(tokenIdsGm_[row], writeBuf, copyParams);
    pipe_barrier(PIPE_ALL);
}

// ============ 入口函数 ============

extern "C" __attribute__((noinline)) __aicore__
void tiled_arg_max_v2_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt) {
    (void)tCnt;
    __gm__ uint64_t* ios_ptr = (__gm__ uint64_t*)ios;
    uint64_t logits = ios_ptr[0];
    uint64_t tokenIds = ios_ptr[1];

    __gm__ ArgMaxV2OpArgs* tilingDataPtr = (__gm__ ArgMaxV2OpArgs*)args;
    ArgMaxV2OpArgs tilingData;
    tilingData.batch       = tilingDataPtr->batch;
    tilingData.vocabSize   = tilingDataPtr->vocabSize;
    tilingData.strideBatch = tilingDataPtr->strideBatch;
    tilingData.inputDtype  = tilingDataPtr->inputDtype;

    if (tilingData.inputDtype == ARG_MAX_V2_DTYPE_FP16) {
        KernelArgMaxV2<half> op;
        op.Init((__gm__ const half*)logits, (__gm__ int32_t*)tokenIds, tilingData, tId);
        op.Process();
    } else if (tilingData.inputDtype == ARG_MAX_V2_DTYPE_BF16) {
        KernelArgMaxV2<bfloat16_t> op;
        op.Init((__gm__ const bfloat16_t*)logits, (__gm__ int32_t*)tokenIds, tilingData, tId);
        op.Process();
    } else {
        KernelArgMaxV2<float> op;
        op.Init((__gm__ const float*)logits, (__gm__ int32_t*)tokenIds, tilingData, tId);
        op.Process();
    }
}

extern "C" __attribute__((noinline)) __aicore__ void tiled_arg_max_v2() {
    tiled_arg_max_v2_impl(nullptr, nullptr, 0, 0);
}
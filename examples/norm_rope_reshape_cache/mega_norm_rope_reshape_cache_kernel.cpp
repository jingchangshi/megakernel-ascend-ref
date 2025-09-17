#include "kernel_operator.h"
#include "acl/acl.h"
#include "tiling/norm_and_rope_tiling_data.h"

using namespace AscendC;

#define BATCH_SIZE 1024
#define SEQ_LEN 1024
#define HIDDEN_SIZE 1024

constexpr uint32_t BUF_FACTOR = 2; // 1(g) + 1(workspace) = 2
constexpr uint32_t OFFSET_GAMMA = 0;
constexpr uint32_t OFFSET_CALC = 1;
constexpr uint32_t BLOCK_SIZE = 32;
constexpr int64_t SLICE_SIZE_FP16 = 12288;
constexpr uint32_t NUM_TWO = 2;
constexpr uint32_t BLK_SIZE = 32; // 一个block字节数
const constexpr uint8_t REPEAT_STRIDE = 8; // 默认stride, 8 * 32 = 256
constexpr uint32_t ELE_NUM_FP16 = 16; // 一个block fp16元素个数
// constexpr uint32_t MAX_ROW = 30; // 一个循环处理的最大行数

enum class ArchType { ASCEND_V220, ASCEND_V200, ASCEND_M200 };

class RmsNormAndRopeAndReshapeAndCache {
public:
    __aicore__ inline RmsNormAndRopeAndReshapeAndCache() {};

    __aicore__ inline void Init(TPipe* pipeIn, GM_ADDR x, GM_ADDR gamma,
        GM_ADDR keyRope, GM_ADDR cos, GM_ADDR sin, GM_ADDR slotMapping, GM_ADDR keycacheOut,
        const RmsNormAndRopeAndReshapeAndCacheTilingData& tiling, uint32_t coreIdx)
    {
        numRow_ = tiling.numRow; // B*S
        numCol_ = tiling.numCol; // H
        numCore_ = tiling.numCore;
        avgFactor_ = tiling.avgFactor;
        precisionMode_ = tiling.precisionMode;
        epsilon_ = tiling.epsilon;
        ropeHiddenSizeK_ = tiling.ropeHiddenSizeK; //H
        ropeHeadDimK_ = tiling.ropeHeadDimK; // HeadDim
        ropeHeadNumK_ = tiling.ropeHeadNumK; // Head
        rACNumTokens_ = tiling.racNumTokens; // Head
        rACHeadSizeK_ = tiling.racHeadSizeK; // HeadDim
        rotaryCoeff_ = tiling.rotaryCoeff;
        maxRow_ = tiling.maxRow; // ub
        currentCoreIdx = coreIdx;
        if (currentCoreIdx >= numCore_) {
            return;
        }
        rowWork = (numRow_ + numCore_ - 1) / numCore_;
        rowWork_ = (currentCoreIdx < numCore_ - 1) ? rowWork : (numRow_ - rowWork * (numCore_ - 1));
        xGmOffset = static_cast<uint32_t>(rowWork) * numCol_;
        ropeGmOffset = static_cast<uint32_t>(rowWork) * ropeHiddenSizeK_;
        ropeRotateStride = ropeHeadDimK_ / rotaryCoeff_;
        cosPad_ = 0;
        sinPad_ = cosPad_ + ropeHeadDimK_ * maxRow_;
        negOne_ = sinPad_ + ropeHeadDimK_ * maxRow_;
        oriPos_ = negOne_ + ropeHeadDimK_ * maxRow_;
        padBefore_ = oriPos_ + ropeHeadDimK_;
        removeBefore_ = padBefore_ + ropeHeadDimK_ * maxRow_;
        rotaryStrideOffset = (ropeHeadDimK_ == rotaryCoeff_) ? 1 : ropeRotateStride; // 32
        xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x + currentCoreIdx * xGmOffset);
        gammaGm.SetGlobalBuffer((__gm__ bfloat16_t*)gamma);
        ropeGm.SetGlobalBuffer((__gm__ bfloat16_t*)keyRope + currentCoreIdx * ropeGmOffset);
        cosGm.SetGlobalBuffer((__gm__ bfloat16_t*)cos + currentCoreIdx * ropeGmOffset);
        sinGm.SetGlobalBuffer((__gm__ bfloat16_t*)sin + currentCoreIdx * ropeGmOffset);
        slotMappingGm.SetGlobalBuffer((__gm__ int32_t*)slotMapping);
        keyCacheOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)keycacheOut);

        pipe = pipeIn;
        pipe->InitBuffer(xFp16TmpBuffer, numCol_ * maxRow_ * sizeof(bfloat16_t));
        pipe->InitBuffer(gammaFp16TmpBuffer, numCol_ * sizeof(bfloat16_t));
        pipe->InitBuffer(xFp32TmpBuffer, numCol_ * sizeof(float));
        pipe->InitBuffer(gammaFp32TmpBuffer, numCol_ * sizeof(float));
        pipe->InitBuffer(calcBuffer, BUF_FACTOR * numCol_ * sizeof(float));
        pipe->InitBuffer(keyRopeFp16TmpBuffer, numCol_ * maxRow_ * sizeof(bfloat16_t));
        pipe->InitBuffer(keyRopeFp32TmpBuffer, numCol_ * maxRow_ * sizeof(float));
        pipe->InitBuffer(keyRACFp16TmpBuffer, rACHeadSizeK_ * sizeof(bfloat16_t));
    }

    __aicore__ inline void ExpandNeg(LocalTensor<bfloat16_t>& tempBuf,
        uint32_t headNumTemp, uint32_t rowWorkNum)
    {
        Duplicate(tempBuf[negOne_], (bfloat16_t)-1, ropeRotateStride);
        Duplicate(tempBuf[ropeRotateStride + negOne_], (bfloat16_t)1, ropeRotateStride);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CosSinBroadcast(LocalTensor<bfloat16_t> &tempBuf,
        uint32_t Calclen, uint32_t rowWorkNum, uint32_t cosSinOffset)
    {
        DataCopyParams copyParams = {
            1, static_cast<uint16_t>((ropeHeadDimK_ * rowWorkNum * sizeof(bfloat16_t) + BLK_SIZE - 1) / BLK_SIZE), 0, 0};
        DataCopy(tempBuf[cosPad_], cosGm[cosSinOffset], copyParams);
        DataCopy(tempBuf[sinPad_], sinGm[cosSinOffset], copyParams);
        PipeBarrier<PIPE_MTE2>();
    }

    __aicore__ inline void QkComm(const GlobalTensor<bfloat16_t> &src,
        uint32_t hiddenSizeTmp, LocalTensor<bfloat16_t> &tempBuf, uint32_t headNumTemp, uint32_t ropeOffset)
    {
        uint16_t hiddenSizeBlk = static_cast<uint16_t>(hiddenSizeTmp * rowWorkNum / ELE_NUM_FP16); // 4
        DataCopy(tempBuf[oriPos_], src[ropeOffset], {1, hiddenSizeBlk, 0, 0}); // 搬运keyRope
        PipeBarrier<PIPE_MTE2>();
        // SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        // WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        DataCopyParams copyParams = {static_cast<uint16_t>(headNumTemp * rowWorkNum),
            static_cast<uint16_t>(rotaryStrideOffset / ELE_NUM_FP16),
            static_cast<uint16_t>(rotaryStrideOffset / ELE_NUM_FP16),
            static_cast<uint16_t>(rotaryStrideOffset / ELE_NUM_FP16)};
        // 旋转keyRope
        DataCopy(tempBuf[removeBefore_ + rotaryStrideOffset], tempBuf[oriPos_], copyParams); // 搬后半段
        DataCopy(tempBuf[removeBefore_], tempBuf[oriPos_ + rotaryStrideOffset], copyParams); // 搬前半段
    }

    __aicore__ inline float ComputeSliceSquareSum(LocalTensor<float>& in,
        LocalTensor<float>& tmp, LocalTensor<float>& workLocal, uint32_t count)
    {
        Mul(tmp, in, in, count);
        PipeBarrier<PIPE_V>();
        ReduceSum(tmp, tmp, workLocal, count);
        PipeBarrier<PIPE_V>();
        // SetFlag<HardEvent::V_S>(EVENT_ID0);
        // WaitFlag<HardEvent::V_S>(EVENT_ID0);
        return tmp.GetValue(0);
    }

    __aicore__ inline void ComputeRmsNormFast(LocalTensor<bfloat16_t>& out,
        LocalTensor<float> in, float rms, LocalTensor<bfloat16_t>& gamma, uint32_t count, LocalTensor<float>& tmp,
        LocalTensor<float>& gammaFp32)
    {
        Duplicate(tmp, rms, count);
        PipeBarrier<PIPE_V>();
        // TODO
        Div(tmp, in, tmp, count);
        PipeBarrier<PIPE_V>();
        Mul(in, gammaFp32, tmp, count);
        PipeBarrier<PIPE_V>();
        // SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        // WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        PipeBarrier<PIPE_MTE3>();
        Cast(out, in, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
    }
    
    __aicore__ inline void ComputeRmsNorm(LocalTensor<bfloat16_t>& RACTokenLocal,
        LocalTensor<bfloat16_t>& gamma, LocalTensor<float>& gammaFp32)
    {
        LocalTensor<float> calTask = calcBuffer.Get<float>(OFFSET_CALC * numCol_);
        float rms = sqrt(ComputeSliceSquareSum(xFp32, calTask, calTask, numCol_) * avgFactor_ + epsilon_);
        PipeBarrier<PIPE_V>();
        ComputeRmsNormFast(RACTokenLocal, xFp32, rms, gamma, numCol_, calTask, gammaFp32);
    }

    template <ArchType ArchTag, typename DType>
    __aicore__ inline void mul_v(AscendC::LocalTensor<DType> dst,
                                AscendC::LocalTensor<DType> src0,
                                AscendC::LocalTensor<DType> src1,
                                uint8_t repeat,
                                uint8_t dstBlockStride,
                                uint8_t src0BlockStride,
                                uint8_t src1BlockStride,
                                uint8_t dstRepeatStride,
                                uint8_t src0RepeatStride,
                                uint8_t src1RepeatStride)
    {
        AscendC::Mul<DType, false>(
            dst,
            src0,
            src1,
            (uint64_t)0,
            repeat,
            AscendC::BinaryRepeatParams(
                dstBlockStride, src0BlockStride, src1BlockStride, dstRepeatStride, src0RepeatStride, src1RepeatStride));
    }

    template <ArchType ArchTag, typename DType>
    __aicore__ inline void add_v(AscendC::LocalTensor<DType> dst,
                                AscendC::LocalTensor<DType> src0,
                                AscendC::LocalTensor<DType> src1,
                                uint8_t repeat,
                                uint8_t dstBlockStride,
                                uint8_t src0BlockStride,
                                uint8_t src1BlockStride,
                                uint8_t dstRepeatStride,
                                uint8_t src0RepeatStride,
                                uint8_t src1RepeatStride)
    {
        AscendC::Add<DType, false>(
            dst,
            src0,
            src1,
            (uint64_t)0,
            repeat,
            AscendC::BinaryRepeatParams(
                dstBlockStride, src0BlockStride, src1BlockStride, dstRepeatStride, src0RepeatStride, src1RepeatStride));
    }

    __aicore__ inline void CalcRopeAlign(LocalTensor<bfloat16_t> &tempBuf,
        uint32_t repeatTimes1, uint32_t oriPosTemp, uint32_t removeTemp, uint32_t padTemp)
    {
        Cast(keyRopeFp32, tempBuf, RoundMode::CAST_NONE, numCol_ * maxRow_);
        PipeBarrier<PIPE_V>();
        mul_v<ArchType::ASCEND_V220, float>(keyRopeFp32[oriPosTemp], keyRopeFp32[cosPadTmp], keyRopeFp32[oriPosTemp],
            repeatTimes1, 1, 1, 1, REPEAT_STRIDE, REPEAT_STRIDE, REPEAT_STRIDE); // keyRope*cos
        PipeBarrier<PIPE_V>();
        mul_v<ArchType::ASCEND_V220, float>(keyRopeFp32[removeTemp], keyRopeFp32[negOne_], keyRopeFp32[removeTemp],
            repeatTimes1, 1, 1, 1, REPEAT_STRIDE, REPEAT_STRIDE, REPEAT_STRIDE); // rotateHalf(keyRope)
        PipeBarrier<PIPE_V>();
        mul_v<ArchType::ASCEND_V220, float>(keyRopeFp32[removeTemp], keyRopeFp32[sinPadTmp], keyRopeFp32[removeTemp],
            repeatTimes1, 1, 1, 1, REPEAT_STRIDE, REPEAT_STRIDE, REPEAT_STRIDE); // rotateHalf(keyRope)*sin
        PipeBarrier<PIPE_V>();
        add_v<ArchType::ASCEND_V220, float>(keyRopeFp32[padTemp], keyRopeFp32[removeTemp], keyRopeFp32[oriPosTemp],
            repeatTimes1, 1, 1, 1, REPEAT_STRIDE, REPEAT_STRIDE, REPEAT_STRIDE); // keyRope*cos+rotateHalf(keyRope)*sin
        PipeBarrier<PIPE_V>();
        Cast(RACTokenLocal[numCol_], keyRopeFp32[padTemp], RoundMode::CAST_RINT, ropeHiddenSizeK_);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopykVCache(LocalTensor<bfloat16_t>& ubAddr,
        GlobalTensor<bfloat16_t>& dst, uint64_t cacheStart, DataCopyParams& copyParamsOut)
    {
        DataCopy(dst[cacheStart], ubAddr, copyParamsOut);
        PipeBarrier<PIPE_MTE3>();
    }

    __aicore__ inline void Process()
    {
        uint32_t loopNums = (rowWork_ + maxRow_ - 1) / maxRow_;
        uint32_t tailLoopRowNums = rowWork_ % maxRow_ == 0 ? maxRow_ : rowWork_ % maxRow_;
        for (uint32_t loopNum = 0; loopNum < loopNums; ++loopNum) {
            rowWorkNum = loopNum == loopNums - 1 ? tailLoopRowNums : maxRow_;
            uint32_t headNumTempK = ropeHiddenSizeK_ / ropeHeadDimK_; // 1
            xFp16 = xFp16TmpBuffer.Get<bfloat16_t>();
            xFp32 = xFp32TmpBuffer.Get<float>();
            gamma = gammaFp16TmpBuffer.Get<bfloat16_t>();
            gammaFp32 = gammaFp32TmpBuffer.Get<float>();
            keyRopeFp16 = keyRopeFp16TmpBuffer.Get<bfloat16_t>();
            keyRopeFp32 = keyRopeFp32TmpBuffer.Get<float>();
            uint32_t repeatTimeOnce = (ropeHiddenSizeK_ + repeatSize - 1) / repeatSize; // 1
            RACTokenLocal = keyRACFp16TmpBuffer.Get<bfloat16_t>();
            rACTokenSizeK_ = rACHeadSizeK_; // 576
            rACNumBlocks_ = rACTokenSizeK_ * sizeof(bfloat16_t) / BLOCK_SIZE; // 2304
            DataCopyParams copyParams = {1, static_cast<uint16_t>(rACNumBlocks_), 0, 0};

            DataCopy(xFp16, xGm[loopNum * maxRow_ * numCol_], numCol_ * rowWorkNum);
            PipeBarrier<PIPE_MTE2>();
            DataCopy(gamma, gammaGm[0], numCol_);
            PipeBarrier<PIPE_MTE2>();
            // SetFlag<HardEvent::MTE2_V>(eventIdMTE22VA1);
            // WaitFlag<HardEvent::MTE2_V>(eventIdMTE22VA1);
            Cast(gammaFp32, gamma, RoundMode::CAST_NONE, numCol_); // AIV

            ExpandNeg(keyRopeFp16, ropeHeadNumK_, rowWorkNum); // 填充-1,1
            uint32_t ropeOffset = loopNum * maxRow_ * ropeHeadDimK_;
            CosSinBroadcast(keyRopeFp16, ropeHiddenSizeK_, rowWorkNum, ropeOffset); // 搬运cos sin
            PipeBarrier<PIPE_MTE2>();
            QkComm(ropeGm, ropeHiddenSizeK_, keyRopeFp16, headNumTempK, ropeOffset);

            for (uint32_t loop = 0; loop < rowWorkNum; ++loop) {
                uint32_t offset = loop * numCol_;
                cosPadTmp = cosPad_ + loop * ropeHeadDimK_;
                sinPadTmp = sinPad_ + loop * ropeHeadDimK_;
                oriPosTmp = oriPos_ + loop * ropeHeadDimK_;
                removeBeforeTmp = removeBefore_ + loop * ropeHeadDimK_;

                uint32_t slotValueOffset = currentCoreIdx * rowWork + loopNum * maxRow_;
                int64_t slotValue = static_cast<int64_t>(slotMappingGm.GetValue(loop + slotValueOffset));
                uint64_t cacheStart = static_cast<uint64_t>(slotValue) * static_cast<uint64_t>(rACTokenSizeK_);
                Cast(xFp32, xFp16[offset], RoundMode::CAST_NONE, numCol_);
                PipeBarrier<PIPE_V>();

                ComputeRmsNorm(RACTokenLocal, gamma, gammaFp32); // rmsNorm

                CalcRopeAlign(keyRopeFp16, repeatTimeOnce, oriPosTmp, removeBeforeTmp, padBefore_);

                if (slotValue < 0) {
                    continue;
                }
                // SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                // WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                PipeBarrier<PIPE_V>();
                CopykVCache(RACTokenLocal, keyCacheOutGm, cacheStart, copyParams);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

protected:
    GlobalTensor<bfloat16_t> xGm, gammaGm, ropeGm, cosGm, sinGm, keyCacheOutGm;
    GlobalTensor<int32_t> slotMappingGm;
    TBuf<TPosition::VECCALC> xFp16TmpBuffer, xFp32TmpBuffer, gammaFp16TmpBuffer, gammaFp32TmpBuffer, calcBuffer,
        keyRopeFp16TmpBuffer, keyRopeFp32TmpBuffer, keyRACFp16TmpBuffer, keyCacheInTmpBuffer;

    LocalTensor<bfloat16_t> xFp16, gamma, keyRopeFp16, RACTokenLocal;
    LocalTensor<float> xFp32, gammaFp32, keyRopeFp32;

    uint32_t numRow_;
    uint32_t rowWork;
    uint32_t numCol_;
    uint32_t numCore_;
    uint32_t rowWork_;
    float avgFactor_;
    uint32_t precisionMode_;
    float epsilon_;
    uint32_t ropeHiddenSizeK_;
    uint32_t ropeHeadDimK_;
    uint32_t ropeHeadNumK_;
    uint32_t rACNumTokens_;
    uint32_t rACHeadSizeK_;
    uint32_t repeatSize{128};
    uint32_t rotaryCoeff_;
    uint32_t currentCoreIdx;
    uint32_t xGmOffset;
    uint32_t ropeGmOffset;
    uint32_t rACTokenSizeK_;
    uint32_t rACNumBlocks_;
    uint32_t ropeRotateStride;
    uint32_t negOne_{0}; // -1 -1 -1 0 0 0在uB中的位置
    uint32_t cosPad_{0}; // broadcast的cos在uB中的位置
    uint32_t sinPad_{0}; // broadcast的sin在uB中的位置
    uint32_t oriPos_{0}; // q,k在uB中的位置
    uint32_t rowWorkNum{0};
    uint32_t cosPadTmp{0};
    uint32_t sinPadTmp{0};
    uint32_t oriPosTmp{0};
    uint32_t removeBeforeTmp{0};
    uint32_t padBefore_{0}; // 保存qk[-x : hiddensize - x]
    uint32_t removeBefore_{0}; // 保存qk[x : hiddensize + x]
    uint32_t sliceTimeK_{1};
    uint32_t rotaryStrideOffset{0}; // 每次旋转长度
    uint32_t maxRow_; // 一个循环处理的最大行数

private:
    TPipe* pipe;
};


extern "C" __attribute__((noinline)) __aicore__ void rms_norm_and_rope_and_reshape_and_cache_new_impl(
    __gm__ uint8_t* args, uint32_t coreIdx, uint32_t coreNum)
{
    // 该融合算子当前规格只支持float16
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *x = (__gm__ uint8_t*)(args_ptr[0]);
    __gm__ uint8_t *gamma = (__gm__ uint8_t*)(args_ptr[1]);
    __gm__ uint8_t *keyRope = (__gm__ uint8_t*)(args_ptr[2]);
    __gm__ uint8_t *cos = (__gm__ uint8_t*)(args_ptr[3]);
    __gm__ uint8_t *sin = (__gm__ uint8_t*)(args_ptr[4]);
    __gm__ uint8_t *slotMapping = (__gm__ uint8_t*)(args_ptr[5]);
    __gm__ uint8_t *keycacheout = (__gm__ uint8_t*)(args_ptr[6]);

    RmsNormAndRopeAndReshapeAndCacheTilingData tilingData;
    __gm__ RmsNormAndRopeAndReshapeAndCacheTilingData *ptr2 = (__gm__ RmsNormAndRopeAndReshapeAndCacheTilingData*)args;
    tilingData.numRow = ptr2->numRow;
    tilingData.numCol = ptr2->numCol;
    tilingData.numCore = ptr2->numCore;
    tilingData.avgFactor = ptr2->avgFactor;
    tilingData.precisionMode = ptr2->precisionMode;
    tilingData.epsilon = ptr2->epsilon;
    tilingData.ropeNumTokens = ptr2->ropeNumTokens;
    tilingData.ropeHiddenSizeK = ptr2->ropeHiddenSizeK;
    tilingData.ropeHeadDimK = ptr2->ropeHeadDimK;
    tilingData.ropeHeadNumK = ptr2->ropeHeadNumK;
    tilingData.racNumTokens = ptr2->racNumTokens;
    tilingData.slotMappingLen = ptr2->slotMappingLen;
    tilingData.racNumHeads = ptr2->racNumHeads;
    tilingData.racHeadSizeK = ptr2->racHeadSizeK;
    tilingData.rotaryCoeff = ptr2->rotaryCoeff;
    tilingData.maxRow = ptr2->maxRow;

    RmsNormAndRopeAndReshapeAndCache op;
    AscendC::TPipe pipe;
    op.Init(&pipe, x, gamma, keyRope, cos, sin, slotMapping, keycacheout, tilingData, coreIdx);
    op.Process();
    return;
}

extern "C" __global__ __aicore__ void rms_norm_and_rope_and_reshape_and_cache_new()
{
    rms_norm_and_rope_and_reshape_and_cache_new_impl(nullptr, 0, 0);
    return;
}

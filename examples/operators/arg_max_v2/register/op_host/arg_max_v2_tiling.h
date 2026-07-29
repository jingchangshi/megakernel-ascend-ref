/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#pragma once
#include <cstdint>

#define ARG_MAX_V2_DTYPE_FP16  0
#define ARG_MAX_V2_DTYPE_FLOAT 1
#define ARG_MAX_V2_DTYPE_BF16  2
#define ARG_MAX_V2_DTYPE_INT64 3
#define ARG_MAX_V2_DTYPE_INT32 4

#define ARG_MAX_V2_STATUS_OK    0
#define ARG_MAX_V2_STATUS_WRONG 1

#define TILING_KEY_GROUP_REDUCE 30001
#define MAX_VALUE_UINT16 65535
#define MAX_VALUE_INT32 2147483647

using ArgMaxV2Status = uint32_t;

#pragma pack(1)
struct ArgMaxV2OpArgs {
    uint64_t aSize;
    uint16_t cutASize;
    uint64_t rSize;
    uint16_t cutRSize;
    uint64_t nextASize;
    uint16_t cutNextASize;
    uint64_t realCoreNum;
    uint64_t blkFactor;
    uint64_t blkTailFactor;
    uint64_t blkFactor2nd;
    uint64_t blkTailFactor2nd;
    uint64_t blkNum2nd;
    uint64_t tilingMode;
    uint64_t aRaMode;
    uint16_t loopANum;
    uint16_t cutAPerLoop;
    uint8_t isRaSplit;
    uint16_t gatherBlockSize;
    uint64_t workSpaceSize;
    // 扩展字段
    uint64_t batch;
    uint64_t vocabSize;
    uint64_t dim;
    uint64_t keepdim;
    uint64_t strideBatch;
    uint64_t inputDtype;
    uint64_t outputDtype;
    uint64_t elementSize;
};
#pragma pack()

// 辅助函数
inline uint64_t CeilDiv(uint64_t a, uint64_t b) { return (b == 0) ? a : ((a + b - 1) / b); }
inline uint64_t CeilAlign(uint64_t a, uint64_t align) { return (a + align - 1) / align * align; }

inline ArgMaxV2Status ComputeGroupReduceTiling(
    uint64_t batch, uint64_t vocabSize, uint64_t inputDtype,
    uint64_t coreNum, uint64_t ubSize, uint64_t vRegSize,
    ArgMaxV2OpArgs& args)
{
    // 初始化
    for (size_t i = 0; i < sizeof(ArgMaxV2OpArgs); i++) {
        ((uint8_t*)&args)[i] = 0;
    }

    uint64_t eleLenInBytes = (inputDtype == ARG_MAX_V2_DTYPE_FP16 ||
                               inputDtype == ARG_MAX_V2_DTYPE_BF16) ? 2 : 4;
    uint64_t realEleLen = eleLenInBytes;
    if (inputDtype == ARG_MAX_V2_DTYPE_BF16) {
        realEleLen *= 2;  // sizeof(float)
    }

    args.batch = batch;
    args.vocabSize = vocabSize;
    args.strideBatch = vocabSize;
    args.inputDtype = inputDtype;
    args.elementSize = eleLenInBytes;
    args.dim = 1;
    args.tilingMode = TILING_KEY_GROUP_REDUCE;

    uint64_t aSize = batch;
    uint64_t rSize = vocabSize;
    uint64_t nextASize = 1;
    uint64_t allASize = aSize * nextASize;

    args.aSize = aSize;
    args.rSize = rSize;
    args.nextASize = nextASize;

    // elementPerBlock = BLOCK_SIZE / sizeof(T1) = 32 / 4 = 8 (BF16用float)
    uint64_t elementPerBlock = 32 / realEleLen;
    if (elementPerBlock == 0) elementPerBlock = 1;

    uint64_t nextAAlign = CeilDiv(nextASize, elementPerBlock) * elementPerBlock;
    uint64_t outAAlign = CeilDiv(allASize, elementPerBlock) * elementPerBlock;

    // realCoreNum
    uint64_t realCoreNum = coreNum;
    if (realCoreNum > rSize) realCoreNum = rSize;

    // blkFactor / blkTailFactor
    uint64_t blkFactor = rSize / realCoreNum;
    uint64_t blkTailFactor = rSize % realCoreNum;
    uint64_t maxBlkPerCore = (blkTailFactor == 0) ? blkFactor : blkFactor + 1;

    // isRaSplit 判断
    bool isRaSplit = (nextASize * realEleLen >= 128) || (blkFactor * realEleLen < 256);
    uint8_t isRaSplitVal = isRaSplit ? 1 : 0;

    uint16_t cutRSizeVal;
    uint16_t loopANumVal;
    uint16_t cutAPerLoopVal;
    uint16_t gatherBlockSizeVal;
    uint64_t workSpaceSizeVal;

    if (!isRaSplit) {
        // AR 分支
        uint64_t vlCnt = vRegSize / realEleLen;

        // workspace 计算
        workSpaceSizeVal = outAAlign * 2 * sizeof(int32_t) * coreNum;
        if (inputDtype == ARG_MAX_V2_DTYPE_INT64) workSpaceSizeVal *= 2;
        workSpaceSizeVal = CeilDiv(workSpaceSizeVal, 256) * 256;

        // fixedNeed: outAAlign * 2 * (eleLen + t2Size) + realCoreNum * outAAlign * t2Size + VL_SIZE
        uint64_t t2Size = sizeof(int32_t);
        uint64_t fixedNeed = outAAlign * 2 * (realEleLen + t2Size) + realCoreNum * outAAlign * t2Size + 256;

        // inQueueXNeed
        uint64_t inQueueXNeedForOne = (256 * allASize / realEleLen > realCoreNum * outAAlign) ?
                                       (256 * allASize / realEleLen) : (realCoreNum * outAAlign);
        if (inQueueXNeedForOne == 0) inQueueXNeedForOne = realCoreNum * outAAlign;
        uint64_t inQueueXNeed = inQueueXNeedForOne * 2 * realEleLen;

        // bf16 额外空间
        int bf16Multiplier = 1;
        if (inputDtype == ARG_MAX_V2_DTYPE_BF16) {
            fixedNeed += outAAlign * 2 * sizeof(float);
            bf16Multiplier = 2;
        }

        if (ubSize >= fixedNeed + inQueueXNeed * bf16Multiplier) {
            loopANumVal = 1;
            cutAPerLoopVal = static_cast<uint16_t>(aSize);

            uint64_t ubAvail = (ubSize - fixedNeed) / bf16Multiplier / 2;
            uint64_t cutRSize = ubAvail / (aSize * nextASize * realEleLen);
            if (cutRSize == 0) cutRSize = 1;
            cutRSize = (cutRSize <= vlCnt) ? cutRSize : (cutRSize / vlCnt * vlCnt);
            if (cutRSize > MAX_VALUE_UINT16) cutRSize = MAX_VALUE_UINT16;
            if (cutRSize > maxBlkPerCore) cutRSize = maxBlkPerCore;
            cutRSizeVal = static_cast<uint16_t>(cutRSize);
            gatherBlockSizeVal = static_cast<uint16_t>(nextASize);
        } else {
            isRaSplitVal = 1;
            goto ra_branch;
        }
    } else {
ra_branch:
        // RA 分支
        uint64_t gatherBlock = 128 / realEleLen;
        if (gatherBlock > nextASize) gatherBlock = nextASize;
        if (gatherBlock == 0) gatherBlock = 1;
        uint64_t gatherBlockAlign = CeilDiv(gatherBlock, elementPerBlock) * elementPerBlock;
        gatherBlockSizeVal = static_cast<uint16_t>(gatherBlockAlign);

        uint64_t t2Size = sizeof(int32_t);
        uint64_t fixedNeed = nextAAlign * 2 * (realEleLen + t2Size) + realCoreNum * gatherBlockAlign * t2Size + 256;

        int bf16Multiplier = 1;
        if (inputDtype == ARG_MAX_V2_DTYPE_BF16) {
            fixedNeed += nextAAlign * 2 * sizeof(float);
            bf16Multiplier = 2;
        }

        loopANumVal = static_cast<uint16_t>(aSize);
        cutAPerLoopVal = 1;

        uint64_t ubAvail = (ubSize - fixedNeed) / bf16Multiplier / 2;
        ubAvail = ubAvail / 32 * 32;
        uint64_t cutRSize = ubAvail / (nextASize * realEleLen);
        if (cutRSize == 0) cutRSize = 1;
        if (cutRSize > MAX_VALUE_UINT16) cutRSize = MAX_VALUE_UINT16;
        if (cutRSize > maxBlkPerCore) cutRSize = maxBlkPerCore;
        cutRSizeVal = static_cast<uint16_t>(cutRSize);

        uint64_t perCoreValueBytes = CeilDiv(nextASize * realEleLen, 128) * 128;
        uint64_t perCoreIndiceBytes = CeilDiv(nextASize * t2Size, 128) * 128;
        workSpaceSizeVal = aSize * realCoreNum * (perCoreValueBytes + perCoreIndiceBytes);
        workSpaceSizeVal = CeilDiv(workSpaceSizeVal, 256) * 256;
    }

    args.realCoreNum = realCoreNum;
    args.blkFactor = blkFactor;
    args.blkTailFactor = blkTailFactor;
    args.cutASize = static_cast<uint16_t>(aSize);
    args.cutRSize = cutRSizeVal;
    args.cutNextASize = static_cast<uint16_t>(nextASize);
    args.isRaSplit = isRaSplitVal;
    args.loopANum = loopANumVal;
    args.cutAPerLoop = cutAPerLoopVal;
    args.gatherBlockSize = gatherBlockSizeVal;
    args.workSpaceSize = workSpaceSizeVal;

    return ARG_MAX_V2_STATUS_OK;
}
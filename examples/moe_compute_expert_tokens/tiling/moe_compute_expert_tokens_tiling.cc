/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file moe_compute_expert_tokens_tiling.cc
 * \brief
 */
#include <cmath>
#include <stdio.h>
#include "moe_compute_expert_tokens_tiling.h"

using namespace std;
//using namespace ge;
//using namespace AscendC;

namespace TileOps {

static const size_t SHAPE_SIZE = 1;
static const int64_t ONCE_HANDLE_COUNT = 320;
static const int64_t ONCE_RPG_MAX_COUNT = 255;
static const int64_t SYS_WORKSPACE = 16 * 1024 * 1024;

static const int64_t E_BOUND_NUM = 256;
static const int64_t BSK_BOUND_NUM = 12000;
static const int64_t NET_E_BOUND_NUM = 8;
static const int64_t NET_BSK_BOUND_NUM = 65536;
static const int64_t EXTRA_WORKSAPCE = 32;
static const int64_t E_BOUND_NUM_UP_LIMIT = 2048;
static const int64_t BSK_BOUND_NUM_UP_LIMIT = std::pow(2, 24);

inline static int64_t CeilDiv(int64_t value, int64_t factor)
{
    int64_t valueNum = 0;
    if (factor == 0) {
        return value;
    }
    if (value % factor == 0) {
        valueNum = value / factor;
    } else {
        valueNum = value / factor + 1;
    }
    return valueNum;
}

inline static int64_t RoundUp(int64_t a, int64_t b)
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b;
}

inline static int64_t CalcWorkLocal(int64_t handleNum)
{
    int64_t elementsPerBlock = 32 / sizeof(float);
    int64_t elementsPerRepeat = 256 / sizeof(float);

    int64_t firstMaxRepeat = RoundUp(handleNum, elementsPerRepeat);
    int64_t iter1OutputCount = firstMaxRepeat * 2;
    int64_t iter2AlignStart = RoundUp(iter1OutputCount, elementsPerBlock) * elementsPerBlock;
    int64_t iter2OutputCount = RoundUp(iter1OutputCount, elementsPerRepeat) * 2;
    int64_t iter3AlignStart = RoundUp(iter2OutputCount, elementsPerBlock) * elementsPerBlock;
    int64_t iter3OutputCount = RoundUp(iter2OutputCount, elementsPerRepeat) * 2;

    int64_t iter3AlignEnd = RoundUp(iter3OutputCount, elementsPerBlock) * elementsPerBlock;
    int64_t finalWorkLocalNeedSize = iter2AlignStart + iter3AlignStart + iter3AlignEnd;
    return finalWorkLocalNeedSize;
}

//inline static uint32_t MoeComputeExpertTokensSetTilingData(
//    gert::TilingContext* context, MoeComputeExpertTokensTilingData& tilingData)
//{
//    if (tilingData.GetDataSize() > context->GetRawTilingData()->GetCapacity()) {
//        return 1;
//    }
//    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
//    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
//    return 0;
//}

//static bool CheckParamsShape(const gert::TilingContext* context)
//{
//  auto sortedExpertShapePtr = context->GetInputShape(0);
//  //OPS_LOG_E_IF_NULL(context, sortedExpertShapePtr, return false);
//  auto sortedExpertShape = sortedExpertShapePtr->GetStorageShape();
//
//  auto outShapePtr = context->GetOutputShape(0);
//  //OPS_LOG_E_IF_NULL(context, outShapePtr, return false);
//  auto outShape = outShapePtr->GetStorageShape();
//
//  auto sortedExpertTypePtr = context->GetInputDesc(0);
//  //OPS_LOG_E_IF_NULL(context, sortedExpertTypePtr, return false);
//  auto sortedExpertType = sortedExpertTypePtr->GetDataType();
//  int32_t dtypeSize = ge::GetSizeByDataType(sortedExpertType);
//
//  auto attrs = context->GetAttrs();
//  auto numOfExpert = *(attrs->GetAttrPointer<int32_t>(0));
//
////  OPS_CHECK(sortedExpertShape.GetDimNum() != SHAPE_SIZE,
////                  OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
////                                                  "the sorted_expert of input should be 1D tensor."),
////                  return false);
////
////  OPS_CHECK(outShape.GetDimNum() != SHAPE_SIZE,
////                  OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
////                                                  "the output should be 1D tensor."),
////                  return false);
////
////  OPS_CHECK(sortedExpertType != ge::DT_INT32 || dtypeSize != 4,
////                  OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
////                                                  "the sorted_expert of input type should be INT32."),
////                  return false);
////
////  OPS_CHECK(numOfExpert == 0,
////                  OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
////                                                  "the numOfExpert of attr should not be 0."),
////                  return false);
//
//  return true;
//}

static inline void PrintTilingData(MoeComputeExpertTokensTilingData &tilingData)
{
    printf("[MoeComputeExpertTokens] [totalCoreNum]: %ld\n", tilingData.totalCoreNum);
    printf("[MoeComputeExpertTokens] [usedCoreNumBefore]: %ld\n", tilingData.usedCoreNumBefore);
    printf("[MoeComputeExpertTokens] [usedCoreNumBefore3]: %ld\n", tilingData.usedCoreNumBefore3);
    printf("[MoeComputeExpertTokens] [usedCoreNumAfter]: %ld\n", tilingData.usedCoreNumAfter);
    printf("[MoeComputeExpertTokens] [ubSize]: %ld\n", tilingData.ubSize);
    printf("[MoeComputeExpertTokens] [workLocalNeedSize]: %ld\n", tilingData.workLocalNeedSize);
    printf("[MoeComputeExpertTokens] [sortedExpertNum]: %ld\n", tilingData.sortedExpertNum);
    printf("[MoeComputeExpertTokens] [normalCoreHandleNumBefore]: %ld\n", tilingData.normalCoreHandleNumBefore);
    printf("[MoeComputeExpertTokens] [normalCoreLoopNumBefore]: %ld\n", tilingData.normalCoreLoopNumBefore);
    printf("[MoeComputeExpertTokens] [normalCoreHandleNumPerLoopBefore]: %ld\n", tilingData.normalCoreHandleNumPerLoopBefore);
    printf("[MoeComputeExpertTokens] [normalCoreHandleNumTailLoopBefore]: %ld\n", tilingData.normalCoreHandleNumTailLoopBefore);
    printf("[MoeComputeExpertTokens] [tailCoreHandleNumBefore]: %ld\n", tilingData.tailCoreHandleNumBefore);
    printf("[MoeComputeExpertTokens] [tailCoreLoopNumBefore]: %ld\n", tilingData.tailCoreLoopNumBefore);
    printf("[MoeComputeExpertTokens] [tailCoreHandleNumPerLoopBefore]: %ld\n", tilingData.tailCoreHandleNumPerLoopBefore);
    printf("[MoeComputeExpertTokens] [tailCoreHandleNumTailLoopBefore]: %ld\n", tilingData.tailCoreHandleNumTailLoopBefore);
    printf("[MoeComputeExpertTokens] [numOfExpert]: %ld\n", tilingData.numOfExpert);
    printf("[MoeComputeExpertTokens] [normalCoreHandleNumAfter]: %ld\n", tilingData.normalCoreHandleNumAfter);
    printf("[MoeComputeExpertTokens] [normalCoreLoopNumAfter]: %ld\n", tilingData.normalCoreLoopNumAfter);
    printf("[MoeComputeExpertTokens] [normalCoreHandleNumPerLoopAfter]: %ld\n", tilingData.normalCoreHandleNumPerLoopAfter);
    printf("[MoeComputeExpertTokens] [normalCoreHandleNumTailLoopAfter]: %ld\n", tilingData.normalCoreHandleNumTailLoopAfter);
    printf("[MoeComputeExpertTokens] [tailCoreHandleNumAfter]: %ld\n", tilingData.tailCoreHandleNumAfter);
    printf("[MoeComputeExpertTokens] [tailCoreLoopNumAfter]: %ld\n", tilingData.tailCoreLoopNumAfter);
    printf("[MoeComputeExpertTokens] [tailCoreHandleNumPerLoopAfter]: %ld\n", tilingData.tailCoreHandleNumPerLoopAfter);
    printf("[MoeComputeExpertTokens] [tailCoreHandleNumTailLoopAfter]: %ld\n", tilingData.tailCoreHandleNumTailLoopAfter);
    printf("[MoeComputeExpertTokens] [handleNumPerCoreBefore]: %ld\n", tilingData.handleNumPerCoreBefore);
    printf("[MoeComputeExpertTokens] [handleNumTailCoreBefore]: %ld\n", tilingData.handleNumTailCoreBefore);
    printf("[MoeComputeExpertTokens] [loopCountBefore]: %ld\n", tilingData.loopCountBefore);
    printf("[MoeComputeExpertTokens] [loopCountTailBefore]: %ld\n", tilingData.loopCountTailBefore);
    printf("[MoeComputeExpertTokens] [handleNumPerLoopBefore]: %ld\n", tilingData.handleNumPerLoopBefore);
    printf("[MoeComputeExpertTokens] [handleNumTailCorePerLoopBefore]: %ld\n", tilingData.handleNumTailCorePerLoopBefore);
    printf("[MoeComputeExpertTokens] [handleExpertNumLoopCount]: %ld\n", tilingData.handleExpertNumLoopCount);
    printf("[MoeComputeExpertTokens] [handleExpertNumMainCorePerLoop]: %ld\n", tilingData.handleExpertNumMainCorePerLoop);
    printf("[MoeComputeExpertTokens] [handleExpertNumTailCorePerLoop]: %ld\n", tilingData.handleExpertNumTailCorePerLoop);
    printf("[MoeComputeExpertTokens] [handleNumTailCoreMainLoop]: %ld\n", tilingData.handleNumTailCoreMainLoop);
    printf("[MoeComputeExpertTokens] [loopCountTailCoreMainLoop]: %ld\n", tilingData.loopCountTailCoreMainLoop);
    printf("[MoeComputeExpertTokens] [handleNumTailCoreTailLoop]: %ld\n", tilingData.handleNumTailCoreTailLoop);
    printf("[MoeComputeExpertTokens] [loopCountTailCoreTailLoop]: %ld\n", tilingData.loopCountTailCoreTailLoop);
    printf("[MoeComputeExpertTokens] [userWorkspaceSize]: %ld\n", tilingData.userWorkspaceSize);
    printf("[MoeComputeExpertTokens] [tilingKey]: %ld\n", tilingData.tilingKey);
}

static inline uint32_t CalcNumOfExpertTiling(MoeComputeExpertTokensTilingData& tilingData)
{
//    OPS_LOG_D(context->GetNodeName(), "TilingComputeExpertTokens Enter CalcNumOfExpertTiling.");
    
    int64_t normalCoreHandleNumAfter = (tilingData.numOfExpert + tilingData.totalCoreNum - 1) / tilingData.totalCoreNum;
    int64_t usedCoreNumAfter = min(RoundUp(tilingData.numOfExpert, normalCoreHandleNumAfter), tilingData.totalCoreNum);
    int64_t tailCoreHandleNumAfter = tilingData.numOfExpert - (usedCoreNumAfter - 1) * normalCoreHandleNumAfter;

    int64_t normalCoreHandleNumPerLoopAfter = (normalCoreHandleNumAfter > ONCE_RPG_MAX_COUNT) ? ONCE_RPG_MAX_COUNT : normalCoreHandleNumAfter;
    int64_t normalCoreLoopNumAfter =  CeilDiv(normalCoreHandleNumAfter, normalCoreHandleNumPerLoopAfter);
    int64_t normalCoreHandleNumTailLoopAfter = normalCoreHandleNumAfter - (normalCoreLoopNumAfter - 1) * normalCoreHandleNumPerLoopAfter;

    int64_t tailCoreHandleNumPerLoopAfter = (tailCoreHandleNumAfter > ONCE_RPG_MAX_COUNT) ? ONCE_RPG_MAX_COUNT : tailCoreHandleNumAfter;
    int64_t tailCoreLoopNumAfter =  CeilDiv(tailCoreHandleNumAfter, tailCoreHandleNumPerLoopAfter);
    int64_t tailCoreHandleNumTailLoopAfter = tailCoreHandleNumAfter  - (tailCoreLoopNumAfter - 1) * tailCoreHandleNumPerLoopAfter;

    tilingData.normalCoreHandleNumAfter = (normalCoreHandleNumAfter);
    tilingData.normalCoreLoopNumAfter = (normalCoreLoopNumAfter);
    tilingData.normalCoreHandleNumPerLoopAfter = (normalCoreHandleNumPerLoopAfter);
    tilingData.normalCoreHandleNumTailLoopAfter = (normalCoreHandleNumTailLoopAfter);

    tilingData.tailCoreHandleNumAfter = (tailCoreHandleNumAfter);
    tilingData.tailCoreLoopNumAfter = (tailCoreLoopNumAfter);
    tilingData.tailCoreHandleNumPerLoopAfter = (tailCoreHandleNumPerLoopAfter);
    tilingData.tailCoreHandleNumTailLoopAfter = (tailCoreHandleNumTailLoopAfter);
    tilingData.usedCoreNumAfter = (usedCoreNumAfter);

    return 0;
}

static inline uint32_t CalcSortedExpertTiling(MoeComputeExpertTokensTilingData& tilingData)
{
//    OPS_LOG_D(context->GetNodeName(), "TilingComputeExpertTokens Enter CalcSortedExpertTiling.");

    int64_t normalCoreHandleNumBefore = (tilingData.sortedExpertNum + tilingData.totalCoreNum - 1) / tilingData.totalCoreNum;
    int64_t usedCoreNumBefore = min(RoundUp(tilingData.sortedExpertNum, normalCoreHandleNumBefore), tilingData.totalCoreNum);
    int64_t tailCoreHandleNumBefore = tilingData.sortedExpertNum - (usedCoreNumBefore - 1) * normalCoreHandleNumBefore;

    int64_t normalCoreHandleNumPerLoopBefore = (normalCoreHandleNumBefore > ONCE_HANDLE_COUNT) ? ONCE_HANDLE_COUNT : normalCoreHandleNumBefore;
    int64_t normalCoreLoopNumBefore =  CeilDiv(normalCoreHandleNumBefore, normalCoreHandleNumPerLoopBefore);
    int64_t normalCoreHandleNumTailLoopBefore = normalCoreHandleNumBefore - (normalCoreLoopNumBefore - 1) * normalCoreHandleNumPerLoopBefore;

    int64_t tailCoreHandleNumPerLoopBefore = (tailCoreHandleNumBefore > ONCE_HANDLE_COUNT) ? ONCE_HANDLE_COUNT : tailCoreHandleNumBefore;
    int64_t tailCoreLoopNumBefore =  CeilDiv(tailCoreHandleNumBefore, tailCoreHandleNumPerLoopBefore);
    int64_t tailCoreHandleNumTailLoopBefore = tailCoreHandleNumBefore  - (tailCoreLoopNumBefore - 1) * tailCoreHandleNumPerLoopBefore;

    tilingData.normalCoreHandleNumBefore = (normalCoreHandleNumBefore);
    tilingData.normalCoreLoopNumBefore = (normalCoreLoopNumBefore);
    tilingData.normalCoreHandleNumPerLoopBefore = (normalCoreHandleNumPerLoopBefore);
    tilingData.normalCoreHandleNumTailLoopBefore = (normalCoreHandleNumTailLoopBefore);

    tilingData.tailCoreHandleNumBefore = (tailCoreHandleNumBefore);
    tilingData.tailCoreLoopNumBefore = (tailCoreLoopNumBefore);
    tilingData.tailCoreHandleNumPerLoopBefore = (tailCoreHandleNumPerLoopBefore);
    tilingData.tailCoreHandleNumTailLoopBefore = (tailCoreHandleNumTailLoopBefore);
    tilingData.usedCoreNumBefore = (usedCoreNumBefore);

    return 0;
}

static inline uint32_t CalcTemplate3ParamTiling(MoeComputeExpertTokensTilingData& tilingData)
{
//    OPS_LOG_D(context->GetNodeName(), "TilingComputeExpertTokens Enter CalcTemplate3ParamTiling.");

    int64_t handleNumPerCoreBefore = CeilDiv(CeilDiv(tilingData.sortedExpertNum, tilingData.totalCoreNum), ONCE_HANDLE_COUNT) * ONCE_HANDLE_COUNT;
    int64_t loopCountBefore = CeilDiv(handleNumPerCoreBefore, ONCE_HANDLE_COUNT);
    int64_t handleNumPerLoopBefore = ONCE_HANDLE_COUNT; 
    int64_t usedCoreNumBefore3 = min(RoundUp(tilingData.sortedExpertNum, handleNumPerCoreBefore), tilingData.totalCoreNum);
    int64_t handleNumTailCoreBefore = tilingData.sortedExpertNum - (usedCoreNumBefore3 - 1) * handleNumPerCoreBefore;
    int64_t loopCountTailBefore = 1;
    int64_t handleNumTailCorePerLoopBefore = handleNumTailCoreBefore;
    
    int64_t handleNumTailCoreMainLoop = (handleNumTailCoreBefore > ONCE_HANDLE_COUNT) ? ONCE_HANDLE_COUNT : handleNumTailCoreBefore;
    int64_t loopCountTailCoreMainLoop = (handleNumTailCoreBefore > ONCE_HANDLE_COUNT)? handleNumTailCoreBefore / ONCE_HANDLE_COUNT: 1;
    int64_t handleNumTailCoreTailLoop = handleNumTailCoreBefore - loopCountTailCoreMainLoop * handleNumTailCoreMainLoop;
    int64_t loopCountTailCoreTailLoop = handleNumTailCoreTailLoop == 0 ? 0: 1;
    int64_t handleExpertNumMainCorePerLoop = (tilingData.numOfExpert >= E_BOUND_NUM) ? E_BOUND_NUM : tilingData.numOfExpert;
    int64_t handleExpertNumLoopCount = CeilDiv(tilingData.numOfExpert, E_BOUND_NUM);
    int64_t handleExpertNumTailCorePerLoop = tilingData.numOfExpert - (handleExpertNumLoopCount - 1) * handleExpertNumMainCorePerLoop;

    tilingData.handleNumPerCoreBefore = (handleNumPerCoreBefore);
    tilingData.handleNumTailCoreBefore = (handleNumTailCoreBefore);
    tilingData.loopCountBefore = (loopCountBefore);
    tilingData.loopCountTailBefore = (loopCountTailBefore);
    tilingData.handleNumPerLoopBefore = (handleNumPerLoopBefore);
    tilingData.handleNumTailCorePerLoopBefore = (handleNumTailCorePerLoopBefore);

    tilingData.handleNumTailCoreMainLoop = (handleNumTailCoreMainLoop);
    tilingData.loopCountTailCoreMainLoop = (loopCountTailCoreMainLoop);
    tilingData.handleNumTailCoreTailLoop = (handleNumTailCoreTailLoop);
    tilingData.loopCountTailCoreTailLoop = (loopCountTailCoreTailLoop);
    tilingData.handleExpertNumMainCorePerLoop = (handleExpertNumMainCorePerLoop);
    tilingData.handleExpertNumLoopCount = (handleExpertNumLoopCount);
    tilingData.handleExpertNumTailCorePerLoop = (handleExpertNumTailCorePerLoop);
    tilingData.usedCoreNumBefore3 = (usedCoreNumBefore3);

    return 0;
}

uint32_t Tiling4MoeComputeExpertTokens(std::vector<int64_t> inShape,
                                       int32_t numOfExpert,
                                       MoeComputeExpertTokensTilingData &tilingData,
                                       uint32_t tileCount)
{
//    OPS_LOG_D(context->GetNodeName(), "[MoeComputeExpertTokens] Tiling4MoeComputeExpertTokens running begin");
//    OPS_CHECK(!CheckParamsShape(context),
//                    OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
//                    "Tiling4MoeComputeExpertTokens check shape fail."),
//                    return ge::GRAPH_FAILED);
    
    //auto platformInfo = context->GetPlatformInfo();
    //OPS_LOG_E_IF_NULL(context, platformInfo, return ge::GRAPH_FAILED);
    //auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    //const int64_t totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    const int64_t totalCoreNum = tileCount;
//    OPS_CHECK((totalCoreNum <= 0),
//                    OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
//                    "TilingPrepare4MoeComputeExpertTokens fail to get core num."),
//                    return ge::GRAPH_FAILED);
    
//    uint64_t ubSizePlatForm;
//    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
//    ubSizePlatForm = static_cast<int64_t>(ubSizePlatForm);
//    OPS_CHECK((ubSizePlatForm <= 0),
//                    OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
//                    "TilingPrepare4MoeComputeExpertTokens fail to get ub size."),
//                    return ge::GRAPH_FAILED);

    // 实例化对象op
    //MoeComputeExpertTokensTilingData tilingData;

    // 设置totalCoreNum
    tilingData.totalCoreNum = totalCoreNum;

    // 设置总ubsize
    int64_t ubSize = 192 * 1024;;
    tilingData.ubSize = (ubSize);

    // 获取sortedExpert的维度
//    auto sortedExpertInput = context->GetInputTensor(0);
    //OPS_LOG_E_IF_NULL(context, sortedExpertInput, return ge::GRAPH_FAILED);
    auto sortedExpertInputShape = inShape;
//    OPS_CHECK(sortedExpertInputShape.GetDimNum() != 1,
//                    OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
//                    "DimNum of sorted expert should be 1D, please check."),
//                    return ge::GRAPH_FAILED);

    tilingData.sortedExpertNum = (sortedExpertInputShape[0]);
//    OPS_CHECK(tilingData.get_sortedExpertNum() > BSK_BOUND_NUM_UP_LIMIT,
//                    OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
//                    "Number of sorted expert should not larger than 2**24, please check."),
//                    return ge::GRAPH_FAILED);

    // 获取numExpert的输入数据的属性
//    auto attrs = context->GetAttrs();
    //OPS_LOG_E_IF_NULL(context, attrs, return ge::GRAPH_FAILED);
//    const int32_t* numOfExpertPtr = attrs->GetAttrPointer<int32_t>(0);
    //OPS_LOG_E_IF_NULL(context, numOfExpertPtr, return ge::GRAPH_FAILED);
//    const int32_t numOfExpert = *numOfExpertPtr;
    tilingData.numOfExpert = (numOfExpert);
//    OPS_CHECK(tilingData.get_numOfExpert() > E_BOUND_NUM_UP_LIMIT,
//                    OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
//                    "Number of expert should not larger than 2048, please check."),
//                    return ge::GRAPH_FAILED);

    // 设置syncAll之前before模板3的参数
    if(CalcTemplate3ParamTiling(tilingData) != 0) {
        return 1;
    }

    // 设置syncAll之前的参数设置
    if(CalcSortedExpertTiling(tilingData) != 0) {
        return 1;
    }
//    OPS_CHECK(CalcSortedExpertTiling(context, tilingData) != ge::GRAPH_SUCCESS,
//                    OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
//                    "CalcSortedExpertTiling fail."),
//                    return ge::GRAPH_FAILED);

    // 设置syncAll之后的参数设置
    if(CalcNumOfExpertTiling(tilingData) != 0) {
        return 1;
    }
//    OPS_CHECK(CalcNumOfExpertTiling(context, tilingData) != ge::GRAPH_SUCCESS,
//                    OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
//                    "CalcNumOfExpertTiling fail."),
//                    return ge::GRAPH_FAILED);

    // 设置tilingKey
    bool isSortedExpertOverBound = (tilingData.sortedExpertNum > BSK_BOUND_NUM);
    bool isNumOfExpertOverBound = (tilingData.numOfExpert > E_BOUND_NUM);
    if (!isSortedExpertOverBound && !isNumOfExpertOverBound) {
        tilingData.tilingKey = (COM_SCENE_FLAG_1);
    } else if (isSortedExpertOverBound && !isNumOfExpertOverBound) {
        tilingData.tilingKey = (COM_SCENE_FLAG_2);
    } else {
        tilingData.tilingKey = (COM_SCENE_FLAG_3);
    }

    // 特殊网络case场景
    bool isNetScene = (tilingData.sortedExpertNum == NET_BSK_BOUND_NUM) &&
                      (tilingData.numOfExpert == NET_E_BOUND_NUM);
    if (isNetScene) {
        tilingData.tilingKey = (COM_SCENE_FLAG_1);
    }

     // 计算workLocal使用空间
    int64_t handleNum = tilingData.normalCoreHandleNumBefore;
    int64_t workLocalNeedSize = CalcWorkLocal(handleNum);
    tilingData.workLocalNeedSize = (workLocalNeedSize);

    // 设置workspace
    size_t userSize = tilingData.numOfExpert * tilingData.totalCoreNum * sizeof(int32_t);
    size_t sysWorkspaceSize = SYS_WORKSPACE;
//    size_t* userWorkspaceSize = context->GetWorkspaceSizes(1);
//    OPS_LOG_E_IF_NULL(context, userWorkspaceSize, return ge::GRAPH_FAILED);
//    userWorkspaceSize[0] = userSize + sysWorkspaceSize;
    tilingData.userWorkspaceSize = userSize + sysWorkspaceSize;

//    OPS_CHECK(MoeComputeExpertTokensSetTilingData(context, tilingData) != ge::GRAPH_SUCCESS,
//                    OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
//                    "MoeComputeExpertTokensSetTilingData set tiling data fail."),
//                    return ge::GRAPH_FAILED);
    
//    context->SetBlockDim(tilingData.totalCoreNum());
//    context->SetTilingKey(tilingData.tilingKey());

//    PrintTilingData(tilingData);

    return 0;
}

//ASCENDC_EXTERN_C uint32_t TilingPrepareForMoeComputeExpertTokens(gert::TilingParseContext* context)
//{
//    return 0;
//}

//IMPL_OP_OPTILING(MoeComputeExpertTokens)
//    .Tiling(Tiling4MoeComputeExpertTokens)
//    .TilingParse<MoeComputeExpertTokensCompileInfo>(TilingPrepareForMoeComputeExpertTokens);

}  // namespace TileOps

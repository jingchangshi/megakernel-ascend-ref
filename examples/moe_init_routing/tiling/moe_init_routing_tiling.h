/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ASCEND_OP_MOE_INIT_ROUTING_TILING_H
#define ASCEND_OP_MOE_INIT_ROUTING_TILING_H

#include <iostream>
#include <vector>
#ifndef __CCE_AICORE__
#include "bfloat16.h"
#endif

namespace TileOps {
// constexpr int64_t NUM_TWO = 2;
// constexpr int64_t NUM_THREE = 3;
// constexpr int64_t SORT32_ALIGN_ELEMENT = 32;


const static int64_t SPLIT_N = 0;
const static int64_t SPLIT_K = 1;
const static int64_t SPLIT_ACTIVATE_ROW = 2;
const static int64_t NUM_TWO = 2;
const static int64_t NUM_THREE = 3;
const static int64_t NUM_FOUR = 4;
const static int64_t MRG_LIST_NUM = 4;
const static int64_t SORT32_ALIGN_ELEMENT = 32;
const static int64_t ONE_BLOCK_BYTE = 32;
const static size_t DIM_ONE = 1;
const static size_t DIM_TWO = 2;
const static int32_t SIZE_16 = 16;
const static int32_t SIZE_31 = 31;
const static int32_t LENGTH_1024 = 1024;
const static int64_t MAX_COLS_ONE_LOOP = 16376;
const static int64_t ASSIST_NUM = 256;
const static int64_t SPLIT_K_THRESHOLD = 512;
const static int64_t KV_FACTOR = 2;
const static int64_t ONE_CORE_SORT_BUFFER = 6;

constexpr int32_t OutputNum = 3;

#pragma pack(1)
struct GatherOutComputeTilingData {
    int64_t needCoreNum = 0;
    int64_t activateRows = 0;
    int64_t perCoreRows = 0;
    int64_t perCoreK = 0;
    int64_t perCorePerLoopK = 0;
    int64_t perCoreLastLoopK = 0;
    int64_t perCorePerLoopRows = 0;
    int64_t perCoreLastLoopRows = 0;
    int64_t lastCoreRows = 0;
    int64_t lastCoreK = 0;
    int64_t lastCorePerLoopK = 0;
    int64_t lastCoreLastLoopK = 0;
    int64_t lastCorePerLoopRows = 0;
    int64_t lastCoreLastLoopRows = 0;
    int64_t maxColsOneLoop = 0;
    int64_t splitFlag = 0;
};
#pragma pack()

#pragma pack(1)
struct SortOutComputeTilingData {
    int64_t oneLoopMaxElements = 0;
};
#pragma pack()

#pragma pack(1)
struct VMSMiddleComputeTilingData {
    int64_t needCoreNum = 0;
};
#pragma pack()

#pragma pack(1)
struct VBSComputeTilingData {
    int64_t needCoreNum = 0;
    int64_t perCoreElements = 0;
    int64_t perCoreLoops = 0;
    int64_t perCorePerLoopElements = 0;
    int64_t perCoreLastLoopElements = 0;
    int64_t lastCoreElements = 0;
    int64_t lastCoreLoops = 0;
    int64_t lastCorePerLoopElements = 0;
    int64_t lastCoreLastLoopElements = 0;
    int64_t oneLoopMaxElements = 0;
};
#pragma pack()

#pragma pack(1)
struct MoeInitRoutingTilingData {
    void* x;
    void* rowIdx;
    void* expertIdx;
    void* expandedX;
    void* expandedRowIdx;
    void* expandedExpertIdx;
    void* workspace;
    void* assist;

    int64_t coreNum = 0;
    int64_t n = 0;
    int64_t cols = 0;
    int64_t k = 0;
    VBSComputeTilingData vbsComputeParamsOp;
    VMSMiddleComputeTilingData vmsMiddleComputeParamsOp;
    SortOutComputeTilingData sortOutComputeParamsOp;
    GatherOutComputeTilingData srcToDstComputeParamsOp;
    GatherOutComputeTilingData gatherOutComputeParamsOp;
    int64_t tilingkey = 0;
};
#pragma pack()

#ifndef __CCE_AICORE__
#include "bfloat16.h"
#define DTYPE_X op::bfloat16
#else
#define DTYPE_X bfloat16_t
#endif

const std::vector<uint32_t> assist = {
    0,  0, 0, 0, 0, 0, 0, 0, 1,  0, 0, 0, 0, 0, 0, 0, 2,  0, 0, 0, 0, 0, 0, 0, 3,  0, 0, 0, 0, 0, 0, 0,
    4,  0, 0, 0, 0, 0, 0, 0, 5,  0, 0, 0, 0, 0, 0, 0, 6,  0, 0, 0, 0, 0, 0, 0, 7,  0, 0, 0, 0, 0, 0, 0,
    8,  0, 0, 0, 0, 0, 0, 0, 9,  0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 11, 0, 0, 0, 0, 0, 0, 0,
    12, 0, 0, 0, 0, 0, 0, 0, 13, 0, 0, 0, 0, 0, 0, 0, 14, 0, 0, 0, 0, 0, 0, 0, 15, 0, 0, 0, 0, 0, 0, 0,
    16, 0, 0, 0, 0, 0, 0, 0, 17, 0, 0, 0, 0, 0, 0, 0, 18, 0, 0, 0, 0, 0, 0, 0, 19, 0, 0, 0, 0, 0, 0, 0,
    20, 0, 0, 0, 0, 0, 0, 0, 21, 0, 0, 0, 0, 0, 0, 0, 22, 0, 0, 0, 0, 0, 0, 0, 23, 0, 0, 0, 0, 0, 0, 0,
    24, 0, 0, 0, 0, 0, 0, 0, 25, 0, 0, 0, 0, 0, 0, 0, 26, 0, 0, 0, 0, 0, 0, 0, 27, 0, 0, 0, 0, 0, 0, 0,
    28, 0, 0, 0, 0, 0, 0, 0, 29, 0, 0, 0, 0, 0, 0, 0, 30, 0, 0, 0, 0, 0, 0, 0, 31, 0, 0, 0, 0, 0, 0, 0
};

inline void print_tiling(const MoeInitRoutingTilingData *tilingPrint)
{
    std::cout << "coreNum " << tilingPrint->coreNum << std::endl;
    std::cout << "n " <<  tilingPrint->n << std::endl;
    std::cout << "k " << tilingPrint->k << std::endl;
    std::cout << "cols " << tilingPrint->cols << std::endl;

    // VBSComputeTilingData
    std::cout << "bsComputeParamsOp.needCoreNum " << tilingPrint->vbsComputeParamsOp.needCoreNum << std::endl;
    std::cout << "bsComputeParamsOp.perCoreElements " << tilingPrint->vbsComputeParamsOp.perCoreElements << std::endl;
    std::cout << "bsComputeParamsOp.perCoreLoops " << tilingPrint->vbsComputeParamsOp.perCoreLoops << std::endl;
    std::cout << "bsComputeParamsOp.perCorePerLoopElements " << tilingPrint->vbsComputeParamsOp.perCorePerLoopElements << std::endl;
    std::cout << "bsComputeParamsOp.perCoreLastLoopElements " << tilingPrint->vbsComputeParamsOp.perCoreLastLoopElements << std::endl;
    std::cout << "bsComputeParamsOp.lastCoreElements " << tilingPrint->vbsComputeParamsOp.lastCoreElements << std::endl;
    std::cout << "bsComputeParamsOp.lastCoreLoops " << tilingPrint->vbsComputeParamsOp.lastCoreLoops << std::endl;
    std::cout << "bsComputeParamsOp.lastCorePerLoopElements " << tilingPrint->vbsComputeParamsOp.lastCorePerLoopElements << std::endl;
    std::cout << "bsComputeParamsOp.lastCoreLastLoopElements " << tilingPrint->vbsComputeParamsOp.lastCoreLastLoopElements << std::endl;
    std::cout << "bsComputeParamsOp.oneLoopMaxElements " << tilingPrint->vbsComputeParamsOp.oneLoopMaxElements << std::endl;
    
    // VMSMiddleComputeTilingData
    std::cout << "vmsMiddleComputeParamsOp.needCoreNum " << tilingPrint->vmsMiddleComputeParamsOp.needCoreNum << std::endl;
    
    // SortOutComputeTilingData
    std::cout << "sortOutComputeParamsOp.oneLoopMaxElements " << tilingPrint->sortOutComputeParamsOp.oneLoopMaxElements << std::endl;
    
    // srcToDstComputeParamsOp
    std::cout << "srcToDstComputeParamsOp.needCoreNum " << tilingPrint->srcToDstComputeParamsOp.needCoreNum << std::endl;
    std::cout << "srcToDstComputeParamsOp.activateRows " << tilingPrint->srcToDstComputeParamsOp.activateRows << std::endl;
    std::cout << "srcToDstComputeParamsOp.perCoreRows " << tilingPrint->srcToDstComputeParamsOp.perCoreRows << std::endl;
    std::cout << "srcToDstComputeParamsOp.perCoreK " << tilingPrint->srcToDstComputeParamsOp.perCoreK << std::endl;
    std::cout << "srcToDstComputeParamsOp.perCorePerLoopK " << tilingPrint->srcToDstComputeParamsOp.perCorePerLoopK << std::endl;
    std::cout << "srcToDstComputeParamsOp.perCoreLastLoopK " << tilingPrint->srcToDstComputeParamsOp.perCoreLastLoopK << std::endl;
    std::cout << "srcToDstComputeParamsOp.perCorePerLoopRows " << tilingPrint->srcToDstComputeParamsOp.perCorePerLoopRows << std::endl;
    std::cout << "srcToDstComputeParamsOp.perCoreLastLoopRows " << tilingPrint->srcToDstComputeParamsOp.perCoreLastLoopRows << std::endl;
    std::cout << "srcToDstComputeParamsOp.lastCoreRows " << tilingPrint->srcToDstComputeParamsOp.lastCoreRows << std::endl;
    std::cout << "srcToDstComputeParamsOp.lastCoreK " << tilingPrint->srcToDstComputeParamsOp.lastCoreK << std::endl;
    std::cout << "srcToDstComputeParamsOp.lastCorePerLoopK " << tilingPrint->srcToDstComputeParamsOp.lastCorePerLoopK << std::endl;
    std::cout << "srcToDstComputeParamsOp.lastCoreLastLoopK " << tilingPrint->srcToDstComputeParamsOp.lastCoreLastLoopK << std::endl;
    std::cout << "srcToDstComputeParamsOp.lastCorePerLoopRows " << tilingPrint->srcToDstComputeParamsOp.lastCorePerLoopRows << std::endl;
    std::cout << "srcToDstComputeParamsOp.lastCoreLastLoopRows " << tilingPrint->srcToDstComputeParamsOp.lastCoreLastLoopRows << std::endl;
    std::cout << "srcToDstComputeParamsOp.maxColsOneLoop " << tilingPrint->srcToDstComputeParamsOp.maxColsOneLoop << std::endl;
    std::cout << "srcToDstComputeParamsOp.splitFlag " << tilingPrint->srcToDstComputeParamsOp.splitFlag << std::endl;
    
    // gatherOutComputeParamsOp
    std::cout << "gatherOutComputeParamsOp.needCoreNum " << tilingPrint->gatherOutComputeParamsOp.needCoreNum << std::endl;
    std::cout << "gatherOutComputeParamsOp.activateRows " << tilingPrint->gatherOutComputeParamsOp.activateRows << std::endl;
    std::cout << "gatherOutComputeParamsOp.perCoreRows " << tilingPrint->gatherOutComputeParamsOp.perCoreRows << std::endl;
    std::cout << "gatherOutComputeParamsOp.perCoreK " << tilingPrint->gatherOutComputeParamsOp.perCoreK << std::endl;
    std::cout << "gatherOutComputeParamsOp.perCorePerLoopK " << tilingPrint->gatherOutComputeParamsOp.perCorePerLoopK << std::endl;
    std::cout << "gatherOutComputeParamsOp.perCoreLastLoopK " << tilingPrint->gatherOutComputeParamsOp.perCoreLastLoopK << std::endl;
    std::cout << "gatherOutComputeParamsOp.perCorePerLoopRows " << tilingPrint->gatherOutComputeParamsOp.perCorePerLoopRows << std::endl;
    std::cout << "gatherOutComputeParamsOp.perCoreLastLoopRows " << tilingPrint->gatherOutComputeParamsOp.perCoreLastLoopRows << std::endl;
    std::cout << "gatherOutComputeParamsOp.lastCoreRows " << tilingPrint->gatherOutComputeParamsOp.lastCoreRows << std::endl;
    std::cout << "gatherOutComputeParamsOp.lastCoreK " << tilingPrint->gatherOutComputeParamsOp.lastCoreK << std::endl;
    std::cout << "gatherOutComputeParamsOp.lastCorePerLoopK " << tilingPrint->gatherOutComputeParamsOp.lastCorePerLoopK << std::endl;
    std::cout << "gatherOutComputeParamsOp.lastCoreLastLoopK " << tilingPrint->gatherOutComputeParamsOp.lastCoreLastLoopK << std::endl;
    std::cout << "gatherOutComputeParamsOp.lastCorePerLoopRows " << tilingPrint->gatherOutComputeParamsOp.lastCorePerLoopRows << std::endl;
    std::cout << "gatherOutComputeParamsOp.lastCoreLastLoopRows " << tilingPrint->gatherOutComputeParamsOp.lastCoreLastLoopRows << std::endl;
    std::cout << "gatherOutComputeParamsOp.maxColsOneLoop " << tilingPrint->gatherOutComputeParamsOp.maxColsOneLoop << std::endl;
    std::cout << "gatherOutComputeParamsOp.splitFlag " << tilingPrint->gatherOutComputeParamsOp.splitFlag << std::endl;

    std::cout << "tilingkey " << tilingPrint->tilingkey << std::endl;
}

struct MoeInitRoutingTensorShape{
    std::vector<int64_t>DimInfo;
    size_t GetDimNum() const{
        return DimInfo.size();
    }
    int64_t GetDim(int idx) const{
        if(DimInfo.size()<=idx)return -1;
        return DimInfo[idx];
    }
    bool operator !=(const MoeInitRoutingTensorShape &x)const{
        if(DimInfo.size()!=x.DimInfo.size())return false;
        for(int i=0;i<DimInfo.size();++i)if(DimInfo[i]!=x.DimInfo[i])return true;
        return false;
    }
};

struct AiCoreParams {
    uint64_t ubSize;
    uint64_t blockDim;
    uint64_t aicNum;
    uint64_t l1Size;
    uint64_t l0aSize;
    uint64_t l0bSize;
    uint64_t l0cSize;
};

enum class TilingStatus{
    TILING_SUCCESS=0,
    TILING_FAILED=1
};


class MoeInitRoutingTilingBase {
 public:
  explicit MoeInitRoutingTilingBase() {}
  ~MoeInitRoutingTilingBase() = default;
  // 8、do tiling
  TilingStatus DoTiling(MoeInitRoutingTilingData *TilingData, const char* OpName, size_t active_rows,
                                                std::vector<MoeInitRoutingTensorShape>InputShape, std::vector<MoeInitRoutingTensorShape>OutputShape);
  uint64_t GetUserWorkspace();

 protected:

  uint32_t blockDim_{0};
  uint64_t workspaceSize_{0};
  uint64_t tilingKey_{0};
  AiCoreParams aicoreParams_{0, 0, 0, 0, 0, 0, 0};

  bool IsCapable() {
    return true;
  }
  // 1、获取平台信息比如CoreNum、UB/L1/L0C资源大小
  TilingStatus GetPlatformInfo();
  // 2、获取INPUT/OUTPUT/ATTR信息
  TilingStatus GetShapeAttrsInfo(const char* OpNodeName, size_t active_row, std::vector<MoeInitRoutingTensorShape>InputShape,
                                                            std::vector<MoeInitRoutingTensorShape>OutputShape);
  // 3、计算数据切分TilingData
  TilingStatus DoOpTiling();
  // 4、计算高阶API的TilingData
  TilingStatus DoLibApiTiling();
  // 5、计算TilingKey
  uint64_t GetTilingKey() const;
  // 6、计算Workspace 大小
  TilingStatus GetWorkspaceSize();
  // 7、保存Tiling数据
  TilingStatus PostTiling();
  void Reset();

 private:
  TilingStatus CheckOutShape(std::vector<MoeInitRoutingTensorShape>OutputShape);
  void Tiling4GatherOutComputeSplitK();
  void Tiling4GatherOutComputeSplitN();
  void Tiling4GatherOutComputeRow();
  void Tiling4GatherOutCompute();
  void Tiling4SrcToDstCompute();
  void Tiling4SortOutCompute();
  void Tiling4VMSMiddleCompute();
  void Tiling4VBSCompute();
  void Tinlig4VBSMultiCoreCompute(VBSComputeTilingData* tilingData);
  void Tinlig4VBSOneCoreCompute(VBSComputeTilingData* tilingData);
  bool IsFullLoad();

  int64_t aivNum;
  int64_t sortLoopMaxElement = 0;
  int64_t mrgSortListMaxElement = 1024;
  int64_t totalLength = 0;
  int64_t activateNum = 0;
  int64_t n_ = 0;
  int64_t k_ = 0;
  int64_t cols_ = 0;
  int64_t inuptXDtypeSize_;

  const char* opName = "";
  MoeInitRoutingTilingData moeInitRoutingTilingData;
};

} // namespace TileOps

#endif // ASCEND_OP_MOE_INIT_ROUTING_TILING_H

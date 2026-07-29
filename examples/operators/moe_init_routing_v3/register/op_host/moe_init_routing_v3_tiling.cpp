#include "../op_host/moe_init_routing_v3_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

constexpr int64_t DTYPE_X_SIZE = 2;  // sizeof(bfloat16_t)
constexpr int64_t SIMT_DCACHE_SIZE = 64 * 1024LL;
constexpr int64_t UB_BLOCK_SIZE = 32LL;
constexpr int64_t NUM_TWO = 2LL;
constexpr int64_t DIM_TWO = 2ULL;

constexpr int64_t EXPERT_TOKENS_TYPE_CUMSUM = 0LL;
constexpr int64_t EXPERT_TOKENS_TYPE_COUNT = 1LL;
constexpr int64_t EXPERT_TOKENS_TYPE_KEY_VALUE = 2LL;
constexpr int64_t DROP_PAD_MODE = 1LL;
constexpr int64_t QUANT_MODE_MXFP8_E4M3FN = 3LL;
constexpr int OutputNum = 4;


using namespace TileOps;

namespace {
/**
 * if y is 0, return x
 */
template <typename T>
typename std::enable_if<std::is_signed<T>::value, T>::type CeilDiv(T x, T y)
{
    if (y != 0 && x != 0) {
        const T quotient = x / y;
        return (x % y != 0 && ((x ^ y) >= 0)) ? (quotient + 1) : quotient;
    }

    return x;
}

/**
   * if y is 0, return x
   */
template <typename T>
typename std::enable_if<std::is_unsigned<T>::value, T>::type CeilDiv(T x, T y)
{
    if (y != 0 && x != 0) {
        const T quotient = x / y;
        return (x % y != 0) ? (quotient + 1) : quotient;
    }

    return x;
}
}  // namespace

template <typename T1, typename T2>
static inline T1 CeilAlign(T1 a, T2 b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b * b;
}

inline static int64_t Align(int64_t elementNum, int64_t bytes)
{
    if (bytes == 0) {
        return 0;
    }
    return (elementNum * bytes + UB_BLOCK_SIZE - 1) / UB_BLOCK_SIZE * UB_BLOCK_SIZE / bytes;
}

inline static int64_t AlignBytes(int64_t elementNum, int64_t bytes)
{
    return (elementNum * bytes + UB_BLOCK_SIZE - 1) / UB_BLOCK_SIZE * UB_BLOCK_SIZE;
}


namespace TileOps {

inline static int64_t CeilLog4(int64_t x)
{
    return static_cast<int64_t>(std::ceil(std::log(x) / std::log(NUM_FOUR)));
}

void MoeInitRoutingTilingBase::Reset()
{
    opName = nullptr;
    return;
}

uint64_t MoeInitRoutingTilingBase::GetUserWorkspace()
{
    return workspaceSize_;
}

TilingStatus MoeInitRoutingTilingBase::DoTiling(MoeInitRoutingV3TilingData* TilingData, const char* OpName,
                                                size_t active_rows, std::vector<MoeInitRoutingTensorShape> InputShape,
                                                std::vector<MoeInitRoutingTensorShape> OutputShape)
{
    auto ret = GetShapeAttrsInfo(OpName, active_rows, InputShape, OutputShape);
    if (ret != TilingStatus::TILING_SUCCESS) {
        return ret;
    }
    ret = GetPlatformInfo();
    if (ret != TilingStatus::TILING_SUCCESS) {
        return ret;
    }
    ret = DoOpTiling();
    if (ret != TilingStatus::TILING_SUCCESS) {
        return ret;
    }
    ret = GetWorkspaceSize();
    if (ret != TilingStatus::TILING_SUCCESS) {
        return ret;
    }
    moeInitRoutingV3TilingData.tilingkey = GetTilingKey();
    *TilingData = moeInitRoutingV3TilingData;
    return TilingStatus::TILING_SUCCESS;
}

TilingStatus MoeInitRoutingTilingBase::GetPlatformInfo()
{
    const char* socVersion = "Ascend950PR";
//  auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance(socVersion);
//  if(ascendcPlatform == nullptr)return puts("fail to get platform info"),TilingStatus::TILING_FAILED;
//   auto platformInfo = context_->GetPlatformInfo();
//   OPS_CHECK(platformInfo == nullptr, OPS_REPORT_VECTOR_INNER_ERR(opName, "fail to get platform info"),
//                   return ge::GRAPH_FAILED);
//   auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
//  aivNum = ascendcPlatform->GetCoreNumAiv();
    aivNum = 56;

    aicoreParams_.blockDim = aivNum;
    std::cout<< "aivNum "<<  aivNum <<std::endl;
    uint64_t ubSizePlatForm = 196352;
    uint64_t l1SizePlatForm = 524032;
    uint64_t l0CSizePlatForm = 131072;
    aicoreParams_.ubSize = ubSizePlatForm;
    aicoreParams_.l1Size = l1SizePlatForm;
    aicoreParams_.l0cSize = l0CSizePlatForm;
    moeInitRoutingV3TilingData.coreNum = aivNum;
    //   moeInitRoutingV3TilingData.set_coreNum(aivNum);
    return TilingStatus::TILING_SUCCESS;
}

TilingStatus MoeInitRoutingTilingBase::CheckOutShape(std::vector<MoeInitRoutingTensorShape> OutputShape)
{
    // 获取输入shape
    if (OutputShape.size() != OutputNum)
        return puts("Output Number should be 3"), TilingStatus::TILING_FAILED;
    const MoeInitRoutingTensorShape expandedXShape = OutputShape[0];
    const MoeInitRoutingTensorShape expandedRowIdxShape = OutputShape[1];
    const MoeInitRoutingTensorShape expandedExpertTokensCountShape = OutputShape[2];
    const MoeInitRoutingTensorShape expandedScaleShape = OutputShape[3];

    size_t expandedXDimNnum = expandedXShape.GetDimNum();
    if (expandedXDimNnum != DIM_TWO) {
        puts("The dim number of expanded_x should be 2.");
        return TilingStatus::TILING_FAILED;
    }

    size_t expandedRowIdxDimNnum = expandedRowIdxShape.GetDimNum();
    if (expandedRowIdxDimNnum != DIM_ONE) {
        puts("The dim number of expanded_row_idx should be 1.");
        return TilingStatus::TILING_FAILED;
    }

    // if (expandedRowIdxShape != expandedExpertIdxShape) {
    //     puts("The shape of expanded_row_idx and expanded_expert_idx should be same.");
    //     return TilingStatus::TILING_FAILED;
    // }

    if (expandedXShape.GetDim(0) != std::min(moeInitRoutingV3TilingData.n, activateNum) * moeInitRoutingV3TilingData.k) {
        printf("The first dim of expanded_x should be %ld.",
               std::min(moeInitRoutingV3TilingData.n, activateNum) * moeInitRoutingV3TilingData.k);
        return TilingStatus::TILING_FAILED;
    }

    if (expandedXShape.GetDim(1) != moeInitRoutingV3TilingData.cols) {
        printf("The second dim of expanded_x should be %ld.", moeInitRoutingV3TilingData.cols);
        return TilingStatus::TILING_FAILED;
    }

    if (expandedRowIdxShape.GetDim(0) != totalLength) {
        printf("The first dim of expanded_row_idx and expanded_expert_idx should be %ld.", totalLength);
        return TilingStatus::TILING_FAILED;
    }

    return TilingStatus::TILING_SUCCESS;
}

TilingStatus MoeInitRoutingTilingBase::GetShapeAttrsInfo(const char* OpNodeName, size_t active_rows,
                                                         std::vector<MoeInitRoutingTensorShape> InputShape,
                                                         std::vector<MoeInitRoutingTensorShape> OutputShape)
{
    opName = OpNodeName;

    if (InputShape.size() != 3 || OutputShape.size() != 4) {
        puts("Input tensor number should be 3 and output tensor number should be 4!");
        return TilingStatus::TILING_FAILED;
    }
    // 获取输入shape
    const MoeInitRoutingTensorShape xShape = InputShape[0];
    // const MoeInitRoutingTensorShape rowIdxShape = InputShape[1];
    const MoeInitRoutingTensorShape expertIdxShape = InputShape[1];

    activateNum = active_rows;
    // 参数校验
    size_t xDimNnum = xShape.GetDimNum();
    if (xDimNnum != DIM_TWO) {
        puts("The dim number of x should be 2.");
        return TilingStatus::TILING_FAILED;
    }

    if (xShape.GetDim(0) != expertIdxShape.GetDim(0)) {
        puts("Input rows should be same.");
        return TilingStatus::TILING_FAILED;
    }

    if (activateNum < 0) {
        puts("active_num must be a non-negative number.");
        return TilingStatus::TILING_FAILED;
    }

    this->n_ = expertIdxShape.GetDim(0);
    this->k_ = expertIdxShape.GetDim(1);
    this->cols_ = xShape.GetDim(1);
    moeInitRoutingV3TilingData.n = (expertIdxShape.GetDim(0));
    moeInitRoutingV3TilingData.k = (expertIdxShape.GetDim(1));
    moeInitRoutingV3TilingData.cols = (xShape.GetDim(1));

    totalLength = moeInitRoutingV3TilingData.n * moeInitRoutingV3TilingData.k;

    auto ret = CheckOutShape(OutputShape);
    inputXDtypeSize_ = DTYPE_X_SIZE;
    return ret;
}

TilingStatus MoeInitRoutingTilingBase::DoOpTiling()
{   
    moeInitRoutingV3TilingData.quantMode = QUANT_MODE_MXFP8_E4M3FN;
    moeInitRoutingV3TilingData.isInputOffset = 0;
    moeInitRoutingV3TilingData.isInputScale = 0;
    moeInitRoutingV3TilingData.gatherFirstFullload = 0;
    moeInitRoutingV3TilingData.activeNum = n_ * k_;
    moeInitRoutingV3TilingData.expertCapacity = 0;
    sortLoopMaxElement = (aicoreParams_.ubSize - aivNum * ONE_BLOCK_BYTE) / (NUM_FOUR * NUM_TWO * NUM_FOUR) /
                         SORT32_ALIGN_ELEMENT * SORT32_ALIGN_ELEMENT;
    Tiling4VBSCompute();
    Tiling4VMSMiddleCompute();
    Tiling4SortOutCompute();
    Tiling4SrcToDstCompute();
    Tiling4ExpertTokensCountCompute();
    Tiling4GatherOutMxQuant();
    return TilingStatus::TILING_SUCCESS;
}

uint64_t MoeInitRoutingTilingBase::GetTilingKey() const
{
    return tilingKey_;
}

TilingStatus MoeInitRoutingTilingBase::GetWorkspaceSize()
{
    // 计算workspace大小
    size_t sortWorkspaceSize = totalLength * sizeof(float) * NUM_TWO * NUM_THREE;  // 排序需要的空间
    size_t coreSyncWorkspaceSize =
        moeInitRoutingV3TilingData.coreNum * SORT32_ALIGN_ELEMENT * NUM_TWO;  // 多核同步需要的空间
    size_t scatterWorkspaceSize = totalLength * sizeof(int32_t);
    workspaceSize_ =
        sortWorkspaceSize + coreSyncWorkspaceSize + scatterWorkspaceSize + SIZE_16 * LENGTH_1024 * LENGTH_1024;
    return TilingStatus::TILING_SUCCESS;
}

void MoeInitRoutingTilingBase::Tinlig4VBSOneCoreCompute(VBSComputeTilingData* tilingData)
{
    tilingData->needCoreNum = 1;
    tilingData->perCoreElements = totalLength;
    tilingData->perCoreLoops = 1;
    tilingData->perCorePerLoopElements = totalLength;
    tilingData->perCoreLastLoopElements = totalLength;
    tilingData->lastCoreElements = totalLength;
    tilingData->lastCoreLoops = 1;
    tilingData->lastCorePerLoopElements = totalLength;
    tilingData->lastCoreLastLoopElements = totalLength;
}

void MoeInitRoutingTilingBase::Tinlig4VBSMultiCoreCompute(VBSComputeTilingData* tilingData)
{
    int64_t needCoreNum = CeilDiv(totalLength, sortLoopMaxElement);  // 向上取整
    needCoreNum = static_cast<int64_t>(std::pow(4, CeilLog4(needCoreNum)));  // 用到多核时，核数最多是4^x
    needCoreNum = std::min(needCoreNum, aivNum);  // 不能超过物理核数

    int64_t perCoreElements = totalLength / needCoreNum;  // 每个核处理的元素数
    int64_t alineFloorPerCoreElements = perCoreElements - perCoreElements % SORT32_ALIGN_ELEMENT;
    int64_t lastCoreElement = totalLength - (needCoreNum - 1) * alineFloorPerCoreElements;
    int64_t alineCeilPerCoreElements = perCoreElements + SORT32_ALIGN_ELEMENT - perCoreElements % SORT32_ALIGN_ELEMENT;
    if (lastCoreElement > alineCeilPerCoreElements) {
        perCoreElements = alineCeilPerCoreElements;
        needCoreNum = CeilDiv(totalLength, perCoreElements);
    } else {
        perCoreElements = alineFloorPerCoreElements;
    }
    tilingData->needCoreNum = needCoreNum;
    //   tilingData->set_needCoreNum(needCoreNum);
    do {
        tilingData->perCoreElements = perCoreElements;
        tilingData->perCoreLoops = CeilDiv(tilingData->perCoreElements, sortLoopMaxElement);
        tilingData->perCorePerLoopElements = std::min(tilingData->perCoreElements, sortLoopMaxElement);
        tilingData->perCoreLastLoopElements =
            tilingData->perCoreElements - (tilingData->perCoreLoops - 1) * tilingData->perCorePerLoopElements;
        tilingData->lastCoreElements = totalLength - (tilingData->needCoreNum - 1) * tilingData->perCoreElements;
        tilingData->lastCoreLoops = tilingData->perCoreLoops;
        int64_t lastCorePerLoopElements =
            CeilDiv(CeilDiv(tilingData->lastCoreElements, tilingData->lastCoreLoops), SORT32_ALIGN_ELEMENT) *
            SORT32_ALIGN_ELEMENT;
        tilingData->lastCorePerLoopElements = lastCorePerLoopElements;
        tilingData->lastCoreLastLoopElements =
            tilingData->lastCoreElements - (tilingData->lastCoreLoops - 1) * tilingData->lastCorePerLoopElements;
        perCoreElements -= SORT32_ALIGN_ELEMENT;
    } while (tilingData->lastCoreLastLoopElements <= 0 && perCoreElements > 0);
    if (tilingData->lastCoreLastLoopElements <= 0) {
        puts(opName);
        puts("vbs tiling failed");
    }
}

void MoeInitRoutingTilingBase::Tiling4VBSCompute()
{
    if (totalLength <= sortLoopMaxElement) {  // 排序只用到一个核排序
        tilingKey_ = 1UL;
    } else {
        tilingKey_ = 2UL;
    }

    auto tilingData = &moeInitRoutingV3TilingData.vbsComputeParamsOp;
    tilingData->oneLoopMaxElements = sortLoopMaxElement;
    //   tilingData->set_oneLoopMaxElements(sortLoopMaxElement);
    if (GetTilingKey() == 1UL) {  // 只用到一个核
        Tinlig4VBSOneCoreCompute(tilingData);
        return;
    }
    Tinlig4VBSMultiCoreCompute(tilingData);
}

void MoeInitRoutingTilingBase::Tiling4VMSMiddleCompute()
{
    auto vbsComputeTilingData = &moeInitRoutingV3TilingData.vbsComputeParamsOp;
    auto tilingData = &moeInitRoutingV3TilingData.vmsMiddleComputeParamsOp;
    if (vbsComputeTilingData->needCoreNum <= MRG_LIST_NUM) {
        tilingData->needCoreNum = 0;
        return;
    }
    int64_t needCoreNum = CeilDiv(vbsComputeTilingData->needCoreNum, MRG_LIST_NUM);
    tilingData->needCoreNum = needCoreNum;  // 需要的核数
}

void MoeInitRoutingTilingBase::Tiling4SortOutCompute()
{
    auto tilingData = &moeInitRoutingV3TilingData.sortOutComputeParamsOp;
    tilingData->oneLoopMaxElements = mrgSortListMaxElement;
}

void MoeInitRoutingTilingBase::Tiling4ExpertTokensCountCompute()
{
    moeInitRoutingV3TilingData.expertEnd = expertEnd;
    moeInitRoutingV3TilingData.expertStart = expertStart;
    moeInitRoutingV3TilingData.actualExpertNum = expertEnd-expertStart;
    moeInitRoutingV3TilingData.expertNum = expertNum;
    moeInitRoutingV3TilingData.expertTokensNumType = expertTokensNumType;
    moeInitRoutingV3TilingData.expertTokensNumFlag = expertTokensNumFlag;
    moeInitRoutingV3TilingData.dropPadMode = dropPadMode;
    moeInitRoutingV3TilingData.rowIdxType = rowIdxType;
    auto tilingData = &moeInitRoutingV3TilingData.expertTokensCountParamsOp;
    int64_t totalElements = moeInitRoutingV3TilingData.n * moeInitRoutingV3TilingData.k;
    // int64_t coreNum = 1;
    int64_t perCoreElements = CeilDiv(totalElements, moeInitRoutingV3TilingData.coreNum);
    // int64_t perCoreElements = CeilDiv(totalElements, coreNum);
    int64_t needCoreNum = CeilDiv(totalElements, perCoreElements);
    int64_t lastCoreElements = totalElements - (needCoreNum - 1) * perCoreElements;
    tilingData->needCoreNum = needCoreNum;
    tilingData->perCoreElements = perCoreElements;
    tilingData->lastCoreElements = lastCoreElements;

    int64_t expertNumElement = (moeInitRoutingV3TilingData.expertTokensNumType != EXPERT_TOKENS_TYPE_KEY_VALUE) ?
                                   moeInitRoutingV3TilingData.actualExpertNum :
                                   (moeInitRoutingV3TilingData.actualExpertNum + 1) * DIM_TWO;
    availUbSize_ = aicoreParams_.ubSize - SIMT_DCACHE_SIZE;
    int64_t maxElementsPerLoop =
        (availUbSize_ -
         CeilAlign(expertNumElement, UB_BLOCK_SIZE) *
             (static_cast<int64_t>(sizeof(int32_t)) * NUM_TWO + static_cast<int64_t>(sizeof(int64_t))) -
         UB_BLOCK_SIZE) /
        static_cast<int64_t>(sizeof(int32_t));
    int64_t perCoreLoops = CeilDiv(perCoreElements, maxElementsPerLoop);
    int64_t perCorePerLoopElements = CeilDiv(perCoreElements, perCoreLoops);
    int64_t perCoreLastLoopElements = perCoreElements - (perCoreLoops - 1) * perCorePerLoopElements;
    tilingData->perCoreLoops = perCoreLoops;
    tilingData->perCorePerLoopElements = perCorePerLoopElements;
    tilingData->perCoreLastLoopElements = perCoreLastLoopElements;

    int64_t lastCoreLoops = CeilDiv(lastCoreElements, maxElementsPerLoop);
    int64_t lastCorePerLoopElements = CeilDiv(lastCoreElements, lastCoreLoops);
    int64_t lastCoreLastLoopElements = lastCoreElements - (lastCoreLoops - 1) * lastCorePerLoopElements;
    tilingData->lastCoreLoops = lastCoreLoops;
    tilingData->lastCorePerLoopElements = lastCorePerLoopElements;
    tilingData->lastCoreLastLoopElements = lastCoreLastLoopElements;
}

void MoeInitRoutingTilingBase::Tiling4SrcToDstCompute()
{
    auto tilingData = &moeInitRoutingV3TilingData.srcToDstComputeParamsOp;

    int64_t perLoopMaxRows = (aicoreParams_.ubSize - ASSIST_NUM * sizeof(float) - aivNum * SORT32_ALIGN_ELEMENT) /
                             (SORT32_ALIGN_ELEMENT * NUM_TWO) / NUM_TWO;
    int64_t perCoreRows = CeilDiv(totalLength, aivNum);
    int64_t needCoreNum = CeilDiv(totalLength, perCoreRows);
    tilingData->needCoreNum = needCoreNum;
    int lastCoreNum = totalLength - perCoreRows * (tilingData->needCoreNum - 1);
    tilingData->perCoreRows = perCoreRows;
    if (perLoopMaxRows >= tilingData->perCoreRows) {  // 一个loop结束
        tilingData->perCorePerLoopRows = tilingData->perCoreRows;
        tilingData->perCoreLastLoopRows = tilingData->perCoreRows;
    } else {
        tilingData->perCorePerLoopRows = perLoopMaxRows;
        tilingData->perCoreLastLoopRows =
            tilingData->perCoreRows - (CeilDiv(tilingData->perCoreRows, perLoopMaxRows) - 1) * perLoopMaxRows;
    }

    tilingData->lastCoreRows = lastCoreNum;
    if (perLoopMaxRows >= tilingData->lastCoreRows) {
        tilingData->lastCorePerLoopRows = tilingData->lastCoreRows;
        tilingData->lastCoreLastLoopRows = tilingData->lastCoreRows;
    } else {
        tilingData->lastCorePerLoopRows = perLoopMaxRows;
        tilingData->lastCoreLastLoopRows =
            tilingData->lastCoreRows - (CeilDiv(tilingData->lastCoreRows, perLoopMaxRows) - 1) * perLoopMaxRows;
    }
}

int64_t MoeInitRoutingTilingBase::CalcMaxRowIdxPerLoopMxQuant(int64_t perLoopCols)
{
    // 输入x[cols]所占大小：cols*sizeof(dtypeX)+cols*sizeof(Byte)
    int64_t xInSize = AlignBytes(perLoopCols, inputXDtypeSize_) + AlignBytes(perLoopCols, sizeof(int8_t));
    // 输出scale[cols]所占大小：scaleCols*sizeof(dtypeX)*2+scaleCols*sizeof(Byte)
    int64_t scaleSize = 2 * AlignBytes(perLoopCols / MX_QUANT_BLOCK_SIZE, inputXDtypeSize_) +
                        AlignBytes(perLoopCols / MX_QUANT_BLOCK_SIZE, sizeof(int8_t));
    // 输出xOut[cols]所占大小：
    int64_t xOutSize = Align(perLoopCols / 4, sizeof(int8_t)) * 4;
    // 返回的是(availUbSize-每行输入x、输出scale、输出xOut所占的大小)/sizeof(int32)，应该是留给sortedRowIdx元素的数目
    return (availUbSize_ - (xInSize + scaleSize + xOutSize)) / static_cast<int64_t>(sizeof(int32_t));
}

void MoeInitRoutingTilingBase::SetIndicesLoopParams4GatherOut(
    int64_t perLoopMaxIndicesElements)
{
    auto *gatherOutTiling = &(moeInitRoutingV3TilingData.gatherOutComputeParamsOp);
    int64_t perCorePerLoopIndicesElements = std::min(perLoopMaxIndicesElements, gatherOutTiling->perCoreIndicesElements);
    int64_t perCoreIndicesLoops = CeilDiv(gatherOutTiling->perCoreIndicesElements, perCorePerLoopIndicesElements);
    int64_t perCoreLastLoopIndicesElements =
        gatherOutTiling->perCoreIndicesElements - (perCoreIndicesLoops - 1) * perCorePerLoopIndicesElements;
    gatherOutTiling->perCoreIndicesLoops = perCoreIndicesLoops;
    gatherOutTiling->perCorePerLoopIndicesElements = perCorePerLoopIndicesElements;
    gatherOutTiling->perCoreLastLoopIndicesElements = perCoreLastLoopIndicesElements;

    int64_t lastCorePerLoopIndicesElements = std::min(perLoopMaxIndicesElements, gatherOutTiling->lastCoreIndicesElements);
    int64_t lastCoreIndicesLoops = CeilDiv(gatherOutTiling->lastCoreIndicesElements, lastCorePerLoopIndicesElements);
    int64_t lastCoreLastLoopIndicesElements =
        gatherOutTiling->lastCoreIndicesElements - (lastCoreIndicesLoops - 1) * lastCorePerLoopIndicesElements;
    gatherOutTiling->lastCoreIndicesLoops = lastCoreIndicesLoops;
    gatherOutTiling->lastCorePerLoopIndicesElements = lastCorePerLoopIndicesElements;
    gatherOutTiling->lastCoreLastLoopIndicesElements = lastCoreLastLoopIndicesElements;
}

void MoeInitRoutingTilingBase::Tiling4GatherOutMxQuant()
{
    auto *gatherOutTiling = &(moeInitRoutingV3TilingData.gatherOutComputeParamsOp);
    int64_t perCoreIndicesElements = CeilDiv(totalLength, moeInitRoutingV3TilingData.coreNum);
    if (perCoreIndicesElements <= 0) {
        gatherOutTiling->needCoreNum = 0;
        return;
    }
    int64_t needCoreNum = CeilDiv(totalLength, perCoreIndicesElements);
    int64_t lastCoreIndicesElements = totalLength - (needCoreNum - 1) * perCoreIndicesElements;

    int64_t perLoopCols = CeilAlign(moeInitRoutingV3TilingData.cols, MX_QUANT_BLOCK_SIZE);
    int64_t perLoopMaxIndicesElements = CalcMaxRowIdxPerLoopMxQuant(perLoopCols);
    while (perLoopMaxIndicesElements <= 0 && perLoopCols > MX_QUANT_BLOCK_SIZE) {
        perLoopCols = CeilAlign(CeilDiv(perLoopCols, NUM_TWO), MX_QUANT_BLOCK_SIZE);
        perLoopMaxIndicesElements = CalcMaxRowIdxPerLoopMxQuant(perLoopCols);
    }
    if (perLoopMaxIndicesElements <= 0) {
        return;
    }
    int64_t colsLoops = CeilDiv(moeInitRoutingV3TilingData.cols, perLoopCols);
    int64_t lastLoopCols = moeInitRoutingV3TilingData.cols - (colsLoops - 1) * perLoopCols;
    gatherOutTiling->needCoreNum = needCoreNum; // 没用这个，kernel根据读取到的expertTotalCount重新计算tiling相关值
    gatherOutTiling->perCoreIndicesElements =
        perCoreIndicesElements; // 没用这个，kernel根据读取到的expertTotalCount重新计算tiling相关值
    gatherOutTiling->lastCoreIndicesElements =
        lastCoreIndicesElements; // 没用这个，kernel根据读取到的expertTotalCount重新计算tiling相关值
    gatherOutTiling->colsLoops = colsLoops;
    gatherOutTiling->perLoopCols = perLoopCols;
    gatherOutTiling->lastLoopCols = lastLoopCols;

    SetIndicesLoopParams4GatherOut(perLoopMaxIndicesElements);
    gatherOutTiling->activeNum = moeInitRoutingV3TilingData.activeNum;
}

}  // namespace TileOps

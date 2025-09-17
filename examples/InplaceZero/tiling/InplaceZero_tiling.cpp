#include "tiling/platform/platform_ascendc.h"
#include "InplaceZero_tiling.h"
#include <cstdio>
#include <inttypes.h>

namespace AsdOps {

TilingStatus ForeachCommonTiling::Init(TensorShape *InputTensor, uint32_t TensorNum) {
    for (uint32_t i = 0; i < TensorNum; i++) {
        auto srcTensor = InputTensor[i];
        // if (srcTensor == nullptr) {
        //     break;
        // }

        if (srcTensor.DimCnt == 0) return puts("Tensor Dim Fault!"),TENSOR_DIM_FAULT;

        auto srcDtype = srcTensor.dtype;

        // Determine whether all data types are consistent.
        if (dataType == DATA_TYPE::UNDEFINED) {
            dataType = srcDtype;
            dataTypeSize = GetDataTypeSize(dataType);
            elementsPerBlock = BYTE_BLOCK / dataTypeSize;
        } else if (srcDtype != dataType) {
            return puts("Tensor Dtype mismatch!"),TENSOR_DTYPE_MISMATCH;
        }
        // Make a 32-byte alignment for each Tensor
        tensorDataCountList[i] = srcTensor.GetNumel();
        if(tensorDataCountList[i]==-1)return puts("Tensor Size should be less than UINT32_MAX!"),TENSOR_SIZE_FAULT;
        totalDataCount += tensorDataCountList[i];
        totalTensorCount++;
    }
    return SUCCESS;
}

TilingStatus ForeachCommonTiling::RunBigKernelTiling(ForeachCommonTilingData *tiling_) {
    const char *socVersion = "Ascend910B3";
    auto platformInfo = platform_ascendc::PlatformAscendCManager::GetInstance(socVersion);
    // auto platformInfo = platform_ascendc::PlatformAscendC(tilingContext->GetPlatformInfo());


    uint64_t ubSizePlatForm = 0;
    platformInfo->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);

    printf("platform ubsize = %lld\n",ubSizePlatForm);

    tiling_->tilingkey = GetTilingKeyByDtypeOnly(dataType);

    uint32_t needCoreNum = GetNeedCoreNum(20);

    AssignDataToEachCore(needCoreNum);
    DivideUbMemory(ubSizePlatForm);
    FillTilingData(tiling_);

    return SUCCESS;
}

void ForeachCommonTiling::AssignDataToEachCore(int64_t needCoreNum) {
    // Kernel the input data according to 32 byte alignment.
    int64_t blockCount = CeilA2B(totalDataCount, elementsPerBlock);
    // Divisible, representing the amount of data each core needs to process.
    if (needCoreNum == 0) {
        needCoreNum = 1;
    }
    int64_t tempPerCoreCount = blockCount / needCoreNum * elementsPerBlock;
    int64_t remainderCount = blockCount % needCoreNum;  // remainder.
    uint16_t coreIndex = 0;
    int64_t dataCount = 0;
    int64_t curCmpCount = 0;
    int64_t cursorPosition = 0;
    tensorStartList[coreIndex] = 0;
    tensorStartOffsetList[coreIndex] = 0;
    for (uint16_t i = 0; i < totalTensorCount; i++) {
        // When the remainder is not 0, each kernel index with less than the remainder processes one more block of data.
        if (remainderCount && coreIndex < remainderCount) {
            curCmpCount = tempPerCoreCount + elementsPerBlock;
        } else {
            curCmpCount = tempPerCoreCount;
        }
        int64_t tempCount = tensorDataCountList[i] - cursorPosition;

        if (dataCount + tempCount < curCmpCount) {
            dataCount += tempCount;
            cursorPosition = 0;
            continue;
        }
        // dataCount >= curCmpCount, Calculate the offset
        tensorEndList[coreIndex] = i;
        cursorPosition = cursorPosition + curCmpCount - dataCount;
        tensorEndOffsetList[coreIndex] = cursorPosition - 1;
        dataCount = 0;
        coreIndex++;
        if (cursorPosition < tensorDataCountList[i]) {
            tensorStartList[coreIndex] = i;
            tensorStartOffsetList[coreIndex] = cursorPosition;
            --i;  // The next loop continues to allocate the current tensor
        } else if (coreIndex != needCoreNum) {
            tensorStartList[coreIndex] = i + 1;
            tensorStartOffsetList[coreIndex] = 0;
            cursorPosition = 0;
        }
    }
    /* The temporary count variable is not 0, which means that the last tensor is truncated,
        and you need to manually set the offset of the last core. */
    if (dataCount) {
        tensorEndList[coreIndex] = totalTensorCount - 1;
        tensorEndOffsetList[coreIndex] = tensorDataCountList[totalTensorCount - 1] - 1;
    }
    for(int i=0;i<needCoreNum;++i){
        printf("tile#%d calc num = %d\n",i,i<remainderCount?tempPerCoreCount+elementsPerBlock:tempPerCoreCount);
    }
}


void ForeachCommonTiling::DivideUbMemory(uint64_t ubSizePlatForm) {
    DivideUbMemory1(ubSizePlatForm);
}

void ForeachCommonTiling::DivideUbMemory1(uint64_t ubSizePlatForm) {
    // The remaining UB size is split in two, double buffer enabled, and rounded down 32 bytes.
    // foreach_add_scalar/add_scalar_list/expm1/sqrt/zero_inplace
    uint32_t totalSize = uint32_t(ubSizePlatForm - sizeof(AsdOps::ForeachCommonTilingData));
    if (dataType == DATA_TYPE::BF16) {
        totalSize = totalSize / UB_DIVIDER_FOR_TEMP_CASTING;
    }
    uint32_t canUseUbSize = totalSize / 2;
    inputsTensorUbSize = (dataType == DATA_TYPE::BF16) ? 
        canUseUbSize / BYTE_BLOCK_FOR_BF16 * BYTE_BLOCK_FOR_BF16 :
        canUseUbSize / BYTE_BLOCK * BYTE_BLOCK;
}

}  // namespace optiling


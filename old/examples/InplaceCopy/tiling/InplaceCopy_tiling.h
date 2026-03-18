
#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_FOREACH_COMMON_FUNC_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_FOREACH_COMMON_FUNC_H_

#include <cstring>
#include <cstdint>
#include <climits>
#include "tiling/platform/platform_ascendc.h"

namespace AsdOps {
    constexpr uint64_t TILING_HALF_N_SCALAR = 14;
    constexpr uint64_t TILING_FLOAT_N_SCALAR = 4;
    constexpr uint64_t TILING_INT_N_SCALAR = 4;
    constexpr uint64_t TILING_BF16_N_SCALAR = 14;

    constexpr uint64_t TILING_KEY_HALF = 1;
    constexpr uint64_t TILING_KEY_FLOAT = 2;
    constexpr uint64_t TILING_KEY_INT32 = 3;
    constexpr uint64_t TILING_KEY_BF16 = 4;
    constexpr uint64_t TILING_KEY_INT16 = 5;
    constexpr uint64_t TILING_KEY_UINT16 = 6;
    constexpr uint64_t TILING_KEY_INT8 = 7;
    constexpr uint64_t TILING_KEY_UINT8 = 8;
    constexpr uint64_t TILING_KEY_UINT32 = 9;
    constexpr uint64_t TILING_KEY_INT64 = 10;
    constexpr uint64_t TILING_KEY_UINT64 = 11;
    constexpr uint64_t TILING_KEY_DOUBLE = 12;
    constexpr uint64_t TILING_KEY_BOOL = 13;

    constexpr uint32_t BYTE_LEN_8 = 8;
    constexpr uint32_t BYTE_LEN_4 = 4;
    constexpr uint32_t BYTE_LEN_2 = 2;
    constexpr uint32_t BYTE_LEN_1 = 1;

    constexpr uint16_t MAX_TENSOR_CONT = 50;
    constexpr uint16_t MAX_CORE_CONT = 50;
    constexpr uint16_t MAX_DIM_CONT = 30;

struct TensorShape{
    uint64_t DimCnt;
    uint32_t info[MAX_DIM_CONT];
    uint32_t dtype;
    uint32_t* GetShape()
    {
        return info;
    }
    uint64_t size()
    {
        return DimCnt;
    }
    uint64_t GetNumel()
    {
        uint64_t res=1;
        for(int i = 0; i < DimCnt; ++i){
            res *= info[i];
            if(res > UINT_MAX)return -1;
        }
        return res;
    }
};

enum DATA_TYPE{
    UNDEFINED = 0,
    HALF,
    FLOAT,
    INT32,
    BF16,
    INT16,
    UINT16,
    INT8,
    UINT8,
    UINT32,
    INT64,
    UINT64,
    DOUBLE,
    BOOL
};

struct ForeachCommonTilingData{
    uint64_t inputsTensorUbSize;
    int64_t tensorDataCountList[MAX_TENSOR_CONT];
    uint16_t tensorStartList[MAX_CORE_CONT],tensorEndList[MAX_CORE_CONT];
    int64_t tensorStartOffsetList[MAX_CORE_CONT],tensorEndOffsetList[MAX_CORE_CONT];
    int32_t tilingkey;
};

    constexpr uint64_t WORK_SPACE_SIZE = 32;// foreach(vector) not need workspace

    constexpr uint32_t FOREACH_POINTWISE_DIVIDER = 8;
    constexpr uint32_t FOREACH_POINTWISE_LIST_DIVIDER = 8;

    constexpr uint16_t LOG2_BASIC_FOR_LOG2 = 1024;
    constexpr uint32_t LOG2_HALF_FOR_LOG2 = 4;
    constexpr uint32_t LOG2_FLOAT_FOR_LOG2 = 0;

    constexpr uint8_t BYTE_PER_BLOCK = 32;
    constexpr uint32_t BYTE_PER_REPEAT = 256;
    constexpr int32_t POW_TENSOR_TENSOR_CALC_PROC[9] = {12, 3, 5, 3, 12, 12, 12, 12, 12};

    constexpr uint8_t UB_DIVIDER_FOR_TEMP_CASTING = 10;

    constexpr uint32_t BYTE_BLOCK = 32;
    constexpr uint32_t BYTE_BLOCK_FOR_BF16 = 64; 

using TilingStatus = uint32_t;
constexpr TilingStatus SUCCESS=0;
constexpr TilingStatus TENSOR_DIM_FAULT=1;
constexpr TilingStatus TENSOR_DTYPE_MISMATCH=2;
constexpr TilingStatus TENSOR_SIZE_FAULT=3;

inline uint64_t GetTilingKeyByDtypeOnly(uint32_t dataType) {
    switch (dataType) {
        case DATA_TYPE::FLOAT:
            return TILING_KEY_FLOAT;
        case DATA_TYPE::HALF:
            return TILING_KEY_HALF;
        case DATA_TYPE::INT32:
            return TILING_KEY_INT32;
        case DATA_TYPE::BF16:
            return TILING_KEY_BF16;
        case DATA_TYPE::INT8:
            return TILING_KEY_INT8;
        case DATA_TYPE::UINT8:
            return TILING_KEY_UINT8;
        case DATA_TYPE::INT16:
            return TILING_KEY_INT16;
        case DATA_TYPE::UINT16:
            return TILING_KEY_UINT16;
        case DATA_TYPE::UINT32:
            return TILING_KEY_UINT32;
        case DATA_TYPE::INT64:
            return TILING_KEY_INT64;
        case DATA_TYPE::UINT64:
            return TILING_KEY_UINT64;
        case DATA_TYPE::DOUBLE:
            return TILING_KEY_DOUBLE;
        case DATA_TYPE::BOOL:
            return TILING_KEY_BOOL;
        default:
            return 0;
    }
}

inline uint64_t GetDataTypeSize(uint32_t dataType){
    switch (dataType) {
        case DATA_TYPE::FLOAT:
        case DATA_TYPE::INT32:
        case DATA_TYPE::UINT32:
            return BYTE_LEN_4;
        case DATA_TYPE::HALF:
        case DATA_TYPE::BF16:
        case DATA_TYPE::INT16:
        case DATA_TYPE::UINT16:
            return BYTE_LEN_2;
        case DATA_TYPE::INT8:
        case DATA_TYPE::UINT8:
        case DATA_TYPE::BOOL:
            return BYTE_LEN_1;
        case DATA_TYPE::INT64:
        case DATA_TYPE::UINT64:
        case DATA_TYPE::DOUBLE:
            return BYTE_LEN_8;
        default:
            return BYTE_LEN_4;
    }
}

class ForeachCommonTiling {
public:
    explicit ForeachCommonTiling(){};

    TilingStatus Init(TensorShape* InputTensor, uint32_t TensorNum);

    TilingStatus RunBigKernelTiling(ForeachCommonTilingData *tiling_);
private:
    template <typename T1, typename T2>
    inline T1 CeilA2B(T1 a, T2 b) const {
        if (b != 0) {
            return (a + b - 1) / b;
        } else {
            return a;
        }
    }

    /**
     ** function: GetTilingN
    */
    uint64_t GetTilingN() {
        switch (dataType) {
            case DATA_TYPE::FLOAT:
                return TILING_FLOAT_N_SCALAR;
            case DATA_TYPE::HALF:
                return TILING_HALF_N_SCALAR;
            case DATA_TYPE::INT32:
                return TILING_INT_N_SCALAR;
            case DATA_TYPE::BF16:
                return TILING_BF16_N_SCALAR;
            default:
                return TILING_HALF_N_SCALAR;
        }
    }

    /**
     ** function: GetNeedCoreNum
    */
    uint32_t GetNeedCoreNum(uint32_t coreNumPlatform) {
        uint32_t tempCoreNum = (uint32_t)CeilA2B(totalDataCount, elementsPerBlock);
        if (tempCoreNum == 0) {
            tempCoreNum = 1;
        }
        if (tempCoreNum < coreNumPlatform) {
            return tempCoreNum;
        } else {
            return coreNumPlatform;
        }
    }

    /**
     ** function: FillTilingData
    */
    void FillTilingData(ForeachCommonTilingData *tilingData) {
        tilingData->inputsTensorUbSize=inputsTensorUbSize;
        memcpy(tilingData->tensorDataCountList,tensorDataCountList,sizeof(tensorDataCountList));
        memcpy(tilingData->tensorStartList,tensorStartList,sizeof(tensorStartList));
        memcpy(tilingData->tensorEndList,tensorEndList,sizeof(tensorEndList));
        memcpy(tilingData->tensorStartOffsetList,tensorStartOffsetList,sizeof(tensorStartOffsetList));
        memcpy(tilingData->tensorEndOffsetList,tensorEndOffsetList,sizeof(tensorEndOffsetList));
    }
    void AssignDataToEachCore(int64_t needCoreNum);
    void DivideUbMemory(uint64_t ubSizePlatForm);
    void DivideUbMemory9(uint64_t ubSizePlatForm);

private:

    uint32_t dataType = DATA_TYPE::UNDEFINED;

    uint64_t inputsTensorUbSize = 0;
    int64_t tensorDataCountList[MAX_TENSOR_CONT] = {0};
    uint16_t tensorStartList[MAX_CORE_CONT] = {0};
    uint16_t tensorEndList[MAX_CORE_CONT] = {0};
    int64_t tensorStartOffsetList[MAX_CORE_CONT] = {0};
    int64_t tensorEndOffsetList[MAX_CORE_CONT] = {0};
    int64_t totalDataCount = 0;
    uint8_t dataTypeSize = 4;
    uint8_t elementsPerBlock = 0;
    uint16_t totalTensorCount = 0;
    uint8_t opCode = 0;
};
}  // namespace optiling

#endif  // AIR_CXX_RUNTIME_V2_OP_IMPL_FOREACH_SOLO_FUNC_H_

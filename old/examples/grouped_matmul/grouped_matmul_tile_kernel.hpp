/*
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef CATLASS_GEMM_KERNEL_GROUPED_MATMUL_M_HPP
#define CATLASS_GEMM_KERNEL_GROUPED_MATMUL_M_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"

inline __gm__ struct OpSystemRunCfg g_opSystemRunCfg{Catlass::L2_OFFSET};

namespace Catlass::Gemm::Kernel {

// Template for grouped matmul kernel. Compute grouped C = A * B
template <
    class BlockMmad_,
    class BlockEpilogue_,
    class BlockScheduler_,
    class ElementGroupList_
>
class GroupedMatmulSliceM {
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;
    using ElementAccumulator = typename BlockMmad::ElementAccumulator;

    using ElementGroupList = ElementGroupList_;

    using BlockScheduler = BlockScheduler_;

    /// Parameters structure
    struct Params {
        // Data members
        GemmCoord problemShape;
        uint32_t problemCount;
        uint32_t problemId;
        uint32_t tileN;
        __gm__ ElementGroupList *ptrGroupList;
        __gm__ ElementA *ptrA;
        LayoutA layoutA;
        __gm__ ElementB *ptrB;
        LayoutB layoutB;
        __gm__ ElementC *ptrC;
        LayoutC layoutC;

        // Methods
        CATLASS_HOST_DEVICE
        Params() {}

        CATLASS_HOST_DEVICE
        Params(
            GemmCoord const &problemShape_, uint32_t problemCount_, uint32_t problemId_,
            uint32_t tileN_,
            GM_ADDR ptrGroupList_,
            GM_ADDR ptrA_, LayoutA const &layoutA_,
            GM_ADDR ptrB_, LayoutB const &layoutB_,
            GM_ADDR ptrC_, LayoutC const &layoutC_
        ) : problemShape(problemShape_),
            problemCount(problemCount_), problemId(problemId_), tileN(tileN_),
            ptrGroupList(reinterpret_cast<__gm__ ElementGroupList *>(ptrGroupList_)),
            ptrA(reinterpret_cast<__gm__ ElementA *>(ptrA_)), layoutA(layoutA_),
            ptrB(reinterpret_cast<__gm__ ElementB *>(ptrB_)), layoutB(layoutB_),
            ptrC(reinterpret_cast<__gm__ ElementC *>(ptrC_)), layoutC(layoutC_)
        {
        }
    };
    struct Arguments{
        GemmCoord problemShape;
        uint32_t problemCount;
        uint32_t problemId;
        uint8_t *ptrGroupList;
        uint8_t *ptrA;
        uint8_t *ptrB;
        uint8_t *ptrC;
    };
    static bool CanImplement(const Arguments &args)
    {
        return true;
    }
    static size_t GetWorkspaceSize(const Arguments &args)
    {
        return 0;
    }
    static Params ToUnderlyingArguments(const Arguments &args, void* workspace)
    {
        uint32_t m = args.problemShape.m();
        uint32_t n = args.problemShape.n();
        uint32_t k = args.problemShape.k();
        LayoutA layoutA{m, k};
        LayoutB layoutB{k, n};
        LayoutC layoutC{m, n};
        Params params{args.problemShape, args.problemCount, args.problemId,
            args.tileN,
            args.ptrGroupList,
            args.ptrA, layoutA,
            args.ptrB, layoutB,
            args.ptrC, layoutC};
        return params;
    }
    // Methods
    CATLASS_HOST_DEVICE
    GroupedMatmulSliceM() {}
    // Methods
    CATLASS_HOST_DEVICE
    ~GroupedMatmulSliceM(){}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE
    void operator()(Params const &params);

    template <>
    CATLASS_DEVICE
    void operator()<AscendC::AIC>(Params const &params)
    {
        BlockScheduler blockScheduler;
        Arch::Resource<ArchTag> resource;
        BlockMmad blockMmad(resource);

        // Represent the full gm
        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer(params.ptrA);
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer(params.ptrC);
        AscendC::GlobalTensor<ElementGroupList> groupList;
        groupList.SetGlobalBuffer(params.ptrGroupList);

        int64_t gmGroupOffsetA = 0;
        int64_t gmGroupOffsetB = 0;
        int64_t gmGroupOffsetC = 0;
        uint32_t problemId = params.problemId;
        uint32_t tileNNum = CeilDiv(params.problemShape.n(), params.tileN); // 在N轴上的Tile个数
        uint32_t tileN = params.tileN;
        
        // 行方向按照专家切分
        uint32_t groupIdx = problemId / tileNNum;
        uint32_t tileNId  = problemId % tileNNum;
        uint32_t currentM = (groupIdx == 0) ? groupList.GetValue(groupIdx) :
            (groupList.GetValue(groupIdx) - groupList.GetValue(groupIdx - 1));

        uint32_t actualNShape = (tileNId == tileNNum - 1) ? params.problemShape.n() - (tileNNum - 1) * tileN : tileN;
        GemmCoord inGroupProblemShape{currentM, params.problemShape.n(), params.problemShape.k()};
        GemmCoord actualProblemShape{currentM, actualNShape, params.problemShape.k()};
        
        if (groupIdx == 0) {
            gmGroupOffsetA = 0;
            gmGroupOffsetB = tileNId * tileN * inGroupProblemShape.k();
            gmGroupOffsetC = tileNId * tileN;
        }
        else {
            gmGroupOffsetA = groupList.GetValue(groupIdx - 1) * inGroupProblemShape.k();
            gmGroupOffsetB = (groupIdx * inGroupProblemShape.n() + tileNId * tileN)* inGroupProblemShape.k();
            gmGroupOffsetC = groupList.GetValue(groupIdx - 1) * inGroupProblemShape.n() + tileNId * tileN;
        }
        
        // 行方向每行均切tile
        // uint32_t rowIdx = problemId / tileNNum;
        // uint32_t groupIdx;
        // for(int i = 0; i < params.problemCount; i++){
        //     if(groupList.GetValue(i) > rowIdx){
        //         groupIdx = i;
        //         break;
        //     }
        // }
        // uint32_t currentM = 1;

        // uint32_t actualNShape = (tileNId == tileNNum - 1) ? params.problemShape.n() - (tileNNum - 1) * tileN : tileN;
        // GemmCoord inGroupProblemShape{currentM, params.problemShape.n(), params.problemShape.k()};
        // GemmCoord actualProblemShape{currentM, actualNShape, params.problemShape.k()};

        // gmGroupOffsetA = rowIdx * inGroupProblemShape.k();
        // gmGroupOffsetB = groupIdx * inGroupProblemShape.k() * inGroupProblemShape.n() + tileNId * tileN * inGroupProblemShape.k();
        // gmGroupOffsetC = rowIdx * inGroupProblemShape.n() + tileNId * tileN;

        LayoutA layoutA = params.layoutA.GetTileLayout(actualProblemShape.GetCoordMK());
        LayoutB layoutB = params.layoutB;
        LayoutC layoutC = params.layoutC.GetTileLayout(actualProblemShape.GetCoordMN());

        blockScheduler.Update(actualProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
        uint32_t coreLoops = blockScheduler.GetCoreLoops();

        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer(params.ptrB + gmGroupOffsetB);
        if (CeilDiv(currentM, L1TileShape::M) == 1) {
            gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }

        // Determine the starting loopIdx of the current core under the current groupIdx
        // Loop through the matmul of each groupIdx
        int64_t gmOffsetAPreload{0};
        for (uint32_t loopIdx = 0; loopIdx < coreLoops; loopIdx += 1) {
            // Compute block location
            GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);

            // Compute initial location in logical coordinates
            MatrixCoord offsetA{blockCoord.m() * L1TileShape::M, blockCoord.k() * L1TileShape::K};
            MatrixCoord offsetB{blockCoord.k() * L1TileShape::K, blockCoord.n() * L1TileShape::N};
            MatrixCoord offsetC{blockCoord.m() * L1TileShape::M, blockCoord.n() * L1TileShape::N};
            int64_t gmOffsetA = layoutA.GetOffset(offsetA);
            int64_t gmOffsetB = layoutB.GetOffset(offsetB);
            int64_t gmOffsetC = layoutC.GetOffset(offsetC);

            // Judge whether the current blockA is already on L1Cache
            bool isFirstBlock = (loopIdx == 0);
            bool needLoadL1 = true;
            if (isFirstBlock) {
                gmOffsetAPreload = gmOffsetA;
            } else {
                if (gmOffsetA == gmOffsetAPreload) {
                    needLoadL1 = false;
                } else {
                    gmOffsetAPreload = gmOffsetA;
                }
            }

            // Compute block-scoped matrix multiply-add
            blockMmad(
                gmA[gmGroupOffsetA + gmOffsetA], layoutA,
                gmB[gmOffsetB], layoutB,
                gmC[gmGroupOffsetC + gmOffsetC], layoutC,
                actualBlockShape, needLoadL1
            );
        }

        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.SynchronizeBlock();
        }

        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE
    void operator()<AscendC::AIV>(Params const &params)
    {
    }
};

} // namespace Catlass::Gemm::Kernel

#endif // CATLASS_GEMM_KERNEL_GROUPED_MATMUL_HPP